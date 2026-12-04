"""NeuralData: the interface to imaging data, whatever its format or tool."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from math import isfinite

import numpy as np

from .dff import DffSettings, calculate_dff
from .errors import AmbiguousSelectionError, NotAvailableError, NotFoundError
from .regions import Region, frame_shape
from .results import ChannelInfo, DataInfo, EventTrack, Movie, RoiTraces
from .rois import Roi, RoiMask, find_roi, select_rois, weighted_means

REJECTED = ("exclude", "keep", "nan")
CHUNK_SIZE = 256  # Frames read at once when streaming.
BUILT_IN_KINDS = ("mean", "dff")


def raster_scan_offsets(shape, frame_period: float) -> np.ndarray:
    """Per pixel, the seconds after the frame's time at which its centre was scanned, for a line-by-line scan
    of the whole frame in frame_period, in one direction without pauses (MATLAB bob's assumption; exact
    only for sawtooth galvo scans)."""
    rows, columns = frame_shape(shape)
    if not isfinite(frame_period) or frame_period <= 0:
        raise ValueError("The frame period must be positive.")
    pixel = frame_period / (rows * columns)
    return (np.arange(rows * columns, dtype=np.float64).reshape(rows, columns) + 0.5) * pixel


def _check_rejected(rejected):
    if rejected not in REJECTED:
        raise ValueError(f"rejected must be one of {REJECTED}, not {rejected!r}.")


def _frame_mask(frames, count: int) -> np.ndarray:
    """A mask of frames given as None (all), a slice, an index or indices, or a mask."""
    mask = np.zeros(count, dtype=bool)
    if frames is None:
        mask[:] = True
    elif isinstance(frames, slice):
        mask[frames] = True
    else:
        values = np.asarray(frames)
        if values.dtype == bool:
            if values.shape != (count,):
                raise ValueError(f"A frame mask needs one value per frame ({count}).")
            mask[:] = values
        else:
            values = values.reshape(-1)
            if values.size and values.dtype.kind not in "iu":
                raise ValueError("frames must be indices, a slice or a mask.")
            values = values.astype(np.intp)
            if np.any(values < -count) or np.any(values >= count):
                raise IndexError(f"Frame index out of range for {count} frames.")
            mask[values % count if count else values] = True
    return mask


def _lowest(channels: Sequence[ChannelInfo], what: str) -> ChannelInfo:
    """The channel with the lowest number (the first without numbers); ambiguous if several share it."""
    numbered = [channel for channel in channels if channel.number is not None]
    if not numbered:
        return channels[0]
    lowest = min(channel.number for channel in numbered)
    found = [channel for channel in numbered if channel.number == lowest]
    if len(found) > 1:
        raise AmbiguousSelectionError(f"The {what} is ambiguous, several channels have number {lowest}: "
                                      + "; ".join(f"{channel.key} ({channel.name})" for channel in found)
                                      + ". Select one by its key.")
    return found[0]


class NeuralData(ABC):
    """Imaging data of a recording: channels of frames with their times and rejected frames, ROIs
    (weight masks) and their traces, and event times, e.g. spikes.

    The successor of MATLAB's behaviortracking.brain.neuralimaging and bob.Bobdata. Sources
    implement the primitives (methods starting with _); the public methods select channels,
    frames and ROIs, crop, and extract traces in the same way for every source.

    Arguments:
      channel: a ChannelInfo, its key or name, or its number; None: the default channel.
      frames: None (all), a slice, indices or a mask; time_range: (start, stop), both included,
        in the channel's time unit. Both together select the frames in both. Frames are
        always returned in recording order.
      rejected: "exclude" (default) leaves rejected frames out, "keep" keeps them, "nan" keeps
        them as NaN. Results say which frames were good.
      region: a Region (or (rows, columns) slices) of the frame; None: the whole frame.
    """

    # -- Primitives: implement these ------------------------------------------------------------------

    @property
    @abstractmethod
    def info(self) -> DataInfo:
        """Where the data comes from."""

    @property
    @abstractmethod
    def channels(self) -> tuple[ChannelInfo, ...]:
        """All channels."""

    @abstractmethod
    def _frame_times(self, channel: ChannelInfo) -> np.ndarray:
        """The times of all frames of channel."""

    @abstractmethod
    def _read_frames(self, channel: ChannelInfo, indices: np.ndarray, region: Region) -> np.ndarray:
        """Frames at indices (sorted, distinct, not empty), cropped to region: a new (n, rows, columns) array."""

    def _good_frames(self, channel: ChannelInfo) -> np.ndarray | None:
        """Per frame, False if rejected; None: all good."""
        return None

    def _segment_starts(self, channel: ChannelInfo) -> Sequence[int]:
        """Frame indices (besides 0) where another recording begins, for channels that join several."""
        return ()

    def _rois(self, channel: ChannelInfo) -> Sequence[Roi]:
        """The ROIs on channel (its plane), with masks of its frame shape."""
        return ()

    def _stored_traces(self, channel: ChannelInfo, rois: Sequence[Roi], kind: str) -> Sequence | None:
        """Saved traces of kind for rois: per ROI the values of all frames, or None where there are none.
        Missing means are read from the frames and missing df/f0 calculated; for other kinds, raise
        NotAvailableError to explain why they are missing."""
        return None

    def _trace_kinds(self, channel: ChannelInfo) -> tuple[str, ...]:
        """Trace kinds besides "mean" and "dff" that the source has saved."""
        return ()

    def _trace_unit(self, channel: ChannelInfo, kind: str) -> str:
        return {"mean": channel.unit, "dff": "percent"}.get(kind, "a.u.")

    def _dff_settings(self, channel: ChannelInfo) -> DffSettings:
        """The df/f0 settings used without explicit ones."""
        return DffSettings()

    def _dff_traces(self, channel: ChannelInfo, rois: Sequence[Roi], settings: DffSettings,
                    chunk_size: int) -> np.ndarray:
        """df/f0 (all frames x rois) calculated with settings: of the means of all frames, rejected frames left
        out (NaN), each recording of a joined channel on its own. Sources whose tool calculates df/f0 itself
        override this, to give the same values as the tool."""
        means = self._means(channel, rois, np.arange(channel.n_frames), chunk_size)
        means[~self.good_frames(channel)] = np.nan
        return calculate_dff(means, settings, times=self.frame_times(channel), starts=self.segment_starts(channel))

    def _event_tracks(self) -> Sequence[EventTrack]:
        return ()

    def _data_mask(self, channel: ChannelInfo) -> np.ndarray | None:
        """Which pixels hold data (e.g. not outside a motion-corrected field of view); None: all."""
        return None

    def _pixel_time_offsets(self, channel: ChannelInfo) -> np.ndarray | None:
        """Per pixel, the seconds after the frame's time at which it was scanned; None: unknown."""
        return None

    def _add_rois(self, channel: ChannelInfo, rois: Sequence[Roi]) -> Sequence[Roi]:
        raise NotAvailableError(f"{type(self).__name__} cannot store ROIs.")

    def _default_channel(self) -> ChannelInfo:
        """The channel used without one: the lowest-numbered one that has a plane."""
        channels = [channel for channel in self.channels if not channel.dark] or list(self.channels)
        if not channels:
            raise NotFoundError("The data has no channels.")
        return _lowest(channels, "default channel")

    @classmethod
    def from_path(cls, path, **options) -> NeuralData:
        """Open a file of this source's format (open_data chooses the source by the file name)."""
        raise NotAvailableError(f"{cls.__name__} does not open files.")

    def close(self) -> None:
        """Release files the source opened."""

    # -- Channels -------------------------------------------------------------------------------------

    def channel(self, spec=None, *, plane: int | None = None) -> ChannelInfo:
        """A channel: spec as in the class description; plane restricts it to a plane, or alone selects the
        plane's lowest-numbered channel."""
        channels = self.channels
        if isinstance(spec, ChannelInfo):
            found = [channel for channel in channels if channel.key == spec.key]
            if not found:
                raise NotFoundError(f"Channel {spec.key!r} ({spec.name}) is not in this data.")
        elif spec is None:
            if plane is None:
                return self._default_channel()
            found = [channel for channel in channels if channel.plane == plane]
            if not found:
                raise NotFoundError(f"No channel images plane {plane}; planes: {list(self.planes)}.")
            return _lowest(found, f"channel of plane {plane}")
        elif isinstance(spec, str):
            found = ([channel for channel in channels if channel.key == spec]
                     or [channel for channel in channels if channel.name == spec])
        elif isinstance(spec, (int, np.integer)) and not isinstance(spec, (bool, np.bool_)):
            found = [channel for channel in channels if channel.number == spec]
        else:
            raise TypeError("A channel is a ChannelInfo, a key or name, or a number.")
        if plane is not None:
            found = [channel for channel in found if channel.plane == plane]
        if not found:
            on_plane = f" on plane {plane}" if plane is not None else ""
            raise NotFoundError(f"No channel {spec!r}{on_plane}; channels: " + self._channel_list())
        if len(found) > 1:
            raise AmbiguousSelectionError(f"Channel {spec!r} matches several: "
                                          + "; ".join(f"{channel.key} ({channel.name})" for channel in found)
                                          + ". Select one by its key.")
        return found[0]

    def _channel_list(self) -> str:
        return "; ".join(f"{channel.key} ({channel.name}, number {channel.number}, plane {channel.plane})"
                         for channel in self.channels) or "none"

    @property
    def planes(self) -> tuple[int, ...]:
        """The planes the channels image."""
        return tuple(sorted({channel.plane for channel in self.channels if channel.plane is not None}))

    # -- Time -----------------------------------------------------------------------------------------

    def n_frames(self, channel=None) -> int:
        return self.channel(channel).n_frames

    def frame_shape(self, channel=None) -> tuple[int, int]:
        return self.channel(channel).frame_shape

    def frame_times(self, channel=None) -> np.ndarray:
        """The times of all frames (MATLAB getImageTime with rejected frames)."""
        channel = self.channel(channel)
        times = np.array(self._frame_times(channel), dtype=np.float64)
        if times.shape != (channel.n_frames,):
            raise ValueError(f"{type(self).__name__} gave {times.shape} frame times for {channel.n_frames} frames.")
        return times

    def frame_period(self, channel=None) -> float:
        """The median time between frames (MATLAB getDt); NaN for fewer than two frames."""
        times = self.frame_times(channel)
        return float(np.median(np.diff(times))) if len(times) > 1 else float("nan")

    def good_frames(self, channel=None) -> np.ndarray:
        """Per frame, False if it was rejected (MATLAB getGoodFrameMask)."""
        channel = self.channel(channel)
        good = self._good_frames(channel)
        if good is None:
            return np.ones(channel.n_frames, dtype=bool)
        good = np.array(good, dtype=bool)
        if good.shape != (channel.n_frames,):
            raise ValueError(f"{type(self).__name__} gave {good.shape} good frames for {channel.n_frames} frames.")
        return good

    def segment_starts(self, channel=None) -> tuple[int, ...]:
        """Frame indices (besides 0) where another recording begins in a channel that joins several (e.g.
        concatenated sessions); () for one recording. df/f0 treats each recording on its own."""
        channel = self.channel(channel)
        starts = tuple(int(start) for start in self._segment_starts(channel))
        if any(not 0 < start < channel.n_frames for start in starts) or list(starts) != sorted(set(starts)):
            raise ValueError(f"{type(self).__name__} gave recording starts {starts} for {channel.n_frames} frames.")
        return starts

    def select_frames(self, channel=None, *, frames=None, time_range=None, rejected: str = "exclude") -> np.ndarray:
        """The indices of the selected frames, in recording order (MATLAB opts2frameIdxs)."""
        _check_rejected(rejected)
        channel = self.channel(channel)
        selected = _frame_mask(frames, channel.n_frames)
        if time_range is not None:
            start, stop = (float(value) for value in time_range)
            if not (isfinite(start) and isfinite(stop)) or start > stop:
                raise ValueError("time_range must be finite (start, stop) with start <= stop.")
            times = self.frame_times(channel)
            selected &= (times >= start) & (times <= stop)
        if rejected == "exclude":
            selected &= self.good_frames(channel)
        return np.flatnonzero(selected)

    # -- Space ----------------------------------------------------------------------------------------

    def _region(self, channel: ChannelInfo, region) -> Region:
        if region is None:
            return Region.full(channel.frame_shape)
        if isinstance(region, tuple) and len(region) == 2 and all(isinstance(part, slice) for part in region):
            return Region.from_slices(*region, channel.frame_shape)
        if not isinstance(region, Region):
            raise TypeError("A region is a Region or (rows, columns) slices.")
        if not region.fits(channel.frame_shape):
            raise ValueError(f"Region {region} is not inside {channel.name}'s frames of {channel.frame_shape}.")
        return region

    def data_mask(self, channel=None, region=None) -> np.ndarray:
        """Which pixels hold data (MATLAB getDataMask); all of them unless the source knows otherwise."""
        channel = self.channel(channel)
        region = self._region(channel, region)
        mask = self._data_mask(channel)
        if mask is None:
            return np.ones(region.shape, dtype=bool)
        mask = np.array(mask, dtype=bool)
        if mask.shape != channel.frame_shape:
            raise ValueError(f"{type(self).__name__} gave a data mask of {mask.shape} for {channel.frame_shape}.")
        return mask[region.slices].copy()

    def pixel_time_offsets(self, channel=None, region=None) -> np.ndarray | None:
        """Per pixel, the seconds after the frame's time at which it was scanned; None if the source does not know."""
        channel = self.channel(channel)
        region = self._region(channel, region)
        offsets = self._pixel_time_offsets(channel)
        if offsets is None:
            return None
        offsets = np.array(offsets, dtype=np.float64)
        if offsets.shape != channel.frame_shape:
            raise ValueError(f"{type(self).__name__} gave time offsets of {offsets.shape} for {channel.frame_shape}.")
        return offsets[region.slices].copy()

    def region_around(self, roi: Roi | RoiMask, factor: float = 1.0, *, margin: float = 0, channel=None) -> Region:
        """A square region around an ROI (MATLAB getExtractionRegion with boundary_factor): see Region.around."""
        channel = self.channel(channel)
        mask = roi.mask if isinstance(roi, Roi) else roi
        if mask.shape != channel.frame_shape:
            raise ValueError(f"The ROI's frame shape {mask.shape} is not {channel.name}'s {channel.frame_shape}.")
        return Region.around(mask.bounding_box(), factor, channel.frame_shape, margin=margin)

    # -- Pixels ---------------------------------------------------------------------------------------

    def _frames(self, channel, indices, region, dtype, rejected, good) -> np.ndarray:
        if len(indices):
            data = np.asarray(self._read_frames(channel, indices, region))
            if data.shape != (len(indices), *region.shape):
                raise ValueError(f"{type(self).__name__} read frames of {data.shape}, not "
                                 f"{(len(indices), *region.shape)}.")
        else:
            data = np.empty((0, *region.shape), dtype=np.float64 if dtype is None else dtype)
        if dtype is not None:
            data = data.astype(dtype, copy=False)
        if rejected == "nan":
            bad = ~good[indices]
            if bad.any():
                if data.dtype.kind != "f":
                    if dtype is not None:
                        raise ValueError('rejected="nan" needs a floating-point dtype.')
                    data = data.astype(np.float64)
                data[bad] = np.nan
        return data

    def movie(self, channel=None, *, frames=None, time_range=None, rejected: str = "exclude", region=None,
              dtype=None) -> Movie:
        """The selected frames as one array (MATLAB getMovie); use iter_movie for long recordings."""
        channel = self.channel(channel)
        region = self._region(channel, region)
        indices = self.select_frames(channel, frames=frames, time_range=time_range, rejected=rejected)
        good = self.good_frames(channel)
        data = self._frames(channel, indices, region, dtype, rejected, good)
        return Movie(data, self.frame_times(channel)[indices], indices, good[indices], region, channel)

    def iter_movie(self, channel=None, *, chunk_size: int = CHUNK_SIZE, frames=None, time_range=None,
                   rejected: str = "exclude", region=None, dtype=None) -> Iterator[Movie]:
        """The selected frames in chunks of at most chunk_size frames."""
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive.")
        channel = self.channel(channel)
        region = self._region(channel, region)
        indices = self.select_frames(channel, frames=frames, time_range=time_range, rejected=rejected)
        good, times = self.good_frames(channel), self.frame_times(channel)
        for start in range(0, len(indices), chunk_size):
            chunk = indices[start:start + chunk_size]
            data = self._frames(channel, chunk, region, dtype, rejected, good)
            yield Movie(data, times[chunk], chunk, good[chunk], region, channel)

    def average_image(self, channel=None, *, frames=None, time_range=None, region=None,
                      chunk_size: int = CHUNK_SIZE) -> np.ndarray:
        """The mean of the selected good frames, per pixel over its finite values (NaN if it has none)."""
        total = count = None
        for chunk in self.iter_movie(channel, chunk_size=chunk_size, frames=frames, time_range=time_range,
                                     region=region, dtype=np.float64):
            finite = np.isfinite(chunk.data)
            part, number = np.where(finite, chunk.data, 0.0).sum(axis=0), finite.sum(axis=0)
            total, count = (part, number) if total is None else (total + part, count + number)
        if total is None:
            channel = self.channel(channel)
            return np.full(self._region(channel, region).shape, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            return total / count

    # -- ROIs -----------------------------------------------------------------------------------------

    def _channel_rois(self, channel: ChannelInfo) -> tuple[Roi, ...]:
        rois = tuple(self._rois(channel))
        wrong = [roi for roi in rois if roi.shape != channel.frame_shape]
        if wrong:
            raise ValueError(f"{type(self).__name__} gave ROIs of another frame shape than {channel.name}'s: {wrong}.")
        return rois

    def rois(self, channel=None, *, ids=None, neuron_ids=None, names=None, types=None, tags=None,
             exclude_tags=None) -> tuple[Roi, ...]:
        """The ROIs on a channel (those of its plane), all or as select_rois selects them (MATLAB getROIs)."""
        return select_rois(self._channel_rois(self.channel(channel)), ids=ids, neuron_ids=neuron_ids, names=names,
                           types=types, tags=tags, exclude_tags=exclude_tags)

    def roi(self, spec: Roi | str, channel=None) -> Roi:
        """One ROI on a channel: by roi_id, else neuron_id (each also a unique prefix), else name."""
        if isinstance(spec, Roi):
            return spec
        return find_roi(self._channel_rois(self.channel(channel)), spec)

    def _resolve_rois(self, channel: ChannelInfo, rois) -> tuple[Roi, ...]:
        if rois is None:
            return self._channel_rois(channel)
        if isinstance(rois, (Roi, RoiMask, str)):
            rois = [rois]
        result = []
        for item in rois:
            if isinstance(item, RoiMask):
                item = Roi(mask=item)
            elif isinstance(item, str):
                item = find_roi(self._channel_rois(channel), item)
            elif not isinstance(item, Roi):
                raise TypeError("ROIs are Roi or RoiMask objects, or ROI IDs, neuron IDs or names.")
            if item.shape != channel.frame_shape:
                raise ValueError(f"{item!r} does not fit {channel.name}'s frames of {channel.frame_shape}.")
            if item.plane is not None and item.plane != channel.plane:
                raise ValueError(f"{item!r} belongs to plane {item.plane}; {channel.name} images plane {channel.plane}.")
            result.append(item)
        if len({roi.roi_id for roi in result}) != len(result):
            raise ValueError("The ROIs must be distinct.")
        return tuple(result)

    # -- Traces ---------------------------------------------------------------------------------------

    def trace_kinds(self, channel=None) -> tuple[str, ...]:
        """The kinds of ROI traces roi_traces gives: "mean" and "dff" always, others as the source has saved them."""
        channel = self.channel(channel)
        return BUILT_IN_KINDS + tuple(kind for kind in self._trace_kinds(channel) if kind not in BUILT_IN_KINDS)

    def dff_settings(self, channel=None) -> DffSettings:
        """The df/f0 settings roi_traces(kind="dff") uses without explicit ones: the source's (e.g. those of
        richard's df/f0 track), else the defaults."""
        settings = self._dff_settings(self.channel(channel))
        if not isinstance(settings, DffSettings):
            raise TypeError(f"{type(self).__name__} gave df/f0 settings of type {type(settings).__name__}.")
        return settings

    def roi_traces(self, channel=None, *, rois=None, kind: str = "mean", frames=None, time_range=None,
                   rejected: str = "exclude", dff: DffSettings | None = None,
                   chunk_size: int = CHUNK_SIZE) -> RoiTraces:
        """ROI traces (frames x ROIs) of a channel (MATLAB getROIAvg, getROIDFF0 and getROITime).

        rois: None (the channel's ROIs), or ROIs (Roi, RoiMask, or the IDs or names of the
        channel's ROIs): ROIs from elsewhere work as well, e.g. drawn ones or components.

        kind "mean": the weighted pixel means; the saved ones where the source has them, otherwise
        read from the frames.
        kind "dff": df/f0 in percent of the means of all frames (then selected, so the baseline does not
        depend on the selection). Rejected frames are left out of the baseline and are NaN. Without dff,
        the source's saved df/f0 if it has them for all rois, else calculated with dff_settings(); with
        dff (DffSettings), calculated with them. RoiTraces.dff says which settings were used (None: saved).
        Other kinds: as the source has saved them (trace_kinds).
        """
        channel = self.channel(channel)
        rois = self._resolve_rois(channel, rois)
        if dff is not None and (kind != "dff" or not isinstance(dff, DffSettings)):
            raise ValueError('dff takes DffSettings, for kind="dff".')
        indices = self.select_frames(channel, frames=frames, time_range=time_range, rejected=rejected)
        good = self.good_frames(channel)
        settings = None
        if kind == "mean":
            values = self._means(channel, rois, indices, chunk_size)
        elif kind == "dff":
            stored = self._stored(channel, rois, "dff") if dff is None and rois else None
            if stored is None or any(trace is None for trace in stored):
                settings = self.dff_settings(channel) if dff is None else dff
                if settings.units == "seconds" and channel.time_unit != "s":
                    raise ValueError(f"df/f0 settings in seconds need frame times in seconds; {channel.name}'s "
                                     "are frame numbers.")
                full = np.asarray(self._dff_traces(channel, rois, settings, chunk_size), dtype=np.float64) \
                    if rois else np.empty((channel.n_frames, 0))
                if full.shape != (channel.n_frames, len(rois)):
                    raise ValueError(f"{type(self).__name__} gave df/f0 of {full.shape}, not "
                                     f"{(channel.n_frames, len(rois))}.")
                values = full[indices]
            else:
                values = self._columns(stored, indices)
        else:
            stored = self._stored(channel, rois, kind) if rois else []
            if stored is None or any(trace is None for trace in stored):
                missing = rois if stored is None else [roi for roi, trace in zip(rois, stored) if trace is None]
                names = ", ".join(roi.name or roi.roi_id for roi in missing)
                raise NotAvailableError(f"No {kind!r} traces of {names} on {channel.name}; kinds there: "
                                        f"{', '.join(self.trace_kinds(channel))}.")
            values = self._columns(stored, indices)
        if rejected == "nan":
            values[~good[indices]] = np.nan
        return RoiTraces(values, self.frame_times(channel)[indices], indices, good[indices], rois, kind,
                         self._trace_unit(channel, kind), channel, self._roi_time_offsets(channel, rois), settings)

    def _stored(self, channel, rois, kind) -> list | None:
        """The source's saved traces of kind, checked: per ROI all frames' values, or None."""
        stored = self._stored_traces(channel, rois, kind)
        if stored is None:
            return None
        stored = list(stored)
        if len(stored) != len(rois):
            raise ValueError(f"{type(self).__name__} gave {len(stored)} saved traces for {len(rois)} ROIs.")
        result = []
        for trace in stored:
            if trace is not None:
                trace = np.asarray(trace, dtype=np.float64)
                if trace.shape != (channel.n_frames,):
                    raise ValueError(f"{type(self).__name__} gave a trace of {trace.shape} for "
                                     f"{channel.n_frames} frames.")
            result.append(trace)
        return result

    @staticmethod
    def _columns(traces, indices) -> np.ndarray:
        values = np.empty((len(indices), len(traces)))
        for column, trace in enumerate(traces):
            values[:, column] = trace[indices]
        return values

    def _means(self, channel, rois, indices, chunk_size) -> np.ndarray:
        """Mean traces (len(indices) x rois): the saved ones where there are any, else read from the frames."""
        values = np.full((len(indices), len(rois)), np.nan)
        stored = self._stored(channel, rois, "mean") if rois else None
        missing = []
        for column in range(len(rois)):
            trace = stored[column] if stored is not None else None
            if trace is None:
                missing.append(column)
            else:
                values[:, column] = trace[indices]
        if missing:
            values[:, missing] = self._mean_traces(channel, [rois[column].mask for column in missing], indices,
                                                   chunk_size)
        return values

    def _mean_traces(self, channel, masks, indices, chunk_size) -> np.ndarray:
        """Weighted means of masks, reading only the region around them."""
        result = np.full((len(indices), len(masks)), np.nan)
        boxes = [mask.bounding_box() for mask in masks if mask.n_pixels]
        if not boxes or not len(indices):
            return result
        box = boxes[0]
        for other in boxes[1:]:
            box = box.union(other)
        cropped = [mask.cropped(box) for mask in masks]
        for start in range(0, len(indices), chunk_size):
            chunk = indices[start:start + chunk_size]
            result[start:start + len(chunk)] = weighted_means(self._frames(channel, chunk, box, None, "keep", None),
                                                              cropped)
        return result

    def _roi_time_offsets(self, channel, rois) -> np.ndarray:
        offsets = self.pixel_time_offsets(channel)
        if offsets is None:
            return np.zeros(len(rois))
        return np.array([roi.mask.weights @ offsets[roi.mask.rows, roi.mask.cols] / roi.mask.total_weight
                         if roi.mask.n_pixels else np.nan for roi in rois])

    def add_rois(self, rois: Sequence[Roi], channel=None) -> tuple[Roi, ...]:
        """Store ROIs with the data, on a channel's plane, if the source can; returns them as stored."""
        channel = self.channel(channel)
        rois = tuple(rois)
        for roi in rois:
            if not isinstance(roi, Roi):
                raise TypeError("add_rois takes Roi objects.")
            if roi.shape != channel.frame_shape:
                raise ValueError(f"{roi!r} does not fit {channel.name}'s frames of {channel.frame_shape}.")
            if roi.plane is not None and roi.plane != channel.plane:
                raise ValueError(f"{roi!r} belongs to plane {roi.plane}, {channel.name} images plane {channel.plane}.")
        existing = {roi.roi_id for roi in self._channel_rois(channel)}
        clashes = [roi for roi in rois if roi.roi_id in existing]
        if clashes or len({roi.roi_id for roi in rois}) != len(rois):
            raise ValueError(f"ROI IDs must be new and distinct: {clashes}.")
        return tuple(self._add_rois(channel, rois))

    # -- Events ---------------------------------------------------------------------------------------

    def event_tracks(self) -> tuple[EventTrack, ...]:
        """All event tracks (spikes, stimuli, ...)."""
        return tuple(self._event_tracks())

    def event_track(self, spec: str) -> EventTrack:
        """An event track by key, else by name."""
        tracks = self.event_tracks()
        found = [track for track in tracks if track.key == spec] or [track for track in tracks if track.name == spec]
        if not found:
            raise NotFoundError(f"No event track {spec!r}; tracks: "
                                + ("; ".join(f"{track.key} ({track.name})" for track in tracks) or "none"))
        if len(found) > 1:
            raise AmbiguousSelectionError(f"Event track name {spec!r} is ambiguous; use a key.")
        return found[0]

    def spike_times(self, track: str | None = None) -> np.ndarray:
        """Spike times (MATLAB getSpikeTime): of track, else of the only "spikes" track, else of the only
        event track; empty without event tracks."""
        if track is not None:
            return np.array(self.event_track(track).times)
        tracks = self.event_tracks()
        spikes = [item for item in tracks if item.kind == "spikes"]
        candidates = spikes or list(tracks)
        if not candidates:
            return np.empty(0)
        if len(candidates) > 1:
            raise AmbiguousSelectionError(f"There are {len(candidates)} {'spike' if spikes else 'event'} tracks ("
                                          + "; ".join(f"{item.key}: {item.name}" for item in candidates)
                                          + "); give track=.")
        return np.array(candidates[0].times)

    # -- Lifetime -------------------------------------------------------------------------------------

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        self.close()

    def __repr__(self):
        info = self.info
        where = f" {info.paths[0]}" if info.paths else ""
        names = ", ".join(channel.name for channel in self.channels)
        return f"<{type(self).__name__} {info.format}{where}: {names}>"
