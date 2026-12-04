"""Data held in arrays."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from .dataset import NeuralData
from .regions import Region
from .results import ChannelInfo, DataInfo, EventTrack
from .rois import Roi


def _per_channel(value, names, what):
    """A value per channel name: a mapping by name, or the same value for all."""
    if isinstance(value, Mapping):
        unknown = set(value) - set(names)
        if unknown:
            raise ValueError(f"{what} for unknown channels {sorted(unknown)}.")
        return {name: value.get(name) for name in names}
    return {name: value for name in names}


class ArrayData(NeuralData):
    """Movies held in arrays, with optional frame times, rejected frames, ROIs, data masks and events.

    movies: one movie, or a mapping of channel names to movies, each (frames, rows, columns)
    and indexable like numpy (numpy arrays, memory maps, h5py or zarr datasets): frames are
    read only when needed. Channels are numbered 1, 2, ... in order; their keys are their names.

    frame_times (seconds; default: frame numbers, time unit "frames"), good_frames,
    data_mask, pixel_time_offsets, segment_starts (frames where another joined recording
    begins) and planes (default 1) are one value for all channels or a mapping by channel
    name. rois: Roi objects; an ROI with a plane is on the channels of that plane, one
    without on all. events: EventTrack objects or a mapping of names to times. dff: the
    DffSettings roi_traces(kind="dff") uses by default. add_rois adds ROIs.
    """

    def __init__(self, movies, *, frame_times=None, good_frames=None, rois: Sequence[Roi] = (), data_mask=None,
                 events=(), planes=None, pixel_time_offsets=None, segment_starts=None, unit: str = "a.u.",
                 dff=None, info: DataInfo | None = None):
        if not isinstance(movies, Mapping):
            movies = {"Channel 1": movies}
        if not movies:
            raise ValueError("ArrayData needs at least one movie.")
        names = list(movies)
        if any(not isinstance(name, str) or not name for name in names):
            raise ValueError("Channel names must be nonempty texts.")
        self._movies = dict(movies)
        times = _per_channel(frame_times, names, "Frame times")
        good = _per_channel(good_frames, names, "Good frames")
        masks = _per_channel(data_mask, names, "Data masks")
        offsets = _per_channel(pixel_time_offsets, names, "Pixel time offsets")
        starts = _per_channel(segment_starts, names, "Recording starts")
        planes = _per_channel(planes, names, "Planes")
        self._times, self._good, self._masks, self._offsets, self._starts, channels = {}, {}, {}, {}, {}, []
        for number, name in enumerate(names, start=1):
            shape = tuple(getattr(self._movies[name], "shape", ()))
            if len(shape) != 3:
                raise ValueError(f"Movie {name!r} must be (frames, rows, columns), not {shape}.")
            count = shape[0]
            if times[name] is None:
                self._times[name], unit_of_time = np.arange(count, dtype=np.float64), "frames"
            else:
                self._times[name], unit_of_time = np.array(times[name], dtype=np.float64), "s"
                if self._times[name].shape != (count,):
                    raise ValueError(f"Movie {name!r} has {count} frames but {self._times[name].shape} frame times.")
            self._good[name] = None if good[name] is None else np.array(good[name], dtype=bool)
            self._masks[name] = None if masks[name] is None else np.array(masks[name], dtype=bool)
            self._offsets[name] = None if offsets[name] is None else np.array(offsets[name], dtype=np.float64)
            self._starts[name] = () if starts[name] is None else tuple(int(start) for start in starts[name])
            plane = 1 if planes[name] is None else planes[name]
            channels.append(ChannelInfo(name, name, shape, number=number, plane=plane, time_unit=unit_of_time,
                                        unit=unit))
        self._channels = tuple(channels)
        self._roi_list: list[Roi] = []
        for roi in rois:
            if not isinstance(roi, Roi):
                raise TypeError("rois must be Roi objects.")
            if not any(roi.plane in (None, channel.plane) and roi.shape == channel.frame_shape
                       for channel in self._channels):
                raise ValueError(f"{roi!r} fits no channel (plane and frame shape).")
            self._roi_list.append(roi)
        if len({roi.roi_id for roi in self._roi_list}) != len(self._roi_list):
            raise ValueError("ROI IDs must be distinct.")
        if isinstance(events, Mapping):
            events = [EventTrack(name, name, times) for name, times in events.items()]
        self._events = tuple(events)
        if any(not isinstance(track, EventTrack) for track in self._events):
            raise TypeError("events must be EventTrack objects or a mapping of names to times.")
        self._dff = dff
        self._info = info if info is not None else DataInfo("arrays")

    @property
    def info(self) -> DataInfo:
        return self._info

    @property
    def channels(self) -> tuple[ChannelInfo, ...]:
        return self._channels

    def _frame_times(self, channel):
        return self._times[channel.key]

    def _good_frames(self, channel):
        return self._good[channel.key]

    def _segment_starts(self, channel):
        return self._starts[channel.key]

    def _data_mask(self, channel):
        return self._masks[channel.key]

    def _pixel_time_offsets(self, channel):
        return self._offsets[channel.key]

    def _dff_settings(self, channel):
        return super()._dff_settings(channel) if self._dff is None else self._dff

    def _read_frames(self, channel, indices, region: Region):
        movie = self._movies[channel.key]
        rows, columns = region.slices
        if indices[-1] - indices[0] + 1 == len(indices):  # Consecutive: a slice, faster for files and a view.
            return np.array(movie[indices[0]:indices[-1] + 1, rows, columns])
        return np.asarray(movie[indices, rows, columns])

    def _rois(self, channel):
        return tuple(roi for roi in self._roi_list
                     if roi.plane in (None, channel.plane) and roi.shape == channel.frame_shape)

    def _add_rois(self, channel, rois):
        self._roi_list.extend(rois)
        return rois

    def _event_tracks(self):
        return self._events
