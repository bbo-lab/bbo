"""What a data source describes and returns: channels, movies, ROI traces, event tracks."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from math import isfinite
from typing import Any

import numpy as np

from .errors import NotFoundError
from .regions import Region, frame_shape
from .rois import Roi, find_roi

TIME_UNITS = ("s", "frames")


@dataclass(frozen=True)
class DataInfo:
    """Where data comes from.

    format: e.g. "bob2" or "arrays"; paths: its files; version: the version of the content
    as saved (e.g. a workspace's version), if it has one; reader: the software that reads it,
    with its version; identifier: the data's own unique ID, if it has one.
    """

    format: str
    paths: tuple[str, ...] = ()
    version: str | None = None
    reader: str = ""
    identifier: str | None = None
    description: str = ""

    def __post_init__(self):
        object.__setattr__(self, "paths", tuple(str(path) for path in self.paths))

    def to_dict(self) -> dict:
        """JSON-compatible, e.g. for a result's provenance."""
        result = asdict(self)
        result["paths"] = list(self.paths)
        return result


@dataclass(frozen=True)
class ChannelInfo:
    """An imaging channel: frames of one plane, as one detector (after some processing) saw them.

    key identifies it within its data. number: the acquisition's channel number (e.g. the
    detector), shared by the processing stages of a channel; None if it has none. plane: the
    plane it images (from 1), None for a dark channel (a time slot without excitation).
    time_unit: of its frame times, "s" or "frames" (frame numbers, without timing).
    unit: of its pixel values. display_range: the acquisition's display range (low, high), if known.
    """

    key: str
    name: str
    shape: tuple[int, int, int]
    number: int | None = None
    plane: int | None = 1
    time_unit: str = "s"
    unit: str = "a.u."
    display_range: tuple[float, float] | None = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.key, str) or not self.key:
            raise ValueError("A channel key is a nonempty text.")
        shape = tuple(self.shape)
        if len(shape) != 3 or isinstance(shape[0], bool) or not isinstance(shape[0], (int, np.integer)) or shape[0] < 0:
            raise ValueError(f"A channel's shape is (frames, rows, columns), not {shape}.")
        object.__setattr__(self, "shape", (int(shape[0]), *frame_shape(shape[1:])))
        if self.number is not None:
            object.__setattr__(self, "number", int(self.number))
        if self.plane is not None and (isinstance(self.plane, bool) or int(self.plane) != self.plane or self.plane < 1):
            raise ValueError("A channel's plane is a number from 1, or None for a dark channel.")
        if self.plane is not None:
            object.__setattr__(self, "plane", int(self.plane))
        if self.time_unit not in TIME_UNITS:
            raise ValueError(f"time_unit must be one of {TIME_UNITS}.")
        if self.display_range is not None:
            low, high = (float(value) for value in self.display_range)
            object.__setattr__(self, "display_range", (low, high) if isfinite(low) and isfinite(high) else None)
        object.__setattr__(self, "metadata", copy.deepcopy(dict(self.metadata)))

    def __hash__(self):
        return hash(self.key)

    @property
    def n_frames(self) -> int:
        return self.shape[0]

    @property
    def frame_shape(self) -> tuple[int, int]:
        return self.shape[1], self.shape[2]

    @property
    def dark(self) -> bool:
        return self.plane is None

    def to_dict(self) -> dict:
        """JSON-compatible (metadata as given)."""
        result = asdict(self)
        result["shape"] = list(self.shape)
        result["display_range"] = list(self.display_range) if self.display_range is not None else None
        return result


@dataclass(frozen=True, eq=False)
class Movie:
    """Frames (n_frames, rows, columns) of a channel's region, with their times, their indices in the
    recording, and whether they were good (not rejected)."""

    data: np.ndarray
    times: np.ndarray
    frame_indices: np.ndarray
    good: np.ndarray
    region: Region
    channel: ChannelInfo

    def __len__(self):
        return len(self.data)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape


@dataclass(frozen=True, eq=False)
class RoiTraces:
    """ROI traces: values (n_frames, n_rois), rows are frames and columns ROIs, as NWB's RoiResponseSeries.

    kind: "mean" (weighted means of the pixels), "dff" (df/f0 in percent), or what the source offers.
    dff: the DffSettings df/f0 was calculated with; None for saved df/f0 and other kinds.
    time_offsets: per ROI, the seconds after a frame's time at which the ROI was scanned
    (its pixels' weighted mean; 0 if the source does not know its scan timing).
    """

    values: np.ndarray
    times: np.ndarray
    frame_indices: np.ndarray
    good: np.ndarray
    rois: tuple[Roi, ...]
    kind: str
    unit: str
    channel: ChannelInfo
    time_offsets: np.ndarray
    dff: Any = None

    @property
    def n_frames(self) -> int:
        return self.values.shape[0]

    @property
    def n_rois(self) -> int:
        return self.values.shape[1]

    def column(self, roi: Roi | str) -> int:
        """The column of an ROI: the object, or its roi_id, neuron_id (or a unique prefix) or name."""
        if isinstance(roi, Roi):
            for index, item in enumerate(self.rois):
                if item.roi_id == roi.roi_id:
                    return index
            raise NotFoundError(f"{roi!r} is not among the traces' ROIs.")
        found = find_roi(self.rois, roi)
        return next(index for index, item in enumerate(self.rois) if item is found)

    def trace(self, roi: Roi | str) -> np.ndarray:
        """The values of one ROI (n_frames,)."""
        return self.values[:, self.column(roi)]

    def roi_times(self) -> np.ndarray:
        """(n_frames, n_rois): when each ROI was scanned in each frame."""
        return self.times[:, None] + self.time_offsets[None, :]


@dataclass(frozen=True, eq=False)
class EventTrack:
    """Event times, e.g. spikes of a cell-attached recording (kind "spikes", with the neuron's neuron_id)."""

    key: str
    name: str
    times: np.ndarray
    kind: str = "events"
    neuron_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        times = np.array(self.times, dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(times)):
            raise ValueError("Event times must be finite.")
        times = np.sort(times)
        times.flags.writeable = False
        object.__setattr__(self, "times", times)
        object.__setattr__(self, "metadata", copy.deepcopy(dict(self.metadata)))

    def __len__(self):
        return len(self.times)
