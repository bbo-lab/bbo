"""ROIs as weight masks, with their identities.

A binary ROI is a weight mask with weight 1 on its pixels. A weighted ROI, e.g. a
component of a matrix factorisation (cascadenmf, CNMF, suite2p), has other positive
weights. Traces of both are weighted means (weighted_means). RoiMask is what NWB's
PlaneSegmentation stores as pixel_mask (to_pixel_mask, from_pixel_mask).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
from math import isfinite
from typing import Any, Mapping, Sequence
from uuid import uuid4

import numpy as np

from .errors import AmbiguousSelectionError, NotFoundError
from .regions import Region, frame_shape

# What an ROI is, as richard's list (MATLAB bob's types without "Mask"); "" is unset. Other types are allowed.
ROI_TYPES = ("", "Neuron", "Dendrite", "Astrocyte", "Neuropil", "Blood vessel")
CELL_ATTACHED = "cell-attached"  # Tag: recorded cell-attached (bob's type "Neuron w/cell-attached").
NO_ANALYSIS = "no analysis"  # Tag: to leave out of analyses (bob's type "Neuron (no analysis)").

# NWB's pixel_mask: x is the column, y the row (the schema's image axes are x, y).
PIXEL_MASK_DTYPE = np.dtype([("x", "<u4"), ("y", "<u4"), ("weight", "<f4")])


def _readonly(array: np.ndarray) -> np.ndarray:
    array.flags.writeable = False
    return array


def _integers(values, name):
    values = np.asarray(values)
    if values.size == 0:
        return np.empty(0, dtype=np.intp)
    if values.dtype.kind not in "iu":
        if values.dtype.kind != "f" or not np.all(np.isfinite(values)) or np.any(values != np.round(values)):
            raise TypeError(f"Pixel {name} must be integers.")
    return values.astype(np.intp)


@dataclass(frozen=True, eq=False, repr=False)
class RoiMask:
    """Pixels of a frame with positive weights.

    shape: the frame's (rows, columns); rows, cols, weights: one entry per pixel, sorted
    row-major and distinct. Pixels of weight 0 are left out. Use the constructors
    (from_bool, from_image, from_indices, from_pixel_mask) rather than the fields.
    """

    shape: tuple[int, int]
    rows: np.ndarray
    cols: np.ndarray
    weights: np.ndarray

    def __post_init__(self):
        shape = frame_shape(self.shape)
        rows, cols = _integers(self.rows, "rows"), _integers(self.cols, "columns")
        weights = np.asarray(self.weights, dtype=np.float64)
        if rows.ndim != 1 or cols.shape != rows.shape or weights.shape != rows.shape:
            raise ValueError("An ROI mask needs one row, column and weight per pixel.")
        if np.any(rows < 0) or np.any(rows >= shape[0]) or np.any(cols < 0) or np.any(cols >= shape[1]):
            raise ValueError(f"ROI pixels lie outside the frame of {shape[0]} x {shape[1]} pixels.")
        if not np.all(np.isfinite(weights)) or np.any(weights <= 0):
            raise ValueError("ROI weights must be positive and finite (leave out pixels of weight 0).")
        flat = rows * shape[1] + cols
        order = np.argsort(flat, kind="stable")
        if np.any(np.diff(flat[order]) == 0):
            raise ValueError("ROI pixels must be distinct.")
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "rows", _readonly(rows[order]))
        object.__setattr__(self, "cols", _readonly(cols[order]))
        object.__setattr__(self, "weights", _readonly(weights[order]))

    # -- Constructors ------------------------------------------------------------------------------------

    @classmethod
    def from_bool(cls, mask) -> RoiMask:
        """A binary mask: the nonzero (and not NaN) pixels of an image, with weight 1."""
        mask = np.asarray(mask)
        if mask.ndim != 2:
            raise ValueError("A mask is a two-dimensional image.")
        selected = mask != 0
        if mask.dtype.kind in "fc":
            selected &= ~np.isnan(mask)
        rows, cols = np.nonzero(selected)
        return cls(mask.shape, rows, cols, np.ones(len(rows)))

    @classmethod
    def from_image(cls, image, *, threshold: float = 0.0) -> RoiMask:
        """A weight mask from an image of weights: its finite pixels above threshold (default: the positive ones)."""
        image = np.asarray(image, dtype=np.float64)
        if image.ndim != 2:
            raise ValueError("A weight image is two-dimensional.")
        if not isfinite(threshold) or threshold < 0:
            raise ValueError("The threshold must be finite and nonnegative: weights are positive.")
        with np.errstate(invalid="ignore"):
            rows, cols = np.nonzero(np.isfinite(image) & (image > threshold))
        return cls(image.shape, rows, cols, image[rows, cols])

    @classmethod
    def from_indices(cls, indices, shape, weights=None) -> RoiMask:
        """From flat row-major pixel indices into a frame of shape (rows, columns), weight 1 or weights."""
        shape = frame_shape(shape)
        indices = _integers(indices, "indices")
        if indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= shape[0] * shape[1]):
            raise ValueError(f"Pixel indices must lie in a frame of {shape[0]} x {shape[1]} pixels.")
        rows, cols = np.divmod(indices, shape[1])
        return cls(shape, rows, cols, np.ones(len(indices)) if weights is None else weights)

    @classmethod
    def from_pixel_mask(cls, pixel_mask, shape) -> RoiMask:
        """From NWB's pixel_mask: (x, y, weight) records, x the column and y the row, or an (n, 2) or (n, 3) array
        of x, y and weight. Pixels of weight 0 are left out."""
        values = np.asarray(pixel_mask)
        if values.dtype.names:
            x, y = values["x"], values["y"]
            weights = values["weight"] if "weight" in values.dtype.names else np.ones(len(values))
        else:
            if values.size == 0:
                values = values.reshape(0, 3)
            if values.ndim != 2 or values.shape[1] not in (2, 3):
                raise ValueError("A pixel mask is a list of (x, y, weight) records or an (n, 2) or (n, 3) array.")
            x, y = values[:, 0], values[:, 1]
            weights = values[:, 2] if values.shape[1] == 3 else np.ones(len(values))
        weights = np.asarray(weights, dtype=np.float64)
        keep = weights != 0
        return cls(shape, _integers(y, "rows")[keep], _integers(x, "columns")[keep], weights[keep])

    # -- Properties --------------------------------------------------------------------------------------

    @property
    def n_pixels(self) -> int:
        return len(self.rows)

    @property
    def flat_indices(self) -> np.ndarray:
        """Row-major indices of the pixels into a flattened frame."""
        return self.rows * self.shape[1] + self.cols

    @property
    def total_weight(self) -> float:
        return float(self.weights.sum())

    @property
    def is_binary(self) -> bool:
        """Whether every pixel has weight 1."""
        return bool(np.all(self.weights == 1))

    @property
    def effective_area(self) -> float:
        """(sum w)^2 / sum w^2: the number of pixels for a binary mask, fewer for concentrated weights."""
        if not self.n_pixels:
            return 0.0
        return float(self.weights.sum() ** 2 / np.dot(self.weights, self.weights))

    def center(self) -> tuple[float, float]:
        """The weighted centre (row, column), in pixel indices."""
        if not self.n_pixels:
            raise ValueError("An empty mask has no centre.")
        weights = self.weights / self.weights.sum()
        return float(weights @ self.rows), float(weights @ self.cols)

    def bounding_box(self) -> Region:
        """The smallest region containing the pixels."""
        if not self.n_pixels:
            raise ValueError("An empty mask has no bounding box.")
        return Region(int(self.rows.min()), int(self.rows.max()) + 1, int(self.cols.min()), int(self.cols.max()) + 1)

    # -- Conversions -------------------------------------------------------------------------------------

    def dense(self, dtype=np.float64) -> np.ndarray:
        """The weight image (rows, columns), 0 outside the mask (NWB's image_mask, in row, column order)."""
        image = np.zeros(self.shape, dtype=dtype)
        image[self.rows, self.cols] = self.weights
        return image

    def boolean(self) -> np.ndarray:
        """Which pixels belong to the mask."""
        image = np.zeros(self.shape, dtype=bool)
        image[self.rows, self.cols] = True
        return image

    def to_pixel_mask(self) -> np.ndarray:
        """NWB's pixel_mask: (x, y, weight) records, x the column and y the row (float32 weights, as the schema)."""
        records = np.empty(self.n_pixels, dtype=PIXEL_MASK_DTYPE)
        records["x"], records["y"], records["weight"] = self.cols, self.rows, self.weights
        return records

    def binarized(self) -> RoiMask:
        """The same pixels with weight 1."""
        return RoiMask(self.shape, self.rows, self.cols, np.ones(self.n_pixels))

    def thresholded(self, fraction: float) -> RoiMask:
        """The pixels with at least fraction of the largest weight, keeping their weights."""
        if not 0 <= fraction <= 1:
            raise ValueError("fraction must be between 0 and 1.")
        if not self.n_pixels:
            return self
        keep = self.weights >= fraction * self.weights.max()
        return RoiMask(self.shape, self.rows[keep], self.cols[keep], self.weights[keep])

    def cropped(self, region: Region) -> RoiMask:
        """The mask in the coordinates of region (its shape); pixels outside region are left out."""
        if not region.fits(self.shape):
            raise ValueError(f"Region {region} is not inside the mask's frame of {self.shape}.")
        keep = ((self.rows >= region.top) & (self.rows < region.bottom)
                & (self.cols >= region.left) & (self.cols < region.right))
        return RoiMask(region.shape, self.rows[keep] - region.top, self.cols[keep] - region.left, self.weights[keep])

    def uncropped(self, region: Region, shape) -> RoiMask:
        """A mask in the coordinates of region (as cropped gives) placed into a frame of shape."""
        if self.shape != region.shape:
            raise ValueError(f"The mask's shape {self.shape} is not the region's {region.shape}.")
        if not region.fits(shape):
            raise ValueError(f"Region {region} is not inside a frame of {tuple(shape)}.")
        return RoiMask(shape, self.rows + region.top, self.cols + region.left, self.weights)

    def __eq__(self, other):
        if not isinstance(other, RoiMask):
            return NotImplemented
        return (self.shape == other.shape and np.array_equal(self.rows, other.rows)
                and np.array_equal(self.cols, other.cols) and np.array_equal(self.weights, other.weights))

    __hash__ = None

    def __repr__(self):
        kind = "binary" if self.is_binary else "weighted"
        return f"RoiMask({kind}, {self.n_pixels} pixels in {self.shape[0]} x {self.shape[1]})"


def weighted_means(frames, masks: Sequence[RoiMask]) -> np.ndarray:
    """(n_frames, n_masks) weighted means sum(w x) / sum(w) of frames (n_frames, rows, columns) over each mask.

    NaN pixels are left out, with their weights; a frame without a finite pixel in a
    mask, and an empty mask, give NaN. For binary masks this is the pixel mean.
    """
    frames = np.asarray(frames)
    if frames.ndim == 2:
        frames = frames[None]
    if frames.ndim != 3:
        raise ValueError("frames must be (n_frames, rows, columns).")
    flat = frames.reshape(len(frames), -1)
    result = np.full((len(frames), len(masks)), np.nan)
    for column, mask in enumerate(masks):
        if mask.shape != frames.shape[1:]:
            raise ValueError(f"Mask of {mask.shape} does not match frames of {frames.shape[1:]}.")
        if not mask.n_pixels:
            continue
        values = flat[:, mask.flat_indices].astype(np.float64, copy=False)
        finite = np.isfinite(values)
        if finite.all():
            result[:, column] = values @ mask.weights / mask.total_weight
        else:
            with np.errstate(invalid="ignore", divide="ignore"):
                result[:, column] = np.where(finite, values, 0.0) @ mask.weights / (finite @ mask.weights)
    return result


def roi_tags(tags) -> tuple[str, ...]:
    """Tags as an ROI keeps them: distinct, nonempty texts without surrounding spaces, in their order."""
    if isinstance(tags, str) or not isinstance(tags, (list, tuple)) or any(not isinstance(tag, str) for tag in tags):
        raise ValueError("ROI tags must be a list of texts.")
    tags = tuple(dict.fromkeys(tag.strip() for tag in tags))
    if "" in tags:
        raise ValueError("ROI tags must not be empty.")
    return tags


def _new_id() -> str:
    return uuid4().hex


_KEEP = object()


@dataclass(frozen=True, kw_only=True)
class Roi:
    """A region of interest: a weight mask with its identity and description.

    roi_id names this mask: an edit gives a new one (edited). neuron_id names what the
    ROI shows; it stays across edits, and across files and sessions with the same neuron.
    type: one of ROI_TYPES or another text ("" unset); tags: free texts (e.g. CELL_ATTACHED,
    NO_ANALYSIS). plane: the plane it belongs to (from 1), None if unknown or the only one.
    outline: a polygon of (x, y) image coordinates for display, where pixel (r, c) covers
    [c, c+1] x [r, r+1]; None for ROIs without one, e.g. weight masks of a factorisation.
    source: where it comes from, JSON-compatible, e.g. {"method": "cascadenmf", "component": 3};
    treat it as read-only.
    """

    mask: RoiMask
    name: str = ""
    roi_id: str = field(default_factory=_new_id)
    neuron_id: str = field(default_factory=_new_id)
    type: str = ""
    tags: tuple[str, ...] = ()
    plane: int | None = None
    outline: tuple[tuple[float, float], ...] | None = None
    source: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.mask, RoiMask):
            raise TypeError("An ROI's mask must be a RoiMask.")
        for name in ("roi_id", "neuron_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"An ROI's {name} must be a nonempty text.")
        if not isinstance(self.name, str) or not isinstance(self.type, str):
            raise ValueError("An ROI's name and type must be texts.")
        object.__setattr__(self, "tags", roi_tags(self.tags))
        if self.plane is not None and (type(self.plane) is not int or self.plane < 1):
            raise ValueError("An ROI's plane is a number from 1, or None.")
        if self.outline is not None:
            points = tuple((float(x), float(y)) for x, y in self.outline)
            if len(points) < 3 or not all(isfinite(x) and isfinite(y) for x, y in points):
                raise ValueError("An outline needs at least three finite (x, y) points.")
            object.__setattr__(self, "outline", points)
        if not isinstance(self.source, Mapping):
            raise ValueError("An ROI's source must be a mapping.")
        object.__setattr__(self, "source", copy.deepcopy(dict(self.source)))

    def __hash__(self):
        return hash((self.roi_id, self.neuron_id))

    @property
    def shape(self) -> tuple[int, int]:
        """The frame shape of its mask."""
        return self.mask.shape

    @property
    def is_weighted(self) -> bool:
        return not self.mask.is_binary

    def has_tag(self, tag: str) -> bool:
        return tag.casefold() in {item.casefold() for item in self.tags}

    def edited(self, *, mask: RoiMask | None = None, outline=_KEEP, name: str | None = None) -> Roi:
        """The ROI with another mask, outline or name: a new roi_id, the same neuron_id.

        A new mask drops the outline unless one is given.
        """
        if outline is _KEEP:
            outline = self.outline if mask is None else None
        return replace(self, mask=self.mask if mask is None else mask, outline=outline,
                       name=self.name if name is None else name, roi_id=_new_id())

    def __repr__(self):
        label = f"{self.name!r} " if self.name else ""
        kind = f" {self.type}" if self.type else ""
        return f"Roi({label}{self.roi_id[:8]}{kind}, {self.mask!r})"


def _find(wanted: str, keys: Sequence[str], what: str, prefix: bool) -> int:
    """The position of wanted among keys: exact, or with prefix a key it uniquely starts."""
    if not isinstance(wanted, str) or not wanted:
        raise ValueError(f"An ROI {what} is a nonempty text.")
    found = [index for index, key in enumerate(keys) if key == wanted]
    if not found and prefix:
        found = [index for index, key in enumerate(keys) if key.startswith(wanted)]
    if not found:
        raise NotFoundError(f"No ROI with {what} {wanted!r}.")
    if len(found) > 1:
        raise AmbiguousSelectionError(f"ROI {what} {wanted!r} matches {len(found)} ROIs.")
    return found[0]


def find_roi(rois: Sequence[Roi], spec: str) -> Roi:
    """The ROI whose roi_id, neuron_id or name is spec (in this order), else whose roi_id or neuron_id
    uniquely starts with spec."""
    if not isinstance(spec, str) or not spec:
        raise ValueError("An ROI is selected by a nonempty text.")
    rois = tuple(rois)
    for what, prefix in (("roi_id", False), ("neuron_id", False), ("name", False), ("roi_id", True),
                         ("neuron_id", True)):
        found = [roi for roi in rois if (getattr(roi, what).startswith(spec) if prefix else getattr(roi, what) == spec)]
        if len(found) > 1:
            raise AmbiguousSelectionError(f"{len(found)} ROIs have the {what} {spec!r}"
                                          + (" or start with it." if prefix else "."))
        if found:
            return found[0]
    raise NotFoundError(f"No ROI with ID, neuron ID or name {spec!r}.")


def _texts(values):
    return {values.casefold()} if isinstance(values, str) else {value.casefold() for value in values}


def select_rois(rois: Sequence[Roi], *, ids=None, neuron_ids=None, names=None, types=None, tags=None,
                exclude_tags=None) -> tuple[Roi, ...]:
    """ROIs by roi_id or neuron_id (each also a unique prefix, as MATLAB bob) or name, in the order given
    (otherwise in their order); of these, those of one of types, with all tags and none of exclude_tags.

    Types and tags compare case-insensitively. Use one of ids, neuron_ids and names.
    """
    rois = tuple(rois)
    given = [(values, what) for values, what in ((ids, "roi_id"), (neuron_ids, "neuron_id"), (names, "name"))
             if values is not None]
    if len(given) > 1:
        raise ValueError("Select ROIs by ids, neuron_ids or names, not several of them.")
    if given:
        values, what = given[0]
        values = [values] if isinstance(values, str) else list(values)
        keys = [getattr(roi, what) for roi in rois]
        positions = [_find(value, keys, what, prefix=what != "name") for value in values]
        if len(set(positions)) != len(positions):
            raise ValueError("An ROI selection must not name an ROI twice.")
        rois = tuple(rois[position] for position in positions)
    if types is not None:
        wanted = _texts(types)
        rois = tuple(roi for roi in rois if roi.type.casefold() in wanted)
    if tags is not None:
        wanted = _texts(tags)
        rois = tuple(roi for roi in rois if wanted <= {tag.casefold() for tag in roi.tags})
    if exclude_tags is not None:
        unwanted = _texts(exclude_tags)
        rois = tuple(roi for roi in rois if not unwanted & {tag.casefold() for tag in roi.tags})
    return rois
