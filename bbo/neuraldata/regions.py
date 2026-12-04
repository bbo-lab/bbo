"""Rectangular pixel regions (crops) of a frame."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor, isfinite

import numpy as np


def frame_shape(shape) -> tuple[int, int]:
    """A frame shape (rows, columns) of two positive integers."""
    shape = tuple(shape)
    if len(shape) != 2 or any(isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n <= 0
                              for n in shape):
        raise ValueError(f"A frame shape is (rows, columns) of positive integers, not {shape}.")
    return int(shape[0]), int(shape[1])


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"Region {name} must be an integer.")
    return int(value)


@dataclass(frozen=True)
class Region:
    """Rows ``top:bottom`` and columns ``left:right`` of a frame: 0-based, stops exclusive, as numpy slices.

    A region is never empty. Frames are indexed (row, column); in image coordinates (x, y),
    pixel (r, c) covers [c, c+1] x [r, r+1].
    """

    top: int
    bottom: int
    left: int
    right: int

    def __post_init__(self):
        for name in ("top", "bottom", "left", "right"):
            object.__setattr__(self, name, _integer(getattr(self, name), name))
        if not (0 <= self.top < self.bottom and 0 <= self.left < self.right):
            raise ValueError(f"A region needs 0 <= top < bottom and 0 <= left < right, not {self.to_list()}.")

    @classmethod
    def full(cls, shape) -> Region:
        """The whole frame of shape (rows, columns)."""
        rows, columns = frame_shape(shape)
        return cls(0, rows, 0, columns)

    @classmethod
    def from_slices(cls, rows: slice, columns: slice, shape) -> Region:
        """The region of numpy slices (step 1) into a frame of shape (rows, columns)."""
        height, width = frame_shape(shape)
        (top, bottom, row_step), (left, right, column_step) = rows.indices(height), columns.indices(width)
        if row_step != 1 or column_step != 1:
            raise ValueError("Region slices must have step 1.")
        return cls(top, bottom, left, right)

    @classmethod
    def from_list(cls, values) -> Region:
        """From [top, bottom, left, right] (to_list)."""
        top, bottom, left, right = values
        return cls(top, bottom, left, right)

    @classmethod
    def around(cls, box: Region, factor: float = 1.0, shape=None, *, margin: float = 0) -> Region:
        """A square region centred on box, reaching factor times box's larger side plus margin pixels from
        its centre in every direction; it always contains box, and is clipped to a frame of shape.

        factor=0.5 gives the square hull of box, factor=1 (MATLAB bob's boundary_factor 1) a square twice its size.
        """
        if not isfinite(factor) or factor < 0 or not isfinite(margin) or margin < 0:
            raise ValueError("factor and margin must be finite and nonnegative.")
        half = factor * max(box.height, box.width) + margin
        row, column = (box.top + box.bottom) / 2, (box.left + box.right) / 2
        top, bottom = min(floor(row - half), box.top), max(ceil(row + half), box.bottom)
        left, right = min(floor(column - half), box.left), max(ceil(column + half), box.right)
        top, left = max(top, 0), max(left, 0)
        if shape is not None:
            rows, columns = frame_shape(shape)
            if not box.fits(shape):
                raise ValueError(f"Region {box} is not inside a frame of {rows} x {columns} pixels.")
            bottom, right = min(bottom, rows), min(right, columns)
        return cls(top, bottom, left, right)

    @property
    def height(self) -> int:
        return self.bottom - self.top

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def shape(self) -> tuple[int, int]:
        return self.height, self.width

    @property
    def slices(self) -> tuple[slice, slice]:
        """(rows, columns) slices: frame[region.slices] is the region of a frame."""
        return slice(self.top, self.bottom), slice(self.left, self.right)

    def fits(self, shape) -> bool:
        """Whether the region lies inside a frame of shape (rows, columns)."""
        rows, columns = frame_shape(shape)
        return self.bottom <= rows and self.right <= columns

    def contains(self, other: Region) -> bool:
        return (self.top <= other.top and other.bottom <= self.bottom
                and self.left <= other.left and other.right <= self.right)

    def union(self, other: Region) -> Region:
        """The smallest region containing both."""
        return Region(min(self.top, other.top), max(self.bottom, other.bottom),
                      min(self.left, other.left), max(self.right, other.right))

    def to_list(self) -> list[int]:
        """[top, bottom, left, right], e.g. for JSON."""
        return [self.top, self.bottom, self.left, self.right]

    def __str__(self):
        return f"rows {self.top}:{self.bottom}, columns {self.left}:{self.right}"
