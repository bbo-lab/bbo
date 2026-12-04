"""df/f0 of fluorescence traces: MATLAB bob's bob_process_kinetics, as richard calculates it.

df/f0 = 100 (F - F0) / F0, in percent. F is the trace minus an offset (e.g. the dark level).
F0, the baseline, is the mean of the lowest values of the Gaussian-smoothed trace: of its lowest
percentile percent in a moving window, or, with a window of at least about twice the trace (the
default), below its percentile over the whole trace.

Non-finite samples (e.g. rejected frames set to NaN) are left out and stay NaN. Concatenated
recordings are treated each on its own (starts). richard's time-series filter (richard.track_filters)
implements the same calculation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import ceil, isfinite

import numpy as np

UNITS = ("samples", "seconds")
MIN_SAMPLES = 4  # Fewer finite samples in a piece give NaN.


def _number(value, name: str, *, minimum: float | None = None, above: float | None = None) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)) \
            or not isfinite(value):
        raise ValueError(f"{name} must be a finite number.")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    if above is not None and value <= above:
        raise ValueError(f"{name} must be above {above}.")
    return float(value)


@dataclass(frozen=True)
class DffSettings:
    """How df/f0 is calculated (the defaults are richard's and bob's).

    window: of the moving baseline; at least about twice the trace's length gives one baseline for the
    whole trace. baseline_sigma: the Gaussian smoothing of the trace before the baseline is taken
    (0: none). percentile: the baseline is the mean of the lowest percentile percent of the smoothed
    trace. offset: subtracted from the trace first. units: of window and baseline_sigma, "samples"
    (frames) or "seconds" (the frame interval is the mean of the first frame intervals, as richard).
    """

    window: float = 2_000_000.
    baseline_sigma: float = 3.
    percentile: float = 50.
    offset: float = 0.
    units: str = "samples"

    def __post_init__(self):
        object.__setattr__(self, "window", _number(self.window, "The baseline window", above=0))
        object.__setattr__(self, "baseline_sigma", _number(self.baseline_sigma, "The baseline smoothing", minimum=0))
        object.__setattr__(self, "percentile", _number(self.percentile, "The baseline percentile", above=0))
        if self.percentile > 100:
            raise ValueError("The baseline percentile must be at most 100.")
        object.__setattr__(self, "offset", _number(self.offset, "The fluorescence offset"))
        if self.units not in UNITS:
            raise ValueError(f"units must be one of {UNITS}.")

    def sample_interval(self, times=None) -> float:
        """The length of a sample in units: 1 for samples, else the mean of the first five frame intervals."""
        if self.units == "samples":
            return 1.0
        if times is None or len(times) < 2:
            raise ValueError("Second-based df/f0 settings need at least two frame times.")
        return float(np.mean(np.diff(np.asarray(times, dtype=np.float64)[:6])))

    def to_dict(self) -> dict:
        """JSON-compatible; DffSettings(**settings.to_dict()) gives them back."""
        return asdict(self)


def gaussian(values, sigma: float) -> np.ndarray:
    """values smoothed with a normalised Gaussian of sigma samples, cut at 10 sigma, the ends extended
    (MATLAB's gauss_filter)."""
    values = np.asarray(values, dtype=np.float64)
    if len(values) <= 1 or sigma == 0:
        return values.copy()
    radius = ceil(min(10 * sigma, len(values) - 1))
    x = np.arange(-radius, radius + 1)
    kernel = np.exp(-.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    # FFT convolution keeps long traces and wide kernels cheap; as MATLAB's circular convolution of the
    # end-padded signal.
    padded = np.pad(values, (radius, radius + 1), mode="edge")
    wrapped = np.zeros(len(padded))
    wrapped[:radius + 1] = kernel[radius:]
    wrapped[-radius:] = kernel[:radius]
    filtered = np.fft.irfft(np.fft.rfft(padded) * np.fft.rfft(wrapped), n=len(padded))
    return filtered[radius:len(filtered) - radius - 1]


def lower_tail_baseline(values, percentile: float, window: int) -> np.ndarray:
    """Per sample, the mean of the lowest percentile percent of values in a window of samples around it
    (shorter at the ends); a window of at least 2 n - 1 samples gives the mean of the values below their
    percentile for all. Windows below 5 samples give NaN."""
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    if window >= 2 * n - 1:
        # The global branch takes the values strictly below the percentile, unlike the
        # moving window's ceil(p * n) lowest values (as MATLAB).
        threshold = np.percentile(values, percentile, method="hazen")
        selected = values[values < threshold]
        return np.full(n, selected.mean() if len(selected) else np.nan)
    if window % 2 == 0:
        window += 1
    if window < 5:
        return np.full(n, np.nan)
    radius = window // 2
    result = np.empty(n)
    # Windows at the ends are cut short rather than padded, as the original MEX.
    for i in range(n):
        if radius <= i < n - radius:
            continue
        block = values[max(0, i - radius):min(n, i + radius + 1)]
        count = ceil(len(block) * percentile / 100)
        result[i] = np.partition(block, count - 1)[:count].mean()
    if window <= n:
        windows = np.lib.stride_tricks.sliding_window_view(values, window)
        count = ceil(window * percentile / 100)
        batch = max(1, (16 * 1024 * 1024) // (8 * window))
        for first in range(0, len(windows), batch):
            block = windows[first:first + batch]
            result[radius + first:radius + first + len(block)] = \
                np.partition(block, count - 1, axis=1)[:, :count].mean(axis=1)
    return result


def _piece(values, times, settings: DffSettings) -> np.ndarray:
    result = np.full(len(values), np.nan)
    good = np.isfinite(values)
    data = values[good]
    if len(data) < MIN_SAMPLES:
        return result
    dt = settings.sample_interval(times)
    data = data - settings.offset
    smooth = gaussian(data, settings.baseline_sigma / dt)
    baseline = lower_tail_baseline(smooth, settings.percentile, ceil(settings.window / dt))
    with np.errstate(divide="ignore", invalid="ignore"):
        output = 100 * (data - baseline) / baseline
    # F0 = 0 has no relative change.
    result[good] = np.where(baseline == 0, np.nan, output)
    return result


def calculate_dff(values, settings: DffSettings | None = None, *, times=None, starts=()) -> np.ndarray:
    """df/f0 in percent of a trace (n,) or of traces (n, k), each column on its own (see the module).

    settings: DffSettings (default: DffSettings()). times: the n sample times, needed for settings in
    seconds. starts: sample indices where another recording begins (in concatenated recordings); each
    piece is calculated on its own. Non-finite samples stay NaN and are left out; a piece with fewer than
    4 finite samples, and samples where F0 is 0, give NaN.
    """
    settings = DffSettings() if settings is None else settings
    if not isinstance(settings, DffSettings):
        raise TypeError("settings must be DffSettings.")
    values = np.asarray(values, dtype=np.float64)
    if values.ndim not in (1, 2):
        raise ValueError("values must be a trace (n,) or traces (n, k).")
    n = len(values)
    if times is not None:
        times = np.asarray(times, dtype=np.float64)
        if times.shape != (n,):
            raise ValueError(f"{n} samples need {n} times, not {times.shape}.")
    elif settings.units == "seconds":
        raise ValueError("Second-based df/f0 settings need the sample times.")
    starts = sorted({int(start) for start in starts})
    if any(not 0 < start < n for start in starts):
        raise ValueError(f"Recording starts must lie inside the {n} samples.")
    result = np.full(values.shape, np.nan)
    if n == 0:
        return result
    columns, output = values.reshape(n, -1), result.reshape(n, -1)  # Views: output writes into result.
    bounds = [0, *starts, n]
    for begin, end in zip(bounds, bounds[1:]):
        piece_times = None if times is None else times[begin:end]
        for column in range(columns.shape[1]):
            output[begin:end, column] = _piece(columns[begin:end, column], piece_times, settings)
    return result
