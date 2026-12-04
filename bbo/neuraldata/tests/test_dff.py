import numpy as np
import pytest

from bbo.neuraldata import DffSettings, calculate_dff
from bbo.neuraldata.dff import gaussian, lower_tail_baseline


def trace(n=60, seed=0):
    rng = np.random.default_rng(seed)
    values = 100 + rng.normal(0, 2, n)
    values[20:25] += 40  # a transient
    return values


def test_global_baseline():
    values = trace()
    settings = DffSettings(baseline_sigma=0)  # the default window is longer than twice the trace: one baseline
    baseline = values[values < np.percentile(values, 50, method="hazen")].mean()
    assert np.allclose(calculate_dff(values, settings), 100 * (values - baseline) / baseline)
    offset = DffSettings(baseline_sigma=0, offset=10)
    shifted = values - 10
    baseline = shifted[shifted < np.percentile(shifted, 50, method="hazen")].mean()
    assert np.allclose(calculate_dff(values, offset), 100 * (shifted - baseline) / baseline)


def test_moving_baseline():
    values = trace()
    baseline = lower_tail_baseline(values, 50, 7)
    for i in (0, 2, 30, 59):  # windows are cut short at the ends
        block = values[max(0, i - 3):i + 4]
        lowest = np.sort(block)[:int(np.ceil(len(block) * 0.5))]
        assert baseline[i] == pytest.approx(lowest.mean())
    assert np.isnan(lower_tail_baseline(values, 50, 3)).all()  # windows below 5 samples
    assert np.array_equal(lower_tail_baseline(values, 50, 8), lower_tail_baseline(values, 50, 9))  # made odd


def test_gaussian():
    assert np.allclose(gaussian(np.full(20, 3.0), 2), 3)  # normalised, ends extended
    values = trace()
    assert np.array_equal(gaussian(values, 0), values)
    smooth = gaussian(values, 2)
    assert smooth.std() < values.std() and smooth.mean() == pytest.approx(values.mean(), rel=1e-2)


def test_missing_samples_columns_and_recordings():
    values = trace()
    settings = DffSettings(window=21, baseline_sigma=1)
    gaps = values.copy()
    gaps[[3, 10, 40]] = np.nan  # e.g. rejected frames: left out, NaN in the result
    kept = np.isfinite(gaps)
    result = calculate_dff(gaps, settings)
    assert np.isnan(result[~kept]).all() and np.allclose(result[kept], calculate_dff(gaps[kept], settings))
    both = calculate_dff(np.column_stack([values, gaps]), settings)  # columns on their own
    assert np.allclose(both[:, 0], calculate_dff(values, settings))
    assert np.array_equal(both[:, 1], result, equal_nan=True)
    joined = calculate_dff(values, settings, starts=[30])  # two recordings, each on its own
    assert np.allclose(joined, np.concatenate([calculate_dff(values[:30], settings),
                                               calculate_dff(values[30:], settings)]))
    assert np.isnan(calculate_dff(values[:3], settings)).all()  # too short
    assert calculate_dff(np.empty((0, 2)), settings).shape == (0, 2)
    zero = np.zeros(10)
    assert np.isnan(calculate_dff(zero, DffSettings(baseline_sigma=0))).all()  # no baseline


def test_seconds():
    values = trace()
    times = 0.5 * np.arange(len(values))
    seconds = DffSettings(window=10, baseline_sigma=1.5, units="seconds")
    samples = DffSettings(window=20, baseline_sigma=3)
    assert np.allclose(calculate_dff(values, seconds, times=times), calculate_dff(values, samples))
    with pytest.raises(ValueError):
        calculate_dff(values, seconds)  # needs the times
    with pytest.raises(ValueError):
        calculate_dff(values, seconds, times=times[1:])


def test_settings():
    settings = DffSettings(window=10, percentile=20)
    assert DffSettings(**settings.to_dict()) == settings and isinstance(settings.window, float)
    for wrong in ({"window": 0}, {"percentile": 0}, {"percentile": 101}, {"baseline_sigma": -1},
                  {"offset": np.nan}, {"units": "minutes"}, {"window": True}):
        with pytest.raises(ValueError):
            DffSettings(**wrong)
    with pytest.raises(TypeError):
        calculate_dff(trace(), {"window": 10})
    with pytest.raises(ValueError):
        calculate_dff(trace(), starts=[0])
