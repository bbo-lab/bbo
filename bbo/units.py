"""Units of times, lengths and angles.

    convert([1.5, 2], 's', 'ms')        array([1500., 2000.])
    to_us([1.5, 2], 's')                array([1500000, 2000000]): times as they are stored, whole microseconds
    to_us([0, 1], 'frames', fps=200)    array([0, 5000])
    split('offset_ms')                  ('offset', 'ms'): names of keys and of table columns end with their unit

"frames" is a unit of time that needs the frame rate.
"""
from fractions import Fraction

import numpy as np

FRAMES = 'frames'
# How many of one unit of its kind (us, um, rad) each one is. As fractions, such that whole numbers stay exact
TIME = {'ns': Fraction(1, 1000), 'us': Fraction(1), 'ms': Fraction(1000), 's': Fraction(10 ** 6), 'min': Fraction(60 * 10 ** 6),
        'h': Fraction(3600 * 10 ** 6)}
LENGTH = {'um': Fraction(1), 'mm': Fraction(1000), 'cm': Fraction(10 ** 4), 'm': Fraction(10 ** 6)}
ANGLE = {'rad': Fraction(1), 'deg': Fraction(np.pi) / 180}
KINDS = {'time': TIME, 'length': LENGTH, 'angle': ANGLE}


def kind_of(unit):
    """'time', 'length' or 'angle'; None for what is not a unit."""
    if unit == FRAMES:
        return 'time'
    return next((kind for kind, units in KINDS.items() if unit in units), None)


def factor(source, target, fps=None):
    """What values in the unit `source` have to be multiplied with to get them in `target`, as a Fraction. Raises ValueError
    for units that do not fit to each other."""
    if source == target:
        return Fraction(1)
    for unit in (source, target):
        if kind_of(unit) is None:
            raise ValueError(f"Unknown unit {unit!r}. Known are {', '.join(u for units in KINDS.values() for u in units)}, "
                             f"{FRAMES}")
    if kind_of(source) != kind_of(target):
        raise ValueError(f"{source} is a unit of {kind_of(source)}, {target} of {kind_of(target)}")

    def size(unit):
        if unit != FRAMES:
            return KINDS[kind_of(unit)][unit]
        if fps is None or not fps > 0:
            raise ValueError(f"Converting {source} to {target} needs the frame rate")
        return TIME['s'] / Fraction(fps)

    return size(source) / size(target)


def convert(values, source, target, fps=None):
    """Values in the unit `source` -> in `target`, as floats."""
    by = factor(source, target, fps)
    return np.asarray(values, dtype=float) * by.numerator / by.denominator


def to_us(times, unit, fps=None):
    """Times as whole microseconds (int64). Raises ValueError for values that are not finite."""
    times, by = np.asarray(times), factor(unit, 'us', fps)
    if np.issubdtype(times.dtype, np.integer) and by.denominator == 1:
        return times.astype(np.int64) * by.numerator
    if np.issubdtype(times.dtype, np.integer) and by.numerator == 1:  # ns: exact, also for times since 1970
        return (times.astype(np.int64) + by.denominator // 2) // by.denominator
    times = convert(times, unit, 'us', fps)
    if not np.all(np.isfinite(times)):
        raise ValueError("There are times that are not numbers")
    return np.rint(times).astype(np.int64)


def split(name, kind=None):
    """(name without its unit, unit) of the name of a key or column: ('offset', 'ms') for offset_ms, ('offset', None) for
    offset. kind: 'time', 'length' or 'angle', if only units of this kind count."""
    start, _, unit = name.rpartition('_')
    found = kind_of(unit)
    return (start, unit) if start and found is not None and kind in (None, found) else (name, None)
