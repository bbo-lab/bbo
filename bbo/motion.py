"""Transformations between coordinate systems and points in them, with the names of the systems, times and units.

    x_target = R @ x_source + t

    leds2cam = Transformation('leds', 'camera', R, t, times=times, unit='cm')      # one per time, NaN where it is lost
    cam2world = Transformation('camera', 'world', R, t, unit='cm')                 # fixed
    leds2world = cam2world * leds2cam                                              # as matrices: the right one is applied first
    leds2world.at(other_times).translation                                         # interpolated; .rotation, .rigid, .R, .t
    leds2world.apply(Points(['a', 'b'], coords, 'leds', unit='cm'))['a']           # (n, 3)

    graph = Graph()                                 # knows many of them, and finds the way between two systems
    graph.add(leds2cam)
    graph.add(cam2world)
    graph.transformation('world', 'leds').at(times)

Times are numbers in any unit, the same for all that work together. Nothing is extrapolated, and gaps are not filled unless
max_gap says so: what is not known is NaN.
"""
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.spatial.transform import Rotation

from bbo import geometry, units


def _same_times(a, b):
    return a is b or (np.shape(a) == np.shape(b) and bool(np.all(np.asarray(a) == np.asarray(b))))


def _unit_of(a, b, what):
    """The unit of what two things with units give together: None if one of them is not known."""
    if None not in (a, b) and a != b:
        raise ValueError(f"{what} are in different units, {a} and {b}: convert one with in_unit()")
    return a if a == b else None


def _neighbours(times, valid, wanted, max_gap):
    """Where wanted times are among the valid samples.

    Returns (exact, i_exact, between, i, j, fraction): masks over wanted, the sample for those that are at one, and the two
    samples and the fraction of the way for those in between. In between counts only for samples that follow each other,
    or that are not further apart than max_gap.
    """
    ok = np.flatnonzero(valid)
    none = np.zeros(len(wanted), dtype=bool)
    if len(ok) == 0 or len(wanted) == 0:
        return none, ok[:0], none, ok[:0], ok[:0], np.zeros(0)
    own = np.asarray(times, dtype=float)[ok]
    left = np.searchsorted(own, wanted, side='right') - 1  # the last valid sample that is not later
    inside = left >= 0
    left = np.maximum(left, 0)
    right = np.minimum(left + 1, len(ok) - 1)
    exact = inside & (own[left] == wanted)
    near = ok[right] - ok[left] == 1
    if max_gap is not None:  # with a little room, for times that are not whole numbers: 0.13 - 0.11 > 0.02
        near |= own[right] - own[left] <= max_gap * (1 + 1e-9)
    between = inside & ~exact & (right > left) & near
    i, j = ok[left[between]], ok[right[between]]
    fraction = (wanted[between] - own[left[between]]) / (own[right[between]] - own[left[between]])
    return exact, ok[left[exact]], between, i, j, fraction


def _check_times(times, what):
    if times is not None and times.ndim != 1:
        raise ValueError(f"{what}: times have to be a list of numbers, not an array of shape {times.shape}")


def _check_increasing(times, what):
    if np.any(np.diff(times.astype(float)) <= 0):
        raise ValueError(f"{what}: its times have to increase for this")


def _wanted(times):
    wanted = np.asarray(times)
    if wanted.ndim > 1:
        raise ValueError(f"Times have to be one number or a list of them, not an array of shape {wanted.shape}")
    return wanted, wanted.astype(float).reshape(-1)


class Transformation:
    """From the coordinate system `source` into `target`: x_target = R @ x_source + t. Attributes:

    source, target      names of the coordinate systems
    R, t                fixed: (3, 3) and (3,). Dynamic: (n, 3, 3) and (n, 3), NaN where it is not known
    times               (n,), None for a fixed one. They have to increase for at() and smoothed()
    unit                of t, None if it is not known
    values              name -> (n,): what else was measured with each sample, e.g. the radius of the pupil with the
                        rotation of an eye. They stay with it through at(), inv() and on a way with others
    """

    def __init__(self, source, target, R=None, t=None, times=None, unit=None, values=None):
        self.source, self.target, self.unit = source, target, unit
        self.values = {name: np.asarray(value, dtype=float) for name, value in (values or {}).items()}
        self.times = None if times is None else np.asarray(times)
        _check_times(self.times, f"{source} -> {target}")
        shape = () if times is None else (len(self.times),)
        self.R =np.broadcast_to(np.eye(3) if R is None else np.asarray(R, dtype=float), shape + (3, 3))
        self.t = np.broadcast_to(np.zeros(3) if t is None else np.asarray(t, dtype=float), shape + (3,))

    def __repr__(self):
        when = 'fixed' if self.times is None else f'{len(self.times)} times'
        return f"<Transformation {self.source} -> {self.target}, {when}>"

    @property
    def dynamic(self):
        return self.times is not None

    @property
    def valid(self):
        """Where it is known: (n,), or one value for a fixed one."""
        return np.all(np.isfinite(self.R), axis=(-2, -1)) & np.all(np.isfinite(self.t), axis=-1)

    @property
    def translation(self):
        """Where the origin of the source is in the target: t"""
        return self.t

    @property
    def rotation(self):
        """scipy Rotation, NaN where it is not known."""
        return geometry.rot_from_nanmatrix(self.R)

    @property
    def rigid(self):
        """bbo.geometry.RigidTransform"""
        return geometry.RigidTransform(rotation=self.rotation, translation=np.array(self.t))

    def inv(self):
        """target -> source"""
        Rt = np.swapaxes(self.R, -1, -2)
        return Transformation(self.target, self.source, Rt, -np.einsum('...ij,...j->...i', Rt, self.t), self.times, self.unit,
                              self.values)

    def in_unit(self, unit):
        """With t in another unit of length."""
        if unit == self.unit:
            return self
        if self.unit is None:
            raise ValueError(f"{self}: its unit is not known")
        return Transformation(self.source, self.target, self.R, units.convert(self.t, self.unit, unit), self.times, unit,
                              self.values)

    def __mul__(self, other):
        """self * other: other is applied first. It has to end where this one starts."""
        if not isinstance(other, Transformation):
            return NotImplemented
        if other.target != self.source:
            raise ValueError(f"{self.source} -> {self.target} cannot follow {other.source} -> {other.target}")
        if self.dynamic and other.dynamic and not _same_times(self.times, other.times):
            raise ValueError(f"{self} and {other} are for different times: bring them to the same ones with at()")
        return Transformation(other.source, self.target, self.R @ other.R,
                              np.einsum('...ij,...j->...i', self.R, other.t) + self.t,
                              self.times if self.dynamic else other.times, _unit_of(self.unit, other.unit, f"{self} and {other}"),
                              {**other.values, **self.values})

    def apply(self, points, each=False):
        """Points of the source in the target.

        Points: they have to be in the source. Those of a fixed object are returned for every time of a dynamic
        transformation, those of a dynamic one have to be for the same times.
        Arrays (..., 3): a dynamic transformation returns (n, ..., 3), all points for every time. each: the points are
        (n, ..., 3) already, one set per time.
        """
        if isinstance(points, Points):
            if points.system != self.source:
                raise ValueError(f"{points} cannot be transformed from {self.source} to {self.target}")
            if self.dynamic and points.dynamic and not _same_times(self.times, points.times):
                raise ValueError(f"{self} and {points} are for different times: bring them to the same ones with at()")
            unit = _unit_of(self.unit, points.unit, f"{self} and {points}")
            coords = self.apply(points.coords, each=points.dynamic)
            return Points(points.names, coords, self.target, self.times if self.dynamic else points.times, unit, points.name)
        points = np.asarray(points, dtype=float)
        if not self.dynamic or each:
            between = (1,) * (points.ndim - self.t.ndim)
            return (np.einsum('...ij,...j->...i', self.R.reshape(self.R.shape[:-2] + between + (3, 3)), points)
                    + self.t.reshape(self.t.shape[:-1] + between + (3,)))
        return np.einsum('nij,...j->n...i', self.R, points) + self.t.reshape((-1,) + (1,) * (points.ndim - 1) + (3,))

    def at(self, times, max_gap=None):
        """At other times: between two samples, the translation is interpolated linearly and the rotation along the shortest
        way. A fixed one stays as it is. One time gives a fixed one, the transformation of this moment.

        NaN before the first and after the last sample, and where a sample next to the time is not known. max_gap: the
        longest time between two known samples that is bridged if there are unknown ones in between.
        """
        if not self.dynamic:
            return self
        asked, wanted = _wanted(times)
        _check_increasing(self.times, self)
        R, t = np.full((len(wanted), 3, 3), np.nan), np.full((len(wanted), 3), np.nan)
        exact, k, between, i, j, f = _neighbours(self.times, self.valid, wanted, max_gap)
        R[exact], t[exact] = self.R[k], self.t[k]
        if np.any(between):
            t[between] = self.t[i] + f[:, np.newaxis] * (self.t[j] - self.t[i])
            start = Rotation.from_matrix(self.R[i])
            step = (start.inv() * Rotation.from_matrix(self.R[j])).as_rotvec()
            R[between] = (start * Rotation.from_rotvec(f[:, np.newaxis] * step)).as_matrix()
        values = {}
        for name, own in self.values.items():  # linearly, and known where the transformation is
            values[name] = np.full(len(wanted), np.nan)
            values[name][exact] = own[k]
            values[name][between] = own[i] + f * (own[j] - own[i])
        if asked.ndim == 0:
            return Transformation(self.source, self.target, R[0], t[0], unit=self.unit,
                                  values={name: value[0] for name, value in values.items()})
        return Transformation(self.source, self.target, R, t, asked, self.unit, values)

    def smoothed(self, translation=None, rotation=None):
        """Its samples smoothed with a Gaussian in time (bbo.geometry.smooth_gaussian). translation, rotation: sigma for
        each, in the unit of the times; None or 0: as it is. What is not known stays so."""
        if not self.dynamic or not (translation or rotation):
            return self
        _check_increasing(self.times, self)
        times, R, t = self.times.astype(float), self.R, self.t
        if translation:
            t = geometry.smooth_gaussian(np.where(self.valid[:, np.newaxis], t, np.nan), times, translation)
        if rotation:
            smooth = geometry.smooth_gaussian(self.rotation, times, rotation)
            known = ~geometry.isnan_rot(smooth)
            R = np.full(self.R.shape, np.nan)
            if np.any(known):
                R[known] = smooth[known].as_matrix()
        return Transformation(self.source, self.target, R, t, self.times, self.unit, self.values)

    # Derivatives. All are central differences over the samples before and after each one, (x[i+1] - x[i-1]) /
    # (times[i+1] - times[i-1]): NaN at both ends and next to samples that are not known. Each smooth is the sigma of a
    # Gaussian in the unit of the times, for what is differentiated in this step (not for the samples that at() or
    # translation return). time_unit: the unit of the times, for rates per second; without it they are per unit of the times.
    def velocity(self, smooth=None, time_unit=None):
        """Of the origin of the source in the target: (n, 3), in unit per time."""
        times = self._sample_times()
        t = np.where(self.valid[:, np.newaxis], self.t, np.nan)
        return _differences(geometry.smooth_gaussian(t, times, smooth), times, time_unit)

    def acceleration(self, smooth=None, smooth_velocity=None, time_unit=None):
        """Of the origin of the source in the target: (n, 3). smooth is for the velocity that is differentiated,
        smooth_velocity as in velocity()."""
        times = self._sample_times()
        return _differences(geometry.smooth_gaussian(self.velocity(smooth_velocity, time_unit), times, smooth), times, time_unit)

    def angular_velocity(self, smooth=None, time_unit=None, in_target=False):
        """How the source turns in the target: (n, 3) in rad per time, along the axis of the turn (right hand rule).
        As vector of the source: its components are the rates around the own axes, e.g. of roll, pitch and yaw. With
        in_target as vector of the target."""
        times = self._sample_times()
        rotation = geometry.smooth_gaussian(self.rotation, times, smooth)
        known = ~geometry.isnan_rot(rotation)
        R = np.full(self.R.shape, np.nan)
        if np.any(known):
            R[known] = rotation[known].as_matrix()
        turn = np.full((len(times), 3), np.nan)
        both = np.zeros(len(times), dtype=bool)
        both[1:-1] = known[2:] & known[:-2] & known[1:-1]
        after, before = np.flatnonzero(both) + 1, np.flatnonzero(both) - 1
        turn[both] = Rotation.from_matrix(R[after] @ np.swapaxes(R[before], -1, -2)).as_rotvec()
        turn[both] /= (times[after] - times[before])[:, np.newaxis]
        turn *= _per_second(time_unit)
        return turn if in_target else np.einsum('nji,nj->ni', R, turn)

    def angular_acceleration(self, smooth=None, smooth_velocity=None, time_unit=None, in_target=False):
        """Of the source in the target: (n, 3) in rad per time squared. smooth is for the angular velocity that is
        differentiated, smooth_velocity as in angular_velocity()."""
        times = self._sample_times()
        velocity = geometry.smooth_gaussian(self.angular_velocity(smooth_velocity, time_unit, in_target=True), times, smooth)
        found = _differences(velocity, times, time_unit)
        return found if in_target else np.einsum('nji,nj->ni', self.R, found)

    def _sample_times(self):
        if not self.dynamic:
            raise ValueError(f"{self} is fixed: it has no derivatives")
        _check_increasing(self.times, self)
        return self.times.astype(float)


def _per_second(time_unit):
    """By what a rate per time_unit is multiplied to be per second. 1 without a unit."""
    return 1.0 if time_unit is None else 1 / float(units.convert(1.0, time_unit, 's'))


def _differences(values, times, time_unit=None):
    """Central differences of (n, ...) values over time: NaN at both ends and next to NaN."""
    found = np.full(values.shape, np.nan)
    if len(times) > 2:
        found[1:-1] = (values[2:] - values[:-2]) / (times[2:] - times[:-2]).reshape((-1,) + (1,) * (values.ndim - 1))
    found[np.isnan(values)] = np.nan  # nothing for a sample that is not known itself
    return found * _per_second(time_unit)


def interpolate(values, times, wanted, max_gap=None):
    """(n, ...) values over time at other times, linearly, as Transformation.at: NaN before the first and after the last
    time, and next to NaN unless max_gap bridges it."""
    values, wanted = np.asarray(values, dtype=float), np.asarray(wanted, dtype=float)
    flat = values.reshape(len(values), -1)
    found = np.full((len(wanted), flat.shape[1]), np.nan)
    exact, k, between, i, j, f = _neighbours(times, np.all(np.isfinite(flat), axis=1), wanted, max_gap)
    found[exact] = flat[k]
    found[between] = flat[i] + f[:, np.newaxis] * (flat[j] - flat[i])
    return found.reshape((len(wanted),) + values.shape[1:])


class Points:
    """Named points in a coordinate system, e.g. the LEDs of a head stage or the corners of an arena. Attributes:

    names       of the points
    coords      fixed: (k, 3). Dynamic: (n, k, 3). NaN where a point is not known
    system      name of the coordinate system
    times       (n,), None for fixed ones. They have to increase for at()
    unit        of the coordinates, None if it is not known
    name        of the whole, None if it has none

    points['nose'] are the coordinates of one of them: (3,) or (n, 3).
    """

    def __init__(self, names, coords, system, times=None, unit=None, name=None):
        self.names, self.system, self.unit, self.name = [str(n) for n in names], system, unit, name
        self.times = None if times is None else np.asarray(times)
        self.coords = np.asarray(coords, dtype=float)
        _check_times(self.times, f"Points in {system}")
        shape = (() if times is None else (len(self.times),)) + (len(self.names), 3)
        if self.coords.shape != shape:
            raise ValueError(f"{self}: the coordinates have the shape {self.coords.shape}, not {shape}")

    def __repr__(self):
        when = 'fixed' if self.times is None else f'{len(self.times)} times'
        return f"<Points {self.name or ''} in {self.system}: {', '.join(self.names)}; {when}>"

    def __getitem__(self, name):
        if name not in self.names:
            raise KeyError(f"{self} has no point {name}")
        return self.coords[..., self.names.index(name), :]

    @property
    def dynamic(self):
        return self.times is not None

    def in_unit(self, unit):
        if unit == self.unit:
            return self
        if self.unit is None:
            raise ValueError(f"{self}: its unit is not known")
        return Points(self.names, units.convert(self.coords, self.unit, unit), self.system, self.times, unit, self.name)

    def at(self, times, max_gap=None):
        """At other times, interpolated linearly for each point, as Transformation.at. Fixed ones stay as they are; one time
        gives fixed ones."""
        if not self.dynamic:
            return self
        asked, wanted = _wanted(times)
        _check_increasing(self.times, self)
        coords = np.full((len(wanted),) + self.coords.shape[1:], np.nan)
        for p in range(len(self.names)):
            own = self.coords[:, p]
            exact, k, between, i, j, f = _neighbours(self.times, np.all(np.isfinite(own), axis=1), wanted, max_gap)
            coords[exact, p] = own[k]
            coords[between, p] = own[i] + f[:, np.newaxis] * (own[j] - own[i])
        if asked.ndim == 0:
            return Points(self.names, coords[0], self.system, None, self.unit, self.name)
        return Points(self.names, coords, self.system, asked, self.unit, self.name)


# ---------------------------------------------------------------------------------------------------------------------
# Many transformations, and the way between two systems
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class Piece:
    """A transformation that a Graph knows, see Graph.add."""
    source: str
    target: str
    load: object
    dynamic: bool
    start: float = None
    end: float = None
    rank: int = 0
    label: str = None
    max_gap: float = None

    def __str__(self):
        return self.label or f"{self.source} -> {self.target}"

    @cached_property
    def transformation(self):
        found = self.load() if callable(self.load) else self.load
        if (found.source, found.target, found.dynamic) != (self.source, self.target, self.dynamic):
            raise ValueError(f"{self} was announced as {'dynamic' if self.dynamic else 'fixed'} {self.source} -> {self.target}, "
                             f"but is {found}")
        return found

    @property
    def always(self):
        return not self.dynamic and self.start is None and self.end is None

    def covers(self, times):
        """For which times it is the one to ask: within start and end, and for a dynamic one from its first to its last
        sample, also where it is not known there."""
        start, end = self.start, self.end
        if self.dynamic:
            own = self.transformation.times
            if len(own) == 0:
                return np.zeros(len(times), dtype=bool)
            start, end = (own[0] if start is None else max(start, own[0])), (own[-1] if end is None else min(end, own[-1]))
        return (True if start is None else times >= start) & (np.ones(len(times), bool) if end is None else times <= end)


class Graph:
    """Transformations between many coordinate systems. Between two of them, there can be several: for different times, or
    with a rank that decides.

    default_times: function that gives the times of Route.at() without times.
    advice: what to do if nothing decides between several, added to the message of the error."""

    def __init__(self, default_times=None, advice=''):
        self.pieces, self.default_times, self.advice = [], default_times, advice

    def add(self, transformation, source=None, target=None, dynamic=None, start=None, end=None, rank=0, label=None,
            max_gap=None):
        """transformation: a Transformation, or a function that returns it when it is needed; then source, target and
        dynamic have to be given.
        start, end: when it holds, None for a side that is open. A dynamic one holds from its first to its last sample.
        rank: if several hold at the same time, the one with the lowest rank is used. Two with the same rank are an error.
        label: its name in messages. max_gap: see Transformation.at.
        """
        if isinstance(transformation, Transformation):
            source, target, dynamic = transformation.source, transformation.target, transformation.dynamic
        piece = Piece(source, target, transformation, bool(dynamic), start, end, rank, label, max_gap)
        self.pieces.append(piece)
        return piece

    @property
    def systems(self):
        return list(dict.fromkeys(system for piece in self.pieces for system in (piece.source, piece.target)))

    def _between(self, a, b):
        """[(piece, whether it is used backwards)] of the step a -> b"""
        return ([(piece, False) for piece in self.pieces if (piece.source, piece.target) == (a, b)] +
                [(piece, True) for piece in self.pieces if (piece.source, piece.target) == (b, a)])

    def routes(self, source, target):
        """All shortest ways from source to target, each as list of the systems that it passes."""
        for system in (source, target):
            if system not in self.systems:
                raise ValueError(f"There is no coordinate system {system}, only {', '.join(self.systems) or 'none'}")
        neighbours = {}
        for piece in self.pieces:
            neighbours.setdefault(piece.source, set()).add(piece.target)
            neighbours.setdefault(piece.target, set()).add(piece.source)
        before, level, seen = {source: []}, [source], {source}
        while level and target not in before:
            following = {}
            for system in level:
                for other in sorted(neighbours.get(system, ())):
                    if other not in seen:
                        following.setdefault(other, []).append(system)
            before.update(following)
            seen.update(following)
            level = list(following)
        if target not in before:
            raise ValueError(f"No transformations connect {source} with {target}")

        def ways(system):
            return [[system]] if system == source else [way + [system] for other in before[system] for way in ways(other)]
        return ways(target)

    def transformation(self, source, target):
        """The Route from source to target: over the fewest steps, and among several such ways, over the one whose pieces
        have the lowest ranks in sum."""
        ways = self.routes(source, target)
        ranks = [sum(min(piece.rank for piece, _ in self._between(a, b)) for a, b in zip(way, way[1:])) for way in ways]
        best = [way for way, rank in zip(ways, ranks) if rank == min(ranks)]
        if len(best) > 1:
            raise ValueError(f"There are several ways from {source} to {target}, and nothing says which one to use: "
                             + '; '.join(' -> '.join(way) for way in best) + self.advice)
        way, = best
        return Route(self, source, target, [(a, b, self._between(a, b)) for a, b in zip(way, way[1:])])


class Route:
    """The way from one coordinate system to another in a Graph. at() gives the transformation. Attributes:

    source, target
    systems         all that it passes, in this order
    fixed           whether it is the same for all times
    """

    def __init__(self, graph, source, target, steps):
        self.graph, self.source, self.target, self.steps = graph, source, target, steps
        self.systems = [source] + [b for _, b, _ in steps]
        self.fixed = all(len(pieces) == 1 and pieces[0][0].always for _, _, pieces in steps)

    def __repr__(self):
        return f"<Route {' -> '.join(self.systems)}>"

    def sample_times(self):
        """The times at which the source was measured: those of the samples of the first step of the way, from the source,
        that changes with time. Derivatives are best taken there. Empty for a fixed way."""
        for _, _, pieces in self.steps:
            found = [piece.transformation.times[piece.covers(piece.transformation.times)] for piece, _ in pieces if piece.dynamic]
            if found:
                return np.unique(np.concatenate(found))
        return np.zeros(0)

    def at(self, times=None, max_gap=None):
        """The Transformation source -> target at these times, NaN where a step is not known. Without times: at the default
        times of the graph. A fixed way gives a fixed one, as does a single time: the transformation of this moment.
        max_gap: for all steps, instead of what each piece has."""
        if self.fixed:
            times = None
        elif times is None:
            if self.graph.default_times is None:
                raise ValueError(f"{self} changes with time: at() needs times")
            times = self.graph.default_times()
        asked, wanted = (None, None) if times is None else _wanted(times)
        result = Transformation(self.source, self.source)  # for the way from a system to itself
        for number, (a, b, pieces) in enumerate(self.steps):
            step = self._step(a, b, pieces, wanted, max_gap, self.graph.advice)
            result = step if number == 0 else step * result
        if not result.dynamic:
            return result
        if asked.ndim == 0:
            return Transformation(self.source, self.target, result.R[0], result.t[0], unit=result.unit,
                                  values={name: value[0] for name, value in result.values.items()})
        return Transformation(self.source, self.target, result.R, result.t, asked, result.unit, result.values)

    @staticmethod
    def _step(a, b, pieces, wanted, max_gap, advice=''):
        if wanted is None or (len(pieces) == 1 and pieces[0][0].always):
            (piece, backwards), = pieces
            return piece.transformation.inv() if backwards else piece.transformation
        R, t = np.full((len(wanted), 3, 3), np.nan), np.full((len(wanted), 3), np.nan)
        open_, unit, first, values = np.ones(len(wanted), dtype=bool), None, True, {}
        by_rank = {}
        for piece, backwards in pieces:
            by_rank.setdefault(piece.rank, []).append((piece, backwards))
        for rank in sorted(by_rank):
            taken = np.zeros(len(wanted), dtype=bool)
            for piece, backwards in by_rank[rank]:
                mask = piece.covers(wanted) & open_
                if np.any(mask & taken):
                    others = ', '.join(str(p) for p, _ in by_rank[rank])
                    raise ValueError(f"{a} -> {b} is there several times for the same time, and nothing says which one to use: "
                                     f"{others}{advice}")
                taken |= mask
                if not np.any(mask):
                    continue
                found = piece.transformation
                found = found.at(wanted[mask], piece.max_gap if max_gap is None else max_gap)
                found = found.inv() if backwards else found
                unit, first = (found.unit if first else _unit_of(unit, found.unit, f"The pieces of {a} -> {b}")), False
                R[mask], t[mask] = found.R, found.t
                for name, value in found.values.items():
                    values.setdefault(name, np.full(len(wanted), np.nan))[mask] = value
            open_ &= ~taken
        return Transformation(a, b, R, t, wanted, unit, values)
