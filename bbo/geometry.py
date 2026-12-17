from __future__ import annotations

import warnings
from typing import Union

import numpy as np
from abc import abstractmethod
import scipy.spatial.transform
import numbers
from scipy.spatial.transform import Rotation
from scipy.spatial.transform import Slerp
from scipy.spatial.transform import RotationSpline


def best_fit_plane(points, axis=-1, tol=None, return_class="tuple") -> tuple | Mirror:
    points = np.asarray(points, dtype=float)
    pts = np.moveaxis(points, axis, -1)
    flat = pts.reshape(-1, pts.shape[-1])
    centroid = flat.mean(axis=0)
    centered = flat - centroid
    _, s, vh = np.linalg.svd(centered, full_matrices=False)

    if tol is not None and s[-1] < tol:
        raise ValueError("Points appear to be collinear.")

    normal = vh[-1] / np.linalg.norm(vh[-1])

    match return_class:
        case "tuple": return centroid, normal
        case "mirror": return Mirror(normal=normal, point_on_mirror=centroid)
        case _: raise Exception(f"Unknown return_class {return_class}")


def as_floating(*arrays, dtype=None, xp=np):
    """
    Converts to arrays of `xp` that share one floating point dtype, without widening what is given.

    The dtype is the one the inputs have: float32 stays float32 (an array module on a GPU should neither compute
    in float64 nor convert between types unasked). Only if the inputs differ, the usual promotion of the array
    module applies (float32 with float64 gives float64), and integer or boolean input becomes the float that this
    promotion gives with float32. Arrays that already have the dtype are returned as they are, not copied.

    Note that Python floats and lists of them become float64 in xp.asarray, as everywhere in numpy and cupy;
    pass `dtype` to choose.

    :param dtype: floating dtype to convert to, instead of the common dtype of the inputs
    :return: list of arrays
    """
    arrays = [xp.asarray(a) for a in arrays]
    if dtype is None:
        dtype = xp.result_type(*[a.dtype for a in arrays])
        if dtype.kind not in "fc":
            dtype = xp.result_type(dtype, xp.float32)
    return [a if a.dtype == dtype else a.astype(dtype) for a in arrays]


def best_fit_line(points, axis=-1, return_class="tuple", dtype=None, xp=np) -> tuple | Line:
    """
    Least squares line through a set of points (counterpart of best_fit_plane).

    :param points: array of points, vector components along `axis`; all other axes are flattened
    :param return_class: "tuple": (centroid, unit direction, rms distance of the points from the line),
        "line": Line(position=centroid, direction=unit direction)
    :param dtype: floating dtype to compute in. Default: the dtype of the points (see as_floating)
    :param xp: array module (numpy, cupy, ...). With return_class="line" the result is converted by Line.
    """
    points, = as_floating(points, dtype=dtype, xp=xp)
    pts = xp.moveaxis(points, axis, -1)
    flat = pts.reshape(-1, pts.shape[-1])
    centroid = flat.mean(axis=0)
    _, s, vh = xp.linalg.svd(flat - centroid, full_matrices=False)
    direction = vh[0]

    match return_class:
        case "tuple": return centroid, direction, xp.sqrt(xp.sum(s[1:] ** 2) / flat.shape[0])
        case "line": return Line(position=centroid, direction=direction, dtype=direction.dtype)
        case _: raise Exception(f"Unknown return_class {return_class}")


def closest_points_between_line_pairs(position_a, direction_a, position_b, direction_b, normalized=False,
                                      dtype=None, xp=np):
    """
    Closest approach of two lines, a and b (3d or any other dimension), for any number of such pairs.

    All arguments are (..., d) and are broadcast against each other: each element of the result belongs to one
    pair of lines. For every line of one set against every line of another, add axes: position_a[:, None],
    direction_a[:, None], position_b[None], direction_b[None]. Directions do not have to be normalized.

    This is the two-line case of intersect, in closed form: the point that intersect returns for two lines is the
    middle of the two points returned here, (point_a + point_b) / 2. Use intersect for the point where more than
    two lines meet. Use this function for two lines if
     * the points on the lines, their distance (the distance of the lines) or the positions along the lines
       (e.g. to tell what is behind a camera) are needed, which intersect does not return,
     * many pairs are computed: no linear system is solved (4 to 17 times faster for 12 x 12 to 100 x 100 pairs),
       and the pairs do not have to be written out as an array (pairs, 2, d),
     * the dtype is to be kept or another array module is used.
    The two differ in what counts as parallel: here lines closer than about 1e-6 rad (see below), in intersect
    closer than about 7e-6 rad (its determinant below 1e-10). Between these angles, and for nearly parallel lines
    in general, the results differ or only this function returns a point.

    :param normalized: True: the directions are unit vectors (not checked), their lengths are not computed. With
        directions of other lengths the result is then wrong.
    :param dtype: floating dtype to compute in. Default: the common dtype of the arguments (see as_floating)
    :param xp: array module (numpy, cupy, ...)
    :return: (point_a, point_b, t_a, t_b): the points position + t * direction on each line that are closest to the
        other line, shapes (..., d), (..., d), (...), (...). Their distance is the distance of the lines, their
        mean the "triangulated" point. Parallel lines give NaN: lines whose angle has a squared sine below 1e-12,
        or below 16 times the machine precision of the dtype if that is larger (2e-6 for float32).
    """
    position_a, direction_a, position_b, direction_b = as_floating(position_a, direction_a, position_b, direction_b,
                                                                   dtype=dtype, xp=xp)
    w = position_a - position_b
    ab = xp.sum(direction_a * direction_b, axis=-1)
    aw = xp.sum(direction_a * w, axis=-1)
    bw = xp.sum(direction_b * w, axis=-1)
    tolerance = max(1e-12, 16 * float(np.finfo(ab.dtype).eps))
    nan = xp.asarray(xp.nan, dtype=ab.dtype)
    if normalized:
        denominator = 1 - ab * ab
        denominator = xp.where(denominator > tolerance, denominator, nan)
        t_a = (ab * bw - aw) / denominator
        t_b = (bw - ab * aw) / denominator
    else:
        aa = xp.sum(direction_a * direction_a, axis=-1)
        bb = xp.sum(direction_b * direction_b, axis=-1)
        denominator = aa * bb - ab * ab
        denominator = xp.where(denominator > tolerance * aa * bb, denominator, nan)
        t_a = (ab * bw - bb * aw) / denominator
        t_b = (aa * bw - ab * aw) / denominator
    return position_a + t_a[..., None] * direction_a, position_b + t_b[..., None] * direction_b, t_a, t_b


def get_mirror_matrix(normal):
    normal = np.asarray(normal)
    H = np.eye(len(normal)) - 2 * np.outer(normal, normal.T) / np.linalg.norm(normal) ** 2
    return H


def circular_mean(angles:np.ndarray, axis=None, keepdims=False) -> np.ndarray:
    """
    Compute the circular mean of a list of angles (radians)
    """
    angles = np.array(angles)
    sin_sum = np.mean(np.sin(angles), axis=axis, keepdims=keepdims)
    cos_sum = np.mean(np.cos(angles), axis=axis, keepdims=keepdims)
    return np.arctan2(sin_sum, cos_sum)


class RaveledLine:
    def __init__(self, position, direction):
        self.position = position
        self.direction = direction

    def __getitem__(self, index):
        if index % 6 < 3:
            array = self.position
        else:
            array = self.direction
        return array.ravel()[index - (index // 6) * 3]

    def __setitem__(self, index, value):
        if index % 6 < 3:
            array = self.position
        else:
            array = self.direction
        array.ravel()[index - (index // 6) * 3] = value


class ElementRef(object):
    def __init__(self, obj, key):
        self.obj = obj
        self.key = key

    @property
    def value(self): return self.obj[self.key]

    @value.setter
    def value(self, value): self.obj[self.key] = value


def from_quat_rot(quats) -> Rotation:
    mask = ~np.any(np.isnan(quats), axis=1)
    res = Rotation.from_rotvec(np.full(shape=(len(mask), 3), fill_value=np.nan))
    res[mask] = Rotation.from_quat(quats[mask])
    return res


def from_rotvec_rot(rotvecs) -> Rotation:
    mask = ~np.any(np.isnan(rotvecs), axis=1)
    res = Rotation.from_rotvec(np.full(shape=(len(mask), 3), fill_value=np.nan))
    if np.any(mask):
        res[mask] = Rotation.from_rotvec(rotvecs[mask])
    return res


def angle_between(u, v, axis=-1, keepdims=False, normalize:bool=True, xp=np):
    """
    Return the angle(s) between two n-dimensional vectors in radians.

    Uses a numerically stable arctan2 formulation:
        θ = arctan2(‖u - v‖ · ‖u + v‖, 2 · (u·v))

    Parameters
    ----------
    u : array_like
        First input vector(s).
    v : array_like
        Second input vector(s). Must be broadcast-compatible with `u`.
    axis : int, optional
        Axis along which the vector components are stored (default -1).

    Returns
    -------
    angles : ndarray or float
        Angle(s) in radians between `u` and `v`, in [0, π].
        :param normalize: If True, normalize the input vectors before calculating the angle.
    """
    u = xp.asarray(u)
    v = xp.asarray(v)
    if normalize:
        u = u / xp.linalg.norm(u, axis=axis, keepdims=True)
        v = v / xp.linalg.norm(v, axis=axis, keepdims=True)

    dot = xp.sum(u * v, axis=axis, keepdims=keepdims)
    #Stable way to compute sqrt(||u||²||v||² - (u·v)²)
    num = xp.linalg.norm(u - v, axis=axis, keepdims=keepdims) * xp.linalg.norm(u + v, axis=axis, keepdims=keepdims)
    return xp.arctan2(num, 2 * dot)


def smoothrot(r:Rotation, kernel=(1, 2, 1), mode="valid") -> Rotation:
    kernel_len = len(kernel)
    n = len(r)
    res = list()
    for i in range(n):
        if mode == "valid":
            if i + kernel_len > n:
                continue
            res.append(mean_rot(r[i:i + kernel_len], weights=kernel))
            continue
        idx = np.arange(i, i + kernel_len)
        if mode == "same":
            idx = np.clip(idx, 0, len(r) - 1)
        elif mode == "wrap":
            idx = idx % len(r)
        elif mode == "reflect":
            idx = np.where(idx < 0, -idx, idx)
            idx = np.where(idx >= n, 2*n - idx - 2, idx)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        res.append(mean_rot(r[idx], weights=kernel))
    return Rotation.concatenate(res)


#Matrix shape is (...,3,3)
def rot_from_nanmatrix(matrices):
    if matrices.ndim == 2:
        if np.any(np.isnan(matrices)):
            return get_nan_rot()
        return Rotation.from_matrix(matrices)
    if matrices.ndim == 3:
        mask = ~np.any(np.isnan(matrices), axis=(-2, -1))
        res = get_nan_rot(len(matrices))
        if np.any(mask):
            res[mask] = Rotation.from_matrix(matrices[mask])
        return res

def isnan_rot(r, inverted=False) -> np.ndarray | bool:
    result = np.isnan(r.magnitude())
    if inverted:
        np.logical_not(result, out=result)
    return result

def rot_insert(arr, obj, values):
    if isinstance(arr, Rotation):
        result = get_nan_rot(len(arr) + len(obj))
    else:
        #Only for pytest
        result = np.empty(shape=(len(arr) + len(obj)))
    mask = np.ones(shape=len(arr), dtype=bool)
    mask = np.insert(mask, obj, False)
    result[mask] = arr
    result[~mask] = values
    return result


def nanmean_rot(r) -> Rotation:
    return r[isnan_rot(r, inverted=True)].mean()

def from_euler_rot(seq, angles, degrees=False):
    assert angles.shape[-1]==len(seq),  "Scipy > 1.17 expects last dimension to match sequence"
    if angles.ndim == 1:
        angles = angles[np.newaxis]
    res = get_nan_rot(len(angles))  # TODO: Support Scipy > 1.17 rotation shapes
    mask = ~np.isnan(angles)
    if len(mask.shape) > 1:
        mask = np.all(mask, axis=-1)
    res[mask] = Rotation.from_euler(seq, angles[mask], degrees=degrees)
    return res

def inverse_rot(r:Rotation) -> Rotation:
    mask = np.logical_not(isnan_rot(r))
    if isinstance(mask, np.ndarray):
        res = get_nan_rot(len(r))
        if np.count_nonzero(mask) != 0:
            res[mask] = r[mask].inv()
        return res
    if mask:
        return r.inv()
    if not mask:
        return r
    raise Exception(f'Input type not supported {type(r)}')


def rotation_gradient(rot:Rotation) -> Rotation:
    inv_rot = inverse_rot(rot)
    res = multiply_rot(rot[:-2], inv_rot[2:])
    res = np.asarray(
        [(multiply_rot(rot[0], inv_rot[1])).as_rotvec(), *res.as_rotvec() / 2,
         (multiply_rot(rot[-1], inv_rot[-2])).as_rotvec()])
    return Rotation.from_rotvec(res)


def mean_rot(r, weights=None, ignore_nan=True):
    mask = ~isnan_rot(r)
    if np.any(mask) if ignore_nan else np.all(mask):
        return r[mask].mean(weights=None if weights is None else np.asarray(weights)[mask])
    return Rotation.from_rotvec(np.full(fill_value=np.nan, shape=3))


def multiply_rot(lhs, rhs):
    lmask, rmask = isnan_rot(lhs), isnan_rot(rhs)
    mask = ~np.logical_or(lmask, rmask)
    if isinstance(mask, np.ndarray):
        res = Rotation.from_rotvec(np.full(fill_value=np.nan, shape=(len(mask), 3)))
        if not np.any(mask):
            return res
        if isinstance(lmask, np.ndarray):
            lhs = lhs[mask]
        if isinstance(rmask, np.ndarray):
            rhs = rhs[mask]
        res[mask] = lhs * rhs
        return res
    if mask:
        return lhs * rhs
    if not mask:
        return Rotation.from_rotvec(np.full(fill_value=np.nan, shape=3))
    raise Exception(f'Input type not supported {type(lhs)} {type(rhs)}')


def apply_rot(r:Rotation, vec:np.ndarray):
    res = np.einsum('...ij,...j->...i', r.as_matrix(), vec)
    return res
    #return vec @ np.swapaxes(r.as_matrix(), -1, -2)
    #mask = ~isnan_rot(r)
    #shape = vec.shape
    #if isinstance(mask, np.ndarray):
    #    res = np.full(shape=(len(mask), 3), fill_value=np.nan)
    #    if vec.ndim >= 2:
    #        vec = vec[...,mask,:]
    #    res[...,mask,:] = r[mask].apply(vec)
    #    return res
    #if mask: # Single rotation
    #    return r.apply(vec.reshape(-1,3)).reshape(*shape)
    #assert mask == False
    #return np.full(shape=vec.shape, fill_value=np.nan)



def divlim(divident, divisor, fill_value=0):
    """
    Division that returns fill_value if both divident and divisor are 0
    :param divident:
    :param divisor:
    :param fill_value:
    :return:
    """
    out = np.full(shape=np.broadcast(divident, divisor).shape, fill_value=fill_value, dtype=np.result_type(divident, divisor, fill_value))
    return np.divide(divident, divisor, out=out, where=(divident != 0) | (divisor != 0))


def cart2equidist(vec, cart="xyz", equidist="rxy", invertaxis="", degrees=False):
    """
    Converts cartesian to equidistant coordinates
    """
    vec = np.moveaxis(np.asarray(vec),-1,0)
    vec = vec[([cart.index(a) for a in "xyz"],)]
    for a in invertaxis:
        idx = "xyz".index(a)
        vec[idx] = -vec[idx]
    x, y, z = vec
    xy = np.square(x) + np.square(y)
    norm = np.sqrt(xy + np.square(z))
    xy = np.sqrt(xy)
    length = np.arctan2(xy, -z)
    if isinstance(length, np.ndarray):
        np.divide(length, xy, where=xy!=0, out=length)
    else:
        length = length / xy if xy != 0 else 1
    res = [norm, x * length, y * length]
    if degrees:
        res[1] = np.rad2deg(res[1])
        res[2] = np.rad2deg(res[2])
    return np.stack([res["rxy".index(a)] for a in equidist], axis=-1)


def smooth(data:Rotation|np.ndarray|RigidTransform,
           times:np.ndarray,
           sigma:None|float,
           num_neighbors:int,
           sides=("left","right")) -> Rotation|np.ndarray|RigidTransform:
    if sigma is None or sigma == 0:
        return data
    if isinstance(data, RigidTransform):
        translation = smooth(data.translation, times, sigma, num_neighbors)
        rotation = smooth(data.rotation, times, sigma, num_neighbors)
        return RigidTransform(rotation=rotation, translation=translation)
    if isinstance(data, Rotation):
        num_elements = len(data)
        #Equivalent but slower path for Rotations
        res = Rotation.identity(len(times))
        for i in range(num_elements):
            lhs = max(0, i - num_neighbors // 2)
            rhs = min(num_elements, i + num_neighbors // 2)
            kernel = np.exp(-np.square(times[lhs:rhs] - times[i]) / (2 * sigma ** 2))
            res[i] = mean_rot(data[lhs: rhs], weights=kernel)
        return res
    num_elements = data.shape[0]

    accumulated_weights = np.full(shape = num_elements, dtype=float, fill_value=1)
    result = np.copy(data)
    factor = 1 / (2 * sigma ** 2)
    expand_dims = (...,) + (np.newaxis,) * (data.ndim - 1)

    for shift in range(1, min(num_neighbors // 2, len(data)-1)):
        weights = np.exp(-np.square(times[:-shift] - times[shift:]) * factor)
        if "left" in sides:
            accumulated_weights[:-shift] += weights
            result[:-shift] += weights[expand_dims] * data[shift:]
        if "right" in sides:
            accumulated_weights[shift:] += weights
            result[shift:] += weights[expand_dims] * data[:-shift]
    result /= accumulated_weights[expand_dims]
    return result


# TODO: combine with smooth() (and smoothrot()): smooth() has its window in samples, and treats missing samples
#  differently for rotations (filled) and arrays (their neighbors get lost, too)
def smooth_gaussian(data:Rotation|np.ndarray|RigidTransform,
                    times:np.ndarray,
                    sigma:None|float,
                    truncate:float=4.0) -> Rotation|np.ndarray|RigidTransform:
    """
    Smooths samples with a Gaussian in time: each one becomes the weighted mean of those around it. Rotations are
    averaged as rotations (as Rotation.mean()), not by component.

    Missing samples (NaN) stay missing, and have no influence on others. Next to them and at both ends, the mean is taken
    from what is there, so it is shifted towards that side if the data move.
    :param data: n samples. Arrays have the shape (n, ...), NaN is treated for each element on its own
    :param times: (n,) strictly increasing, not necessarily equidistant
    :param sigma: Standard deviation of the Gaussian, in the unit of times. None or 0: no smoothing
    :param truncate: Samples further away than this many sigma are not used
    """
    if sigma is None or sigma == 0:
        return data
    if isinstance(data, RigidTransform):
        rotation, translation = data.rotation, data.translation
        return RigidTransform(
            rotation=rotation if rotation.single else smooth_gaussian(rotation, times, sigma, truncate),
            translation=translation if translation.ndim < 2 else smooth_gaussian(translation, times, sigma, truncate))
    if isinstance(data, Rotation):
        # The mean rotation is the main axis of the quaternions, for which q and -q are the same
        quats = data.as_quat()
        axes = smooth_gaussian(quats[:, :, np.newaxis] * quats[:, np.newaxis, :], times, sigma, truncate)
        valid = ~np.any(np.isnan(axes), axis=(1, 2))
        result = get_nan_rot(len(quats))
        if np.any(valid):
            result[valid] = Rotation.from_quat(np.linalg.eigh(axes[valid])[1][..., -1])
        return result

    data, times = np.asarray(data, dtype=float), np.asarray(times)
    if times.shape != data.shape[:1]:
        raise ValueError(f"Need one time per sample, got times {times.shape} for data {data.shape}")
    if not np.all(np.diff(times) > 0):
        raise ValueError("Times have to be strictly increasing")
    if sigma < 0:
        raise ValueError(f"sigma must not be negative, got {sigma}")
    valid = ~np.isnan(data)
    values = np.where(valid, data, 0)
    result, sum_weights = values.copy(), valid.astype(float)
    for shift in range(1, len(data)):
        distance = (times[shift:] - times[:-shift]) / sigma
        if np.min(distance) > truncate:
            break
        weights = np.where(distance <= truncate, np.exp(-0.5 * np.square(distance)), 0)
        weights = weights.reshape(-1, *(1,) * (data.ndim - 1))
        result[:-shift] += weights * values[shift:]
        result[shift:] += weights * values[:-shift]
        sum_weights[:-shift] += weights * valid[shift:]
        sum_weights[shift:] += weights * valid[:-shift]
    return np.divide(result, sum_weights, out=np.full(data.shape, np.nan), where=valid)


def equidist2cart(vec, cart="xyz", equidist="rxy", invertaxis="", degrees=False):
    """
    Converts equidistant to cartesian coordinates
    """
    vec = np.moveaxis(np.asarray(vec), -1,0)
    indices = [equidist.find(a) for a in "rxy"]
    radius = vec[indices[0]] if indices[0] > -1 else 1
    xequidist, yequidist = vec[indices[1]], vec[indices[2]]
    if degrees:
        xequidist = np.deg2rad(xequidist)
        yequidist = np.deg2rad(yequidist)
    radius2d = np.sqrt(np.square(xequidist) + np.square(yequidist))
    div = divlim(np.sin(radius2d), radius2d, fill_value=1) * radius
    res = [div * xequidist, div * yequidist, -np.cos(radius2d) * radius]
    for a in invertaxis:
        idx = "xyz".index(a)
        res[idx] = -res[idx]
    return np.stack([res["xyz".index(a)] for a in cart], axis=-1)


def spherical2cart(vec, cart="xyz", sph="ria", invertaxis="", center_inclination=False, degrees=False):
    """
    Converts spherical to cartesian coordinates according to physical definition
    https://en.wikipedia.org/wiki/Spherical_coordinate_system#Coordinate_system_conversions.
    Norm gives the length of the incoming vector
    Inclination gives the rotaton for x-y-plane to z
    Azimuth rotates around the Longitude on the x-y-plane
    Parameters
    ----------
    vec
    cart
    sph
    degrees
    """
    vec = np.moveaxis(np.asarray(vec), -1,0)
    indices = [sph.find(a) for a in "ria"]
    radius = vec[indices[0]] if indices[0] > -1 else 1
    inclination, azimuth = vec[indices[1]], vec[indices[2]]
    if degrees:
        inclination = np.deg2rad(inclination)
        azimuth = np.deg2rad(inclination)
    if center_inclination:
        inclination += np.pi / 2
    rsin = radius * np.sin(inclination)
    res = [rsin * np.cos(azimuth), rsin * np.sin(azimuth), radius * np.cos(inclination)]
    for a in invertaxis:
        idx = "xyz".index(a)
        res[idx] = -res[idx]
    return np.stack([res["xyz".index(a)] for a in cart], axis=-1)


def cart2spherical(
        vec,
        cart:str="xyz",
        sph:str="ria",
        invertaxis:str="",
        center_inclination:bool=False,
        degrees:bool=False,
        xp=np):
    """
    Converts cartesian to spherical coordinates according to physical definition
    https://en.wikipedia.org/wiki/Spherical_coordinate_system#Coordinate_system_conversions.
    Norm gives the length of the incoming vector
    Inclination gives the rotaton for x-y-plane to z
    Azimuth rotates around the Longitude on the x-y-plane
    Parameters
    ----------
    Returns
    :param xp:
    :param vec:
    :param sph:
    :param cart:
    :param degrees:
    :param center_inclination:
    :param invertaxis:

    """
    vec = xp.moveaxis(xp.asarray(vec), -1, 0)
    vec = vec[([cart.index(a) for a in "xyz"],)]
    for a in invertaxis:
        idx = "xyz".index(a)
        vec[idx] = -vec[idx]
    x, y, z = vec
    sum = xp.square(x) + xp.square(y)
    azimuth = xp.arctan2(y, x)
    inclination = xp.arctan2(xp.sqrt(sum), z)
    if center_inclination:
        inclination -= xp.pi / 2
    if degrees:
        azimuth = xp.rad2deg(azimuth)
        inclination = xp.rad2deg(inclination)
    res = [xp.sqrt(sum + xp.square(z)), inclination, azimuth]
    return xp.stack([res["ria".index(a)] for a in sph], axis=-1)


def flip_quaternions(rot):
    flips = (np.sum(rot[:-1] * rot[1:], axis=-1) < 0).astype(int)
    flips = np.cumsum(flips) % 2
    flips = np.insert(flips, 0, 0)
    flips = np.round(flips * 2 - 1)
    return rot * flips[:, np.newaxis]



class Line:
    def __init__(self, position=None, direction=None, lines=None, dtype=np.float64):
        if lines is not None:
            assert position is None
            assert direction is None
            position = [l.position for l in lines]
            direction = [l.direction for l in lines]
        self.position = np.asarray(position, dtype=dtype)
        self.direction = np.asarray(direction, dtype=dtype)
        if not np.array_equal(self.position.shape, self.direction.shape):
            raise Exception(f"Shapes have to be equal for position and direction, got {self.position.shape} and {self.direction.shape}")
        self.shape = self.position.shape
        self.dtype = dtype

    def transform_internal_array(self, functional):
        self.position = functional(self.position)
        self.direction = functional(self.direction)

    def intersect(self):
        return intersect(self.position, self.direction)

    def get_endpoints(self):
        return np.asarray((self.position, self.position + self.direction))

    def __repr__(self):
        return f"{self.position} + t * {self.direction}"

    def __str__(self):
        return f"{self.position} + t * {self.direction}"

    def __getitem__(self, key):
        return Line(position=self.position[key], direction=self.direction[key])

    def __setitem__(self, index, value):
        self.position[index] = value.position
        self.direction[index] = value.direction

    def reshape(self, *newshape):
        return Line(position=self.position.reshape(*newshape),
                    direction=self.direction.reshape(*newshape))

    def transpose(self, axes=None):
        return Line(position=self.position.transpose(axes),
                    direction=self.direction.transpose(axes))

    @staticmethod
    def concatenate(lines: list|tuple|np.ndarray, axis=None):
        if axis is None:
            return Line(position=np.stack([l.position for l in lines], axis=0),
                        direction=np.stack([l.direction for l in lines], axis=0))
        return Line(position=np.concatenate([l.position for l in lines], axis=axis),
                    direction=np.concatenate([l.direction for l in lines], axis=axis))


    def get_projection_t(self, position):
        position = np.asarray(position) - self.position
        return np.sum(position * self.direction, axis=-1) / np.sum(self.direction * self.direction, axis=-1)

    def project(self, position):
        t = self.get_projection_t(position)
        return self.position + t[..., np.newaxis] * self.direction

    def is_single(self):
        return self.position.ndim == 1

    def __len__(self):
        #Show same behavior as numpy arrays
        if self.is_single():
            raise Exception('len() of unsized object')
        return self.position.shape[0]

    def __eq__(self, other):
        if isinstance(other, Line):
            return np.array_equal(self.position, other.position) and np.array_equal(self.direction, other.direction)
        return False

    def isnan(self):
        return np.logical_or(np.any(np.isnan(self.position), axis=-1), np.any(np.isnan(self.direction), axis=-1))

    def calc_min_point_dist(self, x, outer=False) -> np.ndarray | float:
        """Return the minimum distances of points from line(s)
        :param x: Nx3 array of points
        :param outer: if True, return the distance matrix
        :return: (N,) array of distances if N matches the number of lines and outer is False
        :return: (N, M) array of distances if N is different from M (number of lines) and outer is True
        """
        return point_line_distance(self.position, self.direction / np.linalg.norm(self.direction, axis=-1, keepdims=True), x, outer=outer)

    def distance_to_point(self, x, outer=False) -> np.ndarray | float:
        return self.calc_min_point_dist(x, outer=outer)

    def normalize(self):
        self.direction /= np.linalg.norm(self.direction, axis=-1, keepdims=True)

    def copy(self):
        return Line(position=np.copy(self.position), direction=np.copy(self.direction))

    def ravel(self, index=None):
        if index is not None:
            if index % 6 < 3:
                array = self.position
            else:
                array = self.direction
            return ElementRef(obj=array.ravel(), key=index - (index // 6) * 3)
        return RaveledLine(position=self.position, direction=self.direction)


class GeometricTransformation:
    @abstractmethod
    def apply(self, vec:Union[np.ndarray, Line], only_linear=False):
        pass

    @abstractmethod
    def as_matrix(self, shape=None):
        pass

    @abstractmethod
    def inv(self):
        pass

    @abstractmethod
    def get_unit_volume(self):
        pass

    @abstractmethod
    def __mul__(self, other):
        pass

    @abstractmethod
    def get_scaling(self):
        pass

    @staticmethod
    def from_dict(data:dict):
        datatype = data["type"]
        match datatype:
            case "AffineTransformation":
                return AffineTransformation.from_dict(data)
            case "RigidTransform":
                return RigidTransform.from_dict(data)
            case _:
                raise ValueError(f"Cannot parse GeometricTransformation from type {datatype}")


class IdentityTransformation(GeometricTransformation):
    def __init__(self, dim, shape=None):
        self.dim = dim
        self.shape = shape
        self.ndim = (1 if isinstance(shape, numbers.Number) else len(shape)) if shape is not None else 0

    def apply(self, vec, only_linear=False):
        if self.shape is None:
            return vec
        if isinstance(vec, numbers.Number):
            return np.full(shape=self.shape, fill_value=vec)
        vec_shape = vec.shape[:-1]  # hide vector dimension

        try:
            np.broadcast_shapes(self.shape, vec_shape)
        except ValueError:
            raise ValueError(
                f"Input shape {vec.shape} does not broadcast with expected shape {self.shape}"
            )

        return vec

    def as_matrix(self, shape=None):
        return np.eye(self.dim + 1)

    def inv(self):
        return self

    def get_unit_volume(self):
        return 1 if self.shape is None else np.ones(shape=self.shape)

    def get_scaling(self):
        return 1 if self.shape is None else np.ones(shape=self.shape)

    def __mul__(self, other):
        if isinstance(other, IdentityTransformation) and other.dim != self.dim:
            raise ValueError(f"Cannot multiply IdentityTransformations of different dimensions, got {self.dim} and {other.dim}")
        return other


class RigidTransform(GeometricTransformation):
    def __init__(self,
                 rotation: Rotation|np.ndarray = Rotation.identity(),
                 translation=None,
                 rotation_type=None):
        if translation is None:
            translation = np.zeros(shape=3 if rotation.single else (1, 3))
        if isinstance(rotation, np.ndarray):
            rs = rotation.shape
            # TODO: Use translation length for further identification if possible
            if rotation_type == "quaternion" or rs[-1] == 4:
                rotation = Rotation.from_quat(rotation)
            elif rotation_type == "matrix" or len(rs) == 3 and rs[-1] == 3 and rs[-2] == 3:
                rotation = Rotation.from_matrix(rotation)
            elif rotation_type == "rotvec" or len(rs) == 2 and rs[-1] == 3 and not rs[-2] == 3:
                # Note that this indistinguishable form euler, which we generally do not support
                rotation = Rotation.from_rotvec(rotation)
            elif len(rs) == 1 and rs[-1] == 3:
                # Note that this indistinguishable form euler, which we generally do not support
                rotation = Rotation.from_rotvec(rotation)
            else:
                raise ValueError(f"Could not reliably determine type of rotation: {rs}")

        self.rotation:Rotation = rotation
        self.translation:np.ndarray = translation
        self.single = rotation.single and translation.ndim < 2
        self.shape = () if self.single else self.translation.shape[:-1] if self.translation.ndim >= 2 else (len(self.rotation),)
        self.ndim = len(self.shape)
        assert rotation.single or translation.ndim < 2 or len(self.rotation) == len(self.translation), f"Rotation and translation have to have same length, got {len(self.rotation)} and {len(self.translation)}"

    def get_scaling(self):
        return 1

    @staticmethod
    def identity_like(other: tuple | list | np.ndarray | numbers.Number):
        if isinstance(other, numbers.Number):
            return RigidTransform.identity()
        if isinstance(other, list | tuple):
            return RigidTransform.identity(shape=len(other))
        if isinstance(other, np.ndarray):
            return RigidTransform.identity(shape=other.shape)
        raise TypeError(f"Datatype {type(other)} not understood")

    def is_single(self):
        return self.single

    @staticmethod
    def identity(shape: tuple | list | np.ndarray | numbers.Number | None = None):
        if isinstance(shape, numbers.Number):
            shape = (shape,)
        #TODO this is hacky and can change with new version of scipy
        r = Rotation.identity(np.prod(shape)) if shape is not None and len(shape) > 0 else Rotation.identity()
        return RigidTransform(rotation=r, translation=np.zeros(shape=(*shape,3)))

    @staticmethod
    def align_points(
            a:np.ndarray|list|dict,
            b:np.ndarray|list|dict,
            weights:None|np.ndarray|list|dict=None,
            ignore_nans=False) -> tuple[RigidTransform, float]:
        """
        Aligns two sets of points a and b using the Kabsch algorithm: align_points(..., keep_scale=True), see there.
        :return: RigidTransform object representing the rotation and translation that aligns b to a, ie RT(b) ≈ a,
            and the square root of the (weighted) sum of squared distances after alignment.
        """
        return align_points(a, b, weights=weights, keep_scale=True, ignore_nans=ignore_nans, return_class="transform")

    @staticmethod
    def from_matrix(matrix):
        np.testing.assert_allclose(matrix[..., 3, 0:4], np.asarray([0, 0, 0, 1]))
        return RigidTransform(rotation=Rotation.from_matrix(matrix[..., 0:3, 0:3]), translation=matrix[..., 0:3, 3])

    @staticmethod
    def from_dict(data:dict):
        if data["type"] != "RigidTransform":
            raise ValueError(f"Cannot parse RigidTransform from type {data['type']}")
        rotation = np.asarray(data["rotation"])
        translation = np.asarray(data["translation"])
        return RigidTransform(rotation=Rotation.from_quat(rotation), translation=translation)

    def to_dict(self):
        return {
            "type": "RigidTransform",
            "rotation": self.rotation.as_quat().tolist(),
            "translation": self.translation.tolist()
        }

    def apply(self, vec, only_linear=False):
        if isinstance(vec, Line):
            return Line(position=self.apply(vec.position), direction=self.apply(vec.direction, only_linear=True))
        vec = apply_rot(self.rotation, vec)
        if not only_linear:
            vec = vec + self.translation

        return vec

    def get_unit_volume(self):
        return 1

    def apply_broadcast(self, vec):
        # Return a [shape transforms] x [shape vecs] array of vectors
        new_vec = self.rotate_broadcast(vec)

        #Fill in singular dimensions
        translations = np.expand_dims(self.translation,
                                      [self.translation.ndim - 1 + n for n in range(vec.ndim - 1)])
        new_vec += translations

        return new_vec

    def rotate(self, vec):
        return self.apply(vec, only_linear=True)

    def rotate_broadcast(self, vec):
        rot_mats = self.rotation.as_matrix()
        # Somehow was unsuccessful with ellipsis ...
        matrices_subscript = ''.join(chr(ord('a') + i) for i in range(rot_mats.ndim - 2))
        vectors_subscript = ''.join(chr(ord('a') + rot_mats.ndim - 2 + i) for i in range(vec.ndim - 1))
        einsum = f'{matrices_subscript}ij,{vectors_subscript}j->{matrices_subscript}{vectors_subscript}i'
        new_vec = np.einsum(einsum, rot_mats, vec)
        return new_vec

    def apply_on_vector(self, vec):
        return self.apply(vec, only_linear=True)

    def __getitem__(self, key):
        assert not self.single
        rotation = self.rotation if self.rotation.single else self.rotation[key]
        translation = self.translation if self.translation.ndim < 2 else self.translation[key]
        return RigidTransform(rotation=rotation, translation=translation)

    def __setitem__(self, index, value):
        self.rotation[index] = value.rotation
        self.translation[index] = value.translation

    def __len__(self):
        if not self.rotation.single:
            return len(self.rotation)
        if self.translation.ndim > 1:
            return len(self.translation)
        raise Exception('len() of unsized object')

    def __eq__(self, other):
        if isinstance(other, RigidTransform):
            return np.array_equal(self.rotation, other.rotation) and np.array_equal(self.translation, other.translation)
        return False

    def __mul__(self, other):
        if isinstance(other, RigidTransform):
            return RigidTransform(rotation=multiply_rot(self.rotation, other.rotation),
                                  translation=self.rotation.apply(other.translation) + self.translation)
        if isinstance(other, (Mirror, AffineTransformation)):
            return AffineTransformation(self.as_matrix() @ other.as_matrix())
        raise Exception(f"Type of {other} not supported")

    def as_matrix(self, shape=None):
        if shape is None:
            shape = (4, 4)
        if not self.single:
            shape = (len(self), *shape)

        res = np.zeros(shape=shape, dtype=float)
        res[...,0:3, 0:3] = self.rotation.as_matrix()
        res[...,0:3, 3] = self.translation
        rg = np.arange(3, np.maximum(3, np.min(shape)))
        res[(rg, rg)] = 1
        return res

    def inv(self) -> RigidTransform:
        rotinv = inverse_rot(self.rotation)
        return RigidTransform(rotation=rotinv, translation=-rotinv.apply(self.translation))

    def get_rotation(self):
        return self.rotation

    def get_translation(self):
        return self.translation

    def isnan(self):
        return np.logical_or(isnan_rot(self.rotation), np.any(np.isnan(self.translation), axis=-1))

    @staticmethod
    def concatenate(list:RigidTransform):
        return RigidTransform(rotation=Rotation.concatenate([tr.rotation for tr in list]),
                              translation=np.asarray([tr.translation for tr in list]))

    def as_map(self, prefix="", suffix="", flip_quats=False):
        rot = self.rotation.as_quat()
        if flip_quats:
            rot = flip_quaternions(rot)
        return {
            f"{prefix}x{suffix}": self.translation[..., 0],
            f"{prefix}y{suffix}": self.translation[..., 1],
            f"{prefix}z{suffix}": self.translation[..., 2],
            f"{prefix}rx{suffix}": rot[..., 0],
            f"{prefix}ry{suffix}": rot[..., 1],
            f"{prefix}rz{suffix}": rot[..., 2],
            f"{prefix}rw{suffix}": rot[..., 3]}

    @staticmethod
    def from_map(map, suffix=""):
        return RigidTransform(rotation=Rotation.from_quat((map[np.char.add(['rx', 'ry', 'rz', 'rw'], suffix)])),
                              translation=np.asarray((map[np.char.add(['x', 'y', 'z'], suffix)])))

    def interpolate(self, times, fill_boundary="nan", interpolation_method="linear"):
        rotation_interpolation = slerp(times=times, rots=self.rotation, fill_boundary=fill_boundary, interpolation_method=interpolation_method)

        # TODO: interp1d is legacy API. This should be reimplemented, np.interp would be an option
        if fill_boundary == "constant":
            fill_value = self.get_translation()[(0, -1),]
            translation_interpolation = [
                scipy.interpolate.interp1d(times, traj, kind=interpolation_method, bounds_error=False,
                                           fill_value=(fill_value[0,i], fill_value[1,i])) for i, traj in enumerate(np.moveaxis(self.translation, -1, 0))]
        elif fill_boundary == "nan":
            translation_interpolation = [
                scipy.interpolate.interp1d(times, traj, kind=interpolation_method, bounds_error=False,
                                           fill_value=fill_boundary) for traj in np.moveaxis(self.translation, -1, 0)]
        else:
            raise Exception(f"Boundary {fill_boundary} not known")

        return lambda interptimes: RigidTransform(rotation=rotation_interpolation(interptimes), translation=np.stack([ti(interptimes) for ti in translation_interpolation], axis=-1))

    def mean(self, weights=None):
        return RigidTransform(rotation=mean_rot(self.rotation, weights=weights), translation=np.average(self.translation, axis=0, weights=weights))

    def nanmean(self, keepdims=False, weights=None):
        valid = ~self.isnan()
        return RigidTransform(rotation=self.rotation[valid], translation=self.translation[valid]).mean(weights=weights[valid] if weights is not None else None)

    def __repr__(self):
        return f"RigidTransform(rotation={self.rotation.as_quat()}, translation={self.translation})"

    def __str__(self):
        return f"RigidTransform(rotation={self.rotation.as_quat()}, translation={self.translation})"


def interp_nd(x, xp, fp, **kwargs):
    """
    Multidimensional wrapper for np.interp.


    Parameters
    ----------
    x : (...,) array_like
    The x-coordinates at which to evaluate the interpolated values.
    xp : (M,) array_like
    The x-coordinates of the data points, must be increasing.
    fp : (M, *shape) array_like
    The y-coordinates of the data points, same length as xp,
    followed by arbitrary trailing dimensions.
    **kwargs : dict, optional
    Additional keyword arguments passed to np.interp (e.g., left, right, period).


    Returns
    -------
    out : (..., *shape) ndarray
    Interpolated values, with `x` broadcast to leading dimension(s)
    and trailing dimensions from `fp`.
    """
    x = np.asarray(x)
    xp = np.asarray(xp)
    fp = np.asarray(fp)

    if xp.ndim != 1:
        raise ValueError(f"xp must be 1D and not {xp.ndim}D")
    if fp.shape[0] != xp.shape[0]:
        raise ValueError(f"First dimension of fp {fp.shape[0]} must match xp {xp.shape[0]}")

    orig_shape = fp.shape[1:]
    fp_flat = fp.reshape(fp.shape[0], -1)

    out = np.stack([
        np.interp(x, xp, fp_flat[:, j], **kwargs)
        for j in range(fp_flat.shape[1])
    ], axis=-1)

    return out.reshape(x.shape + orig_shape)


def get_nan_rot(size=None):
    if size == 0:
        return Rotation.identity(0)
    if size is None:
        return Rotation.from_rotvec(np.full(shape=3, fill_value=np.nan))
    array = np.full(fill_value=np.nan, shape=(size, 3)) if size is None else np.full(fill_value=np.nan, shape=(size, 3))
    return Rotation.from_rotvec(array)


@staticmethod
def slerp(times, rots, fill_boundary="nan", interpolation_method="linear", sort=True):
    assert not np.any(np.isnan(times))
    if sort:
        sorted_indices = np.argsort(times)
        times = times[sorted_indices]
        rots = rots[sorted_indices]
    assert np.all(times[:-1] <= times[1:]), f'times must be sorted {np.nonzero(~(times[:-1] <= times[1:]))}'

    if len(times) == 0:
        return lambda etimes: get_nan_rot(len(etimes))
    else:
        match interpolation_method:
            case "nearest":
                mtimes = times
                ctimes = np.convolve(times, (0.5, 0.5), mode="valid") if len(times) != 0 else times

                def find_nearest(etimes):
                    idx = np.searchsorted(ctimes, etimes, side="left")
                    return rots[idx]

                interp = find_nearest
            case "linear":
                mask = isnan_rot(rots, inverted=True)
                mtimes = times[mask]
                interp = Slerp(mtimes, rots[mask])
            case "quadratic":
                mask = isnan_rot(rots, inverted=True)
                mtimes = times[mask]
                interp = RotationSpline(mtimes, rots[mask])
            case _:
                raise Exception(f"Interpolation method {interpolation_method} not known")

    tmin, tmax = (mtimes[0], mtimes[-1]) if len(mtimes) != 0 else (np.inf, -np.inf)
    # Open bins to the left and right of the original time bins should not be considered
    # note that this dumps the last time value when "interpolating" identical,
    # as it belongs to the last bin that is open to the right
    nan_mask = np.zeros(len(rots)+2, dtype=bool)
    nan_mask[1:-1] = isnan_rot(rots)

    def funct(interptimes:Union[int, float, np.ndarray]):
        scalar_input = np.isscalar(interptimes) or (isinstance(interptimes, np.ndarray) and interptimes.ndim == 0)
        interptimes = np.atleast_1d(np.asarray(interptimes, dtype=float)).copy()

        if interptimes.size == 0:
            return get_nan_rot(0) if not scalar_input else get_nan_rot(0)

        low = interptimes < tmin
        high = interptimes > tmax
        interptimes[low] = tmin
        interptimes[high] = tmax
        res = interp(interptimes)
        match fill_boundary:
            case "nan":
                replace_mask = np.logical_or(low, high)
                res[replace_mask] = Rotation.from_rotvec(np.full(fill_value=np.nan, shape=3))
            case "constant":
                pass
            case _:
                raise Exception(f"Boundary {fill_boundary} not known")
        if interpolation_method != "nearest":
            indices = np.digitize(interptimes, times)
            to_nan_mask = nan_mask[indices] | (nan_mask[indices+1] & (times[indices-1]!=interptimes))
            count = np.count_nonzero(to_nan_mask)
            if count > 0:
                res[to_nan_mask] = get_nan_rot(np.count_nonzero(to_nan_mask))

        # If the caller provided a single scalar, return a single Rotation instead of a length-1 Rotation
        if scalar_input:
            res = res[0]
        return res
    return funct


def intersect(bases, vecs):
    """
    Compute the intersection point of a set of lines in an arbitrary-dimensional space.

    Each line is defined by a base point and a direction vector.
    The function calculates the intersection point by projecting the base points onto
    the null spaces of the direction vectors, then solving the resulting linear system.

    Parameters:
    -----------
    bases : numpy.ndarray
        An array of shape (n, d) where each row represents the base point of a line in d-dimensional space.
    vecs : numpy.ndarray
        An array of shape (n, d) where each row represents the direction vector of a line in d-dimensional space.

    Returns:
    --------
    numpy.ndarray
        A 1D array of shape (d,) representing the intersection point of the lines.
        If the input data is invalid, or if the lines do not intersect uniquely,
        the function returns an array filled with NaN.
    """
    bases = np.asarray(bases)
    vecs = np.asarray(vecs)
    ray_ok = ~np.any(np.isnan(bases) | np.isnan(vecs), axis=-1)
    if len(bases.shape) == 2:
        bases = bases[ray_ok]
        vecs = vecs[ray_ok]
        n = bases.shape[0]
        d = bases.shape[1]
        if n < 2:
            return np.full(d, fill_value=np.nan)

        vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)  # Normalize vecs

        M_sum = np.eye(vecs.shape[1]) * n - np.einsum('ki,kj->ij', vecs, vecs)  # Shape: (d, d)
        # Check rank
        if np.linalg.det(M_sum) < 1e-10:
            return np.full(d, fill_value=np.nan)

        Mbase_sum = np.sum(bases,axis=0) - np.dot(np.einsum('ij,ij->i',vecs, bases),vecs)  # Shape: (d)
        return np.linalg.solve(M_sum, Mbase_sum)
    else:
        bases = np.where(ray_ok[..., None], bases, 0)
        vecs = np.where(ray_ok[..., None], vecs, 0)
        if vecs.dtype.kind != "f":  # integer directions: the division below writes into vecs
            vecs = vecs.astype(float)
        vecs_norm = np.linalg.norm(vecs, axis=-1, keepdims=True)
        # vecs is the array made by np.where above, not the argument of the caller. Entries that are not divided
        # (invalid lines) stay as they are: 0
        vecs = np.divide(vecs, vecs_norm, where=vecs_norm > 0, out=vecs)

        valid_counts = np.count_nonzero(ray_ok, axis=-1, keepdims=True)
        identity = np.eye(vecs.shape[-1])[None, :, :]  # Shape (1, d, d)
        M_sum = valid_counts[:, None] * identity - np.einsum('mij,mik->mjk', vecs, vecs)

        non_singular_mask = ~(np.linalg.det(M_sum) < 1e-10)

        proj = np.einsum('mij,mij->mi', vecs, bases)[..., None] * vecs
        Mbase_sum = np.sum(bases - proj, axis=1)

        intersections = np.full((M_sum.shape[0], vecs.shape[-1]), np.nan)
        # One right hand side per matrix: numpy >= 2 takes a 2d second argument as a stack of matrices
        intersections[non_singular_mask] = np.linalg.solve(M_sum[non_singular_mask],
                                                           Mbase_sum[non_singular_mask][..., None])[..., 0]
        return intersections


def point_line_distance(bases, vecs, points, outer=False):
    points = np.asarray(points, dtype=np.float64)
    if bases.ndim == 1 and points.ndim > 1:
        bases = bases[np.newaxis, :]
        vecs = vecs[np.newaxis, :]
    if outer:
        bases = bases[:, np.newaxis, :]
        vecs = vecs[:, np.newaxis, :]
    d = points - bases
    proj_vecs = d - np.sum(d * vecs, axis=-1, keepdims=True) * vecs
    dists = np.linalg.norm(proj_vecs, axis=-1)
    return dists


def get_homogenuous_transformation_from_mirror(normal, translation):
    dim = len(normal)
    res = np.zeros((dim + 1, dim + 1), dtype=float)
    res[0:3, 0:3] = get_mirror_matrix(normal)
    res[:3, 3] = 2 * np.asarray(normal) * translation
    res[3, 3] = 1
    return res


def get_orthogonal(v):
    v = np.asarray(v)
    x = np.random.randn(3)  # take a random vector
    x -= x.dot(v) * v  # make it orthogonal to k
    x /= np.linalg.norm(x)  # normalize it
    y = np.cross(v, x)
    return np.vstack((v, x, y))


def get_perpendicular_rotation(source, dest, normalize=False):
    """
    Number of source and dest have to match
    Parameters
    ----------
    source
    dest
    normalize

    Returns
    -------

    """
    source = np.asarray(source)
    dest = np.asarray(dest)
    if normalize:
        source = source / np.linalg.norm(source, axis=-1, keepdims=True)
        dest = dest / np.linalg.norm(dest, axis=-1, keepdims=True)
    rotvec = np.cross(source, dest)
    norm = np.linalg.norm(rotvec, axis=-1, keepdims=True)
    dot = np.sum(source * dest, axis=-1, keepdims=True)
    rescale = np.arccos(dot)
    np.divide(rescale, norm, where=norm > 1e-10, out=rescale)
    rotvec *= rescale
    return Rotation.from_rotvec(rotvec, degrees=False)


class LinearTransformation(GeometricTransformation):
    def get_scaling(self):
        pass

    def get_unit_volume(self):
        return np.linalg.det(self.mat)

    def __init__(self, mat):
        self.mat = mat

    def inv(self):
        return LinearTransformation(np.linalg.inv(self.mat))

    def apply(self, points, only_linear=False):
        return points @ np.swapaxes(self.mat, -1, -2)

    def as_matrix(self, shape=None):
        return self.mat

    def __mul__(self, other):
        if isinstance(other, AffineTransformation):
            return AffineTransformation(self) * other
        return LinearTransformation(self.mat @ other.mat)

    def copy(self):
        return LinearTransformation(np.copy(self.mat))



class AffineTransformation(GeometricTransformation):
    def __init__(self, mat):
        if isinstance(mat, Rotation):
            self.mat:np.ndarray = np.eye(4, dtype=float)
            self.mat[0:3, 0:3] = mat.as_matrix()
        elif isinstance(mat, tuple) and len(mat) == 2:
            self.mat:np.ndarray = np.eye(4, dtype=float)
            if isinstance(mat[0], Rotation):
                self.mat[0:3, 0:3] = mat[0].as_matrix()
            elif mat[0] is not None:
                self.mat[0:3, 0:3] = mat[0]
            if mat[1] is not None:
                 self.mat[0:3, 3] = mat[1]
        elif isinstance(mat, LinearTransformation):
            self.mat:np.ndarray = np.eye(4, dtype=float)
            self.mat[0:3, 0:3] = mat.mat
        elif isinstance(mat, AffineTransformation):
            self.mat:np.ndarray = mat.mat
        elif isinstance(mat, GeometricTransformation):
            self.mat = mat.as_matrix(shape=(4, 4))
        elif isinstance(mat, np.ndarray):
            if mat.shape[-1] == mat.shape[-2]:
                self.mat: np.ndarray = np.copy(mat)
            elif mat.shape[-2] == mat.shape[-1] - 1:
                target_dim = mat.shape[-1]
                self.mat: np.ndarray = np.zeros_like(
                    mat, shape=(*mat.shape[:-2], target_dim, target_dim)
                )
                self.mat[..., :mat.shape[-2], :mat.shape[-1]] = mat
                self.mat[..., -1, -1] = 1
            else:
                raise ValueError(f"Invalid shape for affine transformation matrix: {mat.shape}")
        else:
            raise Exception(f'Wrong matrix type {type(mat)}')
        self.mat[...,-1, 0:-1] = 0
        self.mat[...,-1, -1] = 1
        self.shape = self.mat.shape[:-2]
        self.dtype = self.mat.dtype
        self.ndim = len(self.shape)

    @staticmethod
    def from_matrix(mat):
        return AffineTransformation(mat)

    def astype(self, dtype, copy=True):
        return AffineTransformation(self.mat.astype(dtype, copy=True))

    @staticmethod
    def identity(shape=None):
        result = AffineTransformation(np.eye(4, dtype=float))
        if shape is not None:
            result.mat = np.tile(result.mat, (*shape, 1, 1))
        return result

    def to_dict(self):
        return {
            "mat": self.mat,
            "type": "AffineTransformation"
        }

    @staticmethod
    def from_dict(data):
        if data["type"] != "AffineTransformation":
            raise ValueError(f"Invalid type for AffineTransformation: {data['type']}")
        return AffineTransformation(np.asarray(data["mat"]))

    def get_scaling(self, keepdims=False, rows=False):
        return np.linalg.norm(self.mat[...,0:3, 0:3], axis=-1 if rows else -2, keepdims=keepdims)

    def get_translation(self):
        return self.mat[..., 0:3, 3]

    def translate(self, translation, inplace, pre_multiply=False):
        if pre_multiply:
            return self.translate(self.apply(translation, only_linear=True), inplace=inplace)
        if inplace:
            self.mat[..., :3, 3] += translation
            return self
        else:
            new_mat = np.copy(self.mat)
            new_mat[..., :3, 3] += translation
            return AffineTransformation(new_mat)

    def scale(self, scale: Union[numbers.Number, np.ndarray, list, tuple], inplace):
        if isinstance(scale, list) or isinstance(scale, tuple):
            scale = np.asarray(scale)
        if isinstance(scale, np.ndarray) and scale.ndim == 1:
            scale = scale[:, np.newaxis]
        if inplace:
            self.mat[..., :3, :] *= scale
            return self
        else:
            new_mat = np.copy(self.mat)
            new_mat[..., :3, :] *= scale
            return AffineTransformation(new_mat)

    def inv(self):
        return AffineTransformation(np.linalg.inv(self.mat))

    def apply(self, points, only_linear=False):
        if isinstance(points, Line):
            return Line(position=self.apply(points.position), direction=self.apply(points.direction, only_linear=True))
        result = points @ np.swapaxes(self.mat[...,0:-1, 0:-1],-1,-2)
        if only_linear:
            return result
        return result + self.mat[...,0:-1, -1]

    def apply_on_vector(self, vectors):
        return self.apply(vectors, only_linear=True)

    def linear(self):
        return LinearTransformation(self.mat[0:3, 0:3])

    def as_matrix(self, shape=None):
        return self.mat if shape is None else self.mat[..., 0:shape[0], 0:shape[1]]

    def get_unit_volume(self):
        return np.linalg.det(self.mat[..., 0:3, 0:3])

    def __getitem__(self, key):
        return AffineTransformation(self.mat[key])

    def __setitem__(self, index, value):
        if isinstance(value, AffineTransformation):
            self.mat[index] = value.mat
        elif isinstance(value, np.ndarray) and value.shape == (4, 4):
            self.mat[index] = value
        else:
            raise ValueError(f"Cannot set item with type {type(value)}")

    def __len__(self):
        if self.mat.ndim < 2:
            raise Exception('Not an array')
        return len(self.mat)

    def __mul__(self, other) -> AffineTransformation:
        if not isinstance(other, AffineTransformation):
            other = AffineTransformation(other)
        return AffineTransformation(self.mat @ other.mat)

    def __rmul__(self, other):
        if not isinstance(other, AffineTransformation):
            other = AffineTransformation(other)
        return AffineTransformation(other.mat @ self.mat)

    def __repr__(self):
        return f"AffineTransformation({self.mat})"

    def __str__(self):
        return f"AffineTransformation({self.mat})"

    def copy(self):
        return AffineTransformation(np.copy(self.mat))

def _to_numpy(array):
    # Arrays of other array modules for the geometry classes, which are numpy (cupy: .get())
    if isinstance(array, np.ndarray):
        return array
    return array.get() if hasattr(array, "get") else np.asarray(array)


def align_points(a:dict|list|np.ndarray, b:dict|list|np.ndarray, weights=None, keep_scale:Union[bool, str]=True,
                 ignore_nans=False, return_rssd=True, return_class="transform", dtype=None,
                 xp=np) -> (GeometricTransformation, float):
    """
    Transformation that maps the points b onto the points a in the least squares sense, in the direction of
    scipy's Rotation.align_vectors(a, b). Point i of b belongs to point i of a.

    One set of points, or any stack of sets that are aligned in one call (no Python loop). The stack axes of a, b
    and weights are broadcast against each other: a of shape (n, d) or (1, n, d) with b of shape (m, n, d) aligns
    each of the m sets of b to the one set of a. The number of points n has to be the same.

    :param a: (n, d) target points, or (..., n, d) for a stack of point sets. Array, list, or dict; of two dicts
        the points with common keys are used.
    :param b: points to be transformed, as a
    :param weights: optional non-negative weights of the points, (n,) or (..., n) (dict: by the keys of a and b)
    :param keep_scale:
        True: rotation and translation (Kabsch algorithm), a ≈ R b + t.
        "uniform": rotation, translation and one scale factor, a ≈ s R b + t.
        False (anything else): general affine transformation by linear least squares, a ≈ M b + t.
    :param ignore_nans: points that are NaN in a or b do not count
    :param return_rssd: also return the square root of the (weighted) sum of squared distances between a and the
        transformed b, for every keep_scale. A float for one set of points, an array (...) for a stack.
    :param return_class:
        "transform": RigidTransform for keep_scale=True (3d only, stacks (m, n, 3) give length m),
            AffineTransformation otherwise. These classes hold numpy arrays.
        "tuple": (linear part (..., d, d), translation (..., d)) as arrays of xp, without creating objects:
            a ≈ b @ xp.swapaxes(linear, -1, -2) + translation[..., None, :]. The linear part is R, s R, or M.
    :param dtype: floating dtype to compute in. Default: the dtype of the points (see as_floating)
    :param xp: array module (numpy, cupy, ...)
    :return: transformation, or (transformation, rssd) with return_rssd

    Up to bbo 0.8.0, keep_scale=False mapped a onto b and returned the residuals of numpy.linalg.lstsq (per
    coordinate, squared) instead of the rssd, and the rssd of keep_scale="uniform" was that of points scaled to
    equal size before the rotation was fitted, not that of the returned transformation.

    Warns if the rotation is not uniquely defined (e.g. all points on a line), as scipy's Rotation.align_vectors.
    Point sets without any point of positive weight (no weight, or with ignore_nans no valid point) cannot be
    aligned: their transformation and rssd are NaN, and a warning is given.
    """
    if return_class not in ("transform", "tuple"):
        raise ValueError(f"Unknown return_class {return_class}")
    if isinstance(a, dict) and isinstance(b, dict):
        common_keys = list(a.keys() & b.keys())
        if isinstance(weights, dict):
            weights = [weights[k] for k in common_keys]
        a = [a[k] for k in common_keys]
        b = [b[k] for k in common_keys]
    affine = keep_scale is not True and keep_scale != "uniform"

    a, b = as_floating(a, b, dtype=dtype, xp=xp)
    dim = a.shape[-1]
    zero = xp.zeros((), dtype=a.dtype)
    w = None
    if weights is not None:
        w, = as_floating(weights, dtype=a.dtype, xp=xp)
        if bool(xp.any(w < 0)):
            raise ValueError("`weights` may not contain negative values")
    if ignore_nans:
        # Weight 0 instead of removing the points, so that sets with different invalid points stay one stack
        is_valid = ~(xp.any(xp.isnan(a), axis=-1) | xp.any(xp.isnan(b), axis=-1))
        a = xp.where(is_valid[..., None], a, zero)
        b = xp.where(is_valid[..., None], b, zero)
        w = is_valid.astype(a.dtype) if w is None else xp.where(is_valid, w, zero)

    if w is None:
        unusable = None
        def average(values): return values.mean(axis=-1)
    else:
        total = xp.sum(w, axis=-1, keepdims=True)
        unusable = total[..., 0] <= 0
        w_normalized = w / xp.where(total > 0, total, 1 + zero)
        def average(values): return xp.sum(w_normalized * values, axis=-1)
    if w is None:
        a_mean, b_mean = a.mean(axis=-2), b.mean(axis=-2)
    else:
        a_mean = xp.sum(w_normalized[..., None] * a, axis=-2)
        b_mean = xp.sum(w_normalized[..., None] * b, axis=-2)
    a0, b0 = a - a_mean[..., None, :], b - b_mean[..., None, :]
    weighted_b0 = b0 if w is None else w[..., None] * b0
    if affine:
        # Linear least squares for the linear part: a0 ≈ b0 @ linear.T. With points that do not span the space
        # (e.g. all in a plane), the pseudo inverse gives the solution of smallest norm.
        linear = (xp.swapaxes(a0, -1, -2) @ weighted_b0) @ xp.linalg.pinv(xp.swapaxes(b0, -1, -2) @ weighted_b0)
    else:
        u, s, vh = xp.linalg.svd(xp.swapaxes(weighted_b0, -1, -2) @ a0)
        v = xp.swapaxes(vh, -1, -2)
        ut = xp.swapaxes(u, -1, -2)
        # No reflections: flip the direction of the smallest singular value where the determinant is negative
        sign = 1 - 2 * (xp.linalg.det(v @ ut) < 0).astype(a.dtype)
        flip = xp.concatenate([xp.ones(sign.shape + (dim - 1,), dtype=a.dtype), sign[..., None]], axis=-1)
        linear = (v * flip[..., None, :]) @ ut

        if dim >= 3:
            # The condition of scipy's Rotation.align_vectors; for float32 at the precision of the singular values
            tolerance = 1e-16 if a.dtype == np.float64 else 8 * float(np.finfo(a.dtype).eps)
            poorly_defined = s[..., -2] + s[..., -1] < tolerance * s[..., 0]
            if unusable is not None:
                poorly_defined = poorly_defined & ~unusable
            if bool(xp.any(poorly_defined)):
                warnings.warn("Optimal rotation is not uniquely or poorly defined for the given sets of points"
                              + (f" ({int(xp.sum(poorly_defined))} of {poorly_defined.size} sets)."
                                 if poorly_defined.ndim else "."), stacklevel=2)
        if keep_scale == "uniform":
            scale = (average(xp.sum(a0 * (b0 @ xp.swapaxes(linear, -1, -2)), axis=-1))
                     / average(xp.sum(b0 * b0, axis=-1)))
            linear = scale[..., None, None] * linear
    residual = a0 - b0 @ xp.swapaxes(linear, -1, -2)
    translation = a_mean - xp.einsum('...ij,...j->...i', linear, b_mean)
    rssd = None
    if return_rssd:
        squared = xp.sum(residual * residual, axis=-1)
        rssd = xp.sqrt(xp.sum(squared if w is None else w * squared, axis=-1))

    if unusable is not None and bool(xp.any(unusable)):
        warnings.warn("align_points: " + (f"{int(xp.sum(unusable))} of {unusable.size} point sets have"
                                          if unusable.ndim else "The point set has")
                      + " no point with a weight above 0; the result is NaN.", RuntimeWarning, stacklevel=2)
        nan = xp.asarray(xp.nan, dtype=a.dtype)
        linear = xp.where(unusable[..., None, None], nan, linear)
        translation = xp.where(unusable[..., None], nan, translation)
        if return_rssd:
            rssd = xp.where(unusable, nan, rssd)

    if return_class == "transform":
        linear, translation = _to_numpy(linear), _to_numpy(translation)
        if keep_scale is True:
            if dim != 3 or linear.ndim > 3:
                raise ValueError(f"RigidTransform is for 3d points and at most one stack axis, got points of shape "
                                 f"{a.shape}. Use return_class='tuple'.")
            if np.any(np.isnan(linear)):
                transformation = RigidTransform(rotation=rot_from_nanmatrix(linear), translation=translation)
            else:
                transformation = RigidTransform(rotation=Rotation.from_matrix(linear), translation=translation)
        else:
            transformation = AffineTransformation(np.concatenate([linear, translation[..., None]], axis=-1))
        if return_rssd and rssd.ndim == 0:
            rssd = float(rssd)
    else:
        transformation = (linear, translation)
    return (transformation, rssd) if return_rssd else transformation


class Reflection(GeometricTransformation):
    def get_scaling(self):
        return 1

    def get_unit_volume(self):
        return -1

    def inv(self):
        return Reflection(np.copy(self.normal))

    def __init__(self, normal):
        normal = np.array(normal, copy=True)
        self.normal = normal / np.linalg.norm(normal, axis=0)

    def __repr__(self):
        return f"{self.normal} * x = 0"

    def __str__(self):
        return f"{self.normal} * x = 0"

    def apply(self, vec, only_linear=False):
        return vec - np.inner(self.normal, vec) * self.normal * 2

    def as_matrix(self, shape=None):
        res = np.eye(len(self.normal)) - 2 * np.outer(self.normal, self.normal)
        if shape is not None:
            tmp = np.zeros(shape=shape, dtype=float)
            tmp[0:3, 0:3] = res
            res = tmp
            rg = np.arange(3, np.maximum(3, np.min(shape)))
            res[(rg, rg)] = 1
        return res

    def __mul__(self, other):
        if isinstance(other, Reflection):
            rotvec = np.cross(other.normal, self.normal)
            norm = np.linalg.norm(rotvec)
            rotvec *= np.where(np.inner(other.normal, self.normal) > 0, 1, -1) * 2 * np.arcsin(norm) / norm
            return Rotation.from_rotvec(rotvec, degrees=False)
        raise Exception(F'Type {type(other)} not supported')



class Mirror(GeometricTransformation):
    def get_scaling(self):
        raise Exception("Not implemented")

    def get_unit_volume(self):
        return -1

    def inv(self):
        return Mirror(normal=np.copy(self.normal), tr=np.copy(self.tr))

    def __init__(self, normal, point_on_mirror=None, tr=None):
        normal = np.asarray(normal)
        normal = normal / np.linalg.norm(normal)
        self.normal = normal

        if point_on_mirror is not None:
            self.point_on_mirror:np.ndarray = point_on_mirror
            self.tr:float = np.dot(self.normal, self.point_on_mirror)

        if tr is not None:
            self.tr:float = tr
            self.point_on_mirror:np.ndarray = self.normal * self.tr

        self.M = get_mirror_matrix(self.normal)
        self.HomTr = get_homogenuous_transformation_from_mirror(self.normal, self.tr)

    def __mul__(self, other):
        """

        Parameters
        ----------
        other

        Returns
        A new mirror M'=MR^-1
        """
        if isinstance(other, Rotation):
            other = Rotation.from_rotvec(other.as_rotvec() * 0.5)
            return Mirror(normal=other.apply(self.normal), point_on_mirror=other.apply(self.point_on_mirror))
        if isinstance(other, Mirror):
            return Rotation.from_rotvec(np.cross(self.normal, other.normal))
        if isinstance(other, RigidTransform | AffineTransformation):
            return AffineTransformation(mat=self.as_matrix() @ other.as_matrix())
        raise Exception(F'Type {type(other)} not supported')

    def as_matrix(self, shape=None):
        return np.copy(self.HomTr)

    def flip(self):
        return Mirror(normal=-self.normal, tr=-self.tr)

    def project_to_plane(self, points):
        points = np.asarray(points)

        dist = points @ self.normal - self.tr

        return points - dist[..., np.newaxis] * self.normal


    def rotate(self, rot):
        """
        Parameters
        rot

        Returns
        A mirror in another coordinate system, M'=RMR^-1
        """
        return Mirror(normal=rot.apply(self.normal), point_on_mirror=rot.apply(self.point_on_mirror))

    def translate(self, tr):
        return Mirror(normal=np.copy(self.normal), point_on_mirror=self.point_on_mirror + tr)

    def transform(self, rot_traf:Rotation|GeometricTransformation, tr=None):
        assert tr is None, "Please use RigidTransformation if you need translation"
        if isinstance(rot_traf, Rotation):
            return Mirror(normal=rot_traf.apply(self.normal),
                          point_on_mirror=rot_traf.apply(self.point_on_mirror))
        return Mirror(normal=rot_traf.apply(self.normal, only_linear=True),
                      point_on_mirror=rot_traf.apply(self.point_on_mirror).reshape((3,)))

    def set_tr(self, tr):
        self.__init__(self.normal, tr=tr)

    def apply_on_point(self, points):
        res = np.dot(self.M, points.T).T + (self.normal * (self.tr * 2))[np.newaxis, :]
        return res

    def apply(self, points: np.ndarray|Line, only_linear=False) -> np.ndarray|Line:
        if isinstance(points, Line):
            return Line(direction=self.apply_on_vector(points.direction),
                        position=self.apply_on_point(points.position))
        mirrored = np.dot(self.M, points.T).T
        if only_linear:
            return mirrored
        translation = (self.normal * (self.tr * 2))
        return mirrored + translation[tuple([slice(np.newaxis)] * (mirrored.ndim - translation.ndim))]

    def apply_on_vector(self, vectors:np.ndarray) -> np.ndarray:
        return np.dot(self.M, vectors.T).T

    def __len__(self):
        if len(self.normal.shape) == 1:
            raise Exception('Not an array')
        return self.normal.shape[0]

    def apply_on_line(self, line: Line|np.ndarray):
        if isinstance(line, Line):
            return Line(direction=self.apply_on_vector(line.direction), position=self.apply_on_point(line.position))
        return self.apply_on_vector(line[0]), self.apply_on_point(line[1])

    def copy(self):
        return Mirror(normal=np.copy(self.normal), tr=np.copy(self.tr))

    def line_distance(self, line: Line):
        return (self.tr - np.dot(self.normal, line.position)) / np.dot(self.normal, line.direction.T)

    def distance_to_mirror_plane(self, vectors):
        return vectors @ self.normal - self.tr

    def find_intersection(self, directions, translation):
        directions = np.asarray(directions)
        translation = np.asarray(translation)
        ndim = max(directions.ndim, translation.ndim)
        if directions.ndim < ndim:
            directions = np.expand_dims(directions, axis=tuple(np.arange(ndim - directions.ndim)))
        elif translation.ndim < ndim:
            translation = np.expand_dims(translation, axis=tuple(np.arange(ndim - translation.ndim)))
        scalar = ((translation @ self.normal - self.tr) / (directions @ self.normal))
        return translation - directions * scalar[..., np.newaxis]

    #    def find_intersection(self, line:Line):
    #        return self.find_intersection(line.directions, line.translations)

    def get_distmat(self, lines):
        mirror_3d_vertices = self.find_intersection(lines[0], lines[1])
        return np.linalg.norm(mirror_3d_vertices[np.newaxis, :, :] - mirror_3d_vertices[:, np.newaxis, :], axis=-1)

    def optimize_from_lines(self, lines, distances:np.ndarray):
        distances = np.asarray(distances)
        from scipy.optimize import minimize

        def mirror_sqerror(translation):
            self.set_tr(translation)
            error = np.nansum(np.square(self.get_distmat(lines) - distances))
            return error

        res = minimize(mirror_sqerror, x0=self.tr)
        self.set_tr(res.x[0])

    def __repr__(self):
        return f"{self.normal} * x = {self.tr}"

    def __str__(self):
        return f"{self.normal} * x = {self.tr}"


