# bbo.geometry: changes for review (branch `geometry-extensions`)

The branch is two commits on `main` (the second one turns `keep_scale=False` around, see 2.1) and touches `bbo/geometry.py`, `bbo/test_geometry.py` and this document. It
came out of restructuring multitrackpy (LED head stage tracker), where `bbo.geometry` was checked for functions
that multitrackpy and calibcamlib had written a second time.

Rule for the branch: **a call that works on `main` returns the same thing.** The exceptions are listed in
section 3. Two of them are deliberate corrections, made on request so that every mode of `align_points` behaves
like scipy's `Rotation.align_vectors(a, b)`: the direction and second return value of `keep_scale=False`, and
the rssd of `keep_scale="uniform"`. The others are small (a dtype, a warning, one exception that became NaN).

## 1. What is in the branch

| | Function | Kind |
|---|---|---|
| 2.1 | `align_points` | extended: stacks of point sets, plain arrays as result, dtype, array module |
| | `RigidTransform.align_points` | calls `align_points`; same signature and result |
| 2.2 | `closest_points_between_line_pairs` | new: closest approach of two lines, the two-line case of `intersect` |
| 2.3 | `best_fit_line` | new: counterpart of `best_fit_plane` |
| 2.4 | `as_floating` | new helper: the dtype rule of the functions above |
| 2.5 | `intersect` | repair: stacks of line sets did not run with numpy 2 |

Section 4 lists what is asked of the maintainer, section 5 what changed since the version of the branch that was
reviewed, section 6 who uses the functions, section 7 observations on existing code that were **not** acted on.

Tests: `python -m unittest discover -s bbo -t . -p "test_geometry.py"`; the new ones are the class
`TestPointSetFunctions` (12 tests). In the environment used (Python 3.12, numpy 2.5.2, scipy 1.17.1) two existing
tests fail, on `main` as well: `test_constructor` and `test_flip_quaternions` (observations 1 and 2).

All functions were run with numpy only. cupy 14.2 is installed here, but the machine has no CUDA device. Checked
for cupy: that the functions used exist and that `cupy.result_type` promotes as described in 2.4.

## 2. The functions

### 2.1 `align_points`

```python
align_points(a, b, weights=None, keep_scale=True,
             ignore_nans=False, return_rssd=True, return_class="transform", dtype=None, xp=np)
```

The first four arguments and all defaults are those of `main`. There is one implementation of the alignment
now: one SVD over all point sets, written with `xp`. `Rotation.align_vectors` of scipy is not called in the
module any more. `RigidTransform.align_points(a, b, weights, ignore_nans)` calls this function with
`keep_scale=True`.

Every `keep_scale` maps **b onto a**, as `Rotation.align_vectors(a, b)`, and returns as second value the rssd
of the returned transformation (root of the weighted sum of squared distances between `a` and the transformed
`b`):

| `keep_scale` | transformation | on `main` |
|---|---|---|
| `True` | `a ≈ R b + t` | the same |
| `"uniform"` | `a ≈ s R b + t` | same transformation; rssd of `b` scaled to the size of `a` before the rotation fit, not by `s` |
| `False` | `a ≈ M b + t` | `b ≈ M a + t`, with the residuals of `numpy.linalg.lstsq` instead of the rssd |

New:

 * **Stacks.** `a` and `b` are `(..., n, d)`; all point sets are aligned in one call. The stack axes of `a`,
   `b` and `weights` are broadcast against each other: `a` of shape `(n, d)` or `(1, n, d)` with `b` of shape
   `(m, n, d)` aligns each set of `b` to the one set of `a`.
 * **`return_class="tuple"`** returns `(linear part (..., d, d), translation (..., d))` as arrays of `xp`, for
   callers that go on with matrix products. The default `"transform"` returns the geometry classes:
   `RigidTransform` for `keep_scale=True`, `AffineTransformation` otherwise.
 * **`return_rssd=False`** returns the transformation alone.
 * **`keep_scale="uniform"` and `False`** also for stacks, with weights, in any dimension, with `dtype` and
   `xp`. `False` is computed from the same centred points as the others (linear part
   `(a0ᵀ W b0) pinv(b0ᵀ W b0)`) instead of `numpy.linalg.lstsq`.
 * **`ignore_nans`** for every `keep_scale` (was only in `RigidTransform.align_points`). Invalid points get the
   weight 0 instead of being removed, so that every set of a stack may have other invalid points.
 * **Input:** lists, and `weights` as a dictionary with the keys of the points (the type hint had it).
 * **`dtype`, `xp`** as in 2.4.

Limits:

 * `RigidTransform` as result needs 3d points and at most one stack axis, which is what the class can hold.
   Other input raises `ValueError` and names `return_class="tuple"`.
 * The geometry classes hold numpy arrays. Results of another array module are converted for them (`.get()` of
   cupy; not run).

Run time (numpy 2.5, scipy 1.17):

| | this branch | `main` |
|---|---|---|
| 3000 sets of 3 points, arrays | 5.3 ms | 125 ms (one call per set) |
| 3000 sets of 3 points, `RigidTransform` | 6.5 ms | |
| one set of 3 points | 66 us | 51 us |

### 2.2 `closest_points_between_line_pairs`

```python
closest_points_between_line_pairs(position_a, direction_a, position_b, direction_b,
                                  normalized=False, dtype=None, xp=np)
```

Closest approach of two lines in closed form. All arguments are `(..., d)` and broadcast, so any number of
pairs is computed in one call; for every line of one set against every line of another, the caller adds axes
(`direction_a[:, None]`, `direction_b[None]`). Returns the closest point on each line and the position along
each line. Parallel lines give NaN. `normalized=True` states that the directions are unit vectors (not
checked), so their lengths are not computed.

It is the **two-line case of `intersect`**, and the docstring says so: the point that `intersect` returns for
two lines is the middle of the two points returned here (a test checks this; measured within 3e-11 for
12 x 12 pairs). Reasons for a function of its own:

 * It returns the points on the lines and the positions along them. Callers use the distance of the two points
   as the distance of the lines, and the positions to reject what is behind a camera.
 * No linear system is solved, and the pairs do not have to be written out as an array `(pairs, 2, d)`:

   | | this function | through `intersect` |
   |---|---|---|
   | 12 x 12 pairs | 25 us | 112 us |
   | 100 x 100 pairs | 0.37 ms | 6.3 ms |

 * dtype and array module.

One difference to `intersect` remains, in what counts as parallel: here lines closer than about 1e-6 rad
(relative to the lengths of the directions), in `intersect` closer than about 7e-6 rad (observation 11).
Between these, only this function returns a point, and for nearly parallel lines the results differ (up to
1e-6 in the 100 x 100 comparison). In float32 the limit is 16 machine precisions of the squared sine (an angle
of 1.4 mrad), because the determinant is not more accurate than that.

### 2.3 `best_fit_line`

```python
best_fit_line(points, axis=-1, return_class="tuple", dtype=None, xp=np)
```

Counterpart of `best_fit_plane`, with its arguments: `(centroid, unit direction, rms distance of the points)`,
or a `Line` with `return_class="line"`.

### 2.4 `as_floating` and the dtype rule

`as_floating(*arrays, dtype=None, xp=np)` holds the rule of 2.1 to 2.3 in one place:

 * The computation runs in the dtype the input has. float32 stays float32, with no float64 in between; arrays
   that already have the dtype are passed through without a copy.
 * Inputs of different dtypes: the usual promotion of the array module (float32 with float64 gives float64).
   This is the only case in which something is converted. Weights never widen the points: they are converted
   to the dtype of the points.
 * Integer or boolean input becomes the float that promotion with float32 gives: float32 for bool and up to
   16 bit integers, float64 for int64, in numpy and cupy alike.
 * Python floats and lists of them become float64 in `xp.asarray`, as everywhere in numpy and cupy. Every
   function therefore has `dtype=None`; `dtype=xp.float32` forces the dtype for such input.
 * No Python float enters an array expression as an array (no `xp.where(..., -1.0, 1.0)`; NaN is created in the
   dtype of the computation), so the result does not depend on how the array module treats scalars.

The functions use only functions of the array module, no in-place assignment and no assignment through boolean
masks. Test `test_dtype_is_kept` checks float32 and float64 for all outputs.

Existing functions were not changed in this respect, since their output dtype would change: `best_fit_plane`
(`dtype=float`), `point_line_distance` (`np.float64`), `Line` (default `dtype=np.float64`),
`RigidTransform.as_matrix`, `Reflection.as_matrix` (`dtype=float`),
`get_homogenuous_transformation_from_mirror`. The same helper would fit there.

### 2.5 `intersect`: stacks of line sets

`intersect(bases, vecs)` with 3d input (`(m, n, d)`, many sets of lines) raises `ValueError` on `main` with
numpy 2 (in all cases tried: 3 to 1000 sets, float32, float64, integers):

 * `np.linalg.solve(M, b)` with `b` of shape `(m, d)`: since numpy 2.0 a second argument with more than one
   dimension is a stack of matrices. Now `solve(M, b[..., None])[..., 0]`, which is what numpy 1 did.
 * `np.divide(vecs, norm, where=norm > 0)` without `out` leaves the entries of invalid lines uninitialised
   (numpy warns about it); these entries then entered the sums. Now `out=vecs`. `vecs` is at that point the new
   array from `np.where(ray_ok[..., None], vecs, 0)` two lines above, not the argument of the caller, and the
   entries that are not divided are 0 in it already.
 * With integer directions numpy cannot write the quotient into `vecs`. The line before therefore converts
   `vecs` that are not floating point.

The path for one set of lines `(n, d)` is untouched. The result of the stacked path is still created with
`np.full(..., np.nan)`, i.e. float64 also for float32 input, as the 2d path returns the dtype of
`np.linalg.solve`. Tests: the stacked call equals the single calls, with an invalid line in one set and a set of
parallel lines; integer, float32 and float64 input, with the arrays of the caller unchanged.

## 3. What a caller of existing functions can notice

Only `align_points` and `RigidTransform.align_points` are concerned.

 * **`keep_scale=False` is turned around** (correction, see 2.1). It returns the transformation from b to a
   where `main` returned the one from a to b, and one number, the rssd, where `main` returned the array of
   squared residuals per coordinate of `numpy.linalg.lstsq` (empty for 4 or fewer points). A caller that relied
   on the old direction has to exchange `a` and `b`: the result then agrees with `main` within 1e-10, and the
   rssd is the root of the sum of the old residuals (test `test_align_points_affine`). Callers of
   `keep_scale=False` outside calibcamlib and multitrackpy were not searched for; these two pass their tests.
 * **The rssd of `keep_scale="uniform"`** is that of the returned transformation (correction, see 2.1). The
   transformation itself is unchanged. The number differs little where the fit is good: 0.190082 instead of
   0.190086 for 9 points with 2 % noise, 2.0997 instead of 2.1054 with 20 % noise.
 * **Results** agree with `main` within 1e-12 for `keep_scale=True` and for the transformation of
   `"uniform"`: with and without weights, dictionaries, `ignore_nans`. The tests compare with copies of the
   code of `main`.
 * **Rotation not uniquely defined** (e.g. all points on a line): a warning as from `Rotation.align_vectors`,
   with its condition (`s[1] + s[2] < 1e-16 * s[0]` for the singular values) and its text; for a stack with the
   number of sets concerned. For float32 the limit is 8 machine precisions.
 * **No point with a weight** (weights sum to 0; with `ignore_nans`: no valid point). `main` raised
   `ZeroDivisionError` from `np.average`. Now the transformation and rssd of such a set are NaN, with a
   `RuntimeWarning`. See decision 1.
 * **Negative weights** raise `ValueError`, as scipy did.
 * **dtype:** float32 points give a float32 translation or matrix (float64 on `main`). The rotation of a
   `RigidTransform` is a scipy `Rotation` and as such always float64.
 * **NaN points without `ignore_nans`** raise `LinAlgError` from the SVD, as on `main`.

## 4. Decisions for the maintainer

1. **Point sets without a weighted point: NaN and a warning, or an exception?** NaN was chosen so that one empty
   set of a stack (a frame without valid points) does not stop the others. For a single set this replaces an
   exception of `main` by a warning. Changing it to an exception is a few lines.
2. **`keep_scale=False` and the rssd of `"uniform"` were changed** to match `Rotation.align_vectors`, as
   decided after the first version of this document (sections 2.1 and 3). To confirm: that existing callers of
   `keep_scale=False` may break is accepted, and whether the change needs more than the note in the docstring
   (a new major or minor version, an entry in a changelog).
3. **A single point, or points that are all equal,** have no defined rotation, but give no warning: the
   condition of scipy is a strict `<`, and it was kept as it is.
4. **The name `closest_points_between_line_pairs`** and its relation to `intersect`. `intersect` could call it
   for sets of two lines, which would make it faster there but change its limit for parallel lines; not done.
5. **The version number** is not raised by the branch. calibcamlib (branch `triangulate-unsorted`) and
   multitrackpy (branch `led-tracker-v2`) need the functions of this branch and have to require the release
   that contains them (see 6).

## 5. Since the version that was reviewed

The branch as it was pushed for the first review ended with "align_points with keep_scale='uniform' uses
align_points_stack". Answers to that review, and what came after:

 * **No forced float64.** See 2.4.
 * **One alignment.** `align_points_stack` does not exist any more. It is merged into `align_points` (2.1),
   which now has the stacks, the plain arrays as an option, and the warning of scipy that the stacked version
   had dropped.
 * **`out=np.zeros_like(vecs, dtype=float)` or `out=vecs` in `intersect`:** `out=vecs`, for the reasons in 2.5.
   It allocates nothing and keeps the dtype.
 * `closest_points_between_lines` was renamed to `closest_points_between_line_pairs`, got `normalized`, and is
   documented as the two-line case of `intersect`.
 * `keep_scale=False` maps b onto a and returns an rssd, and the rssd of `keep_scale="uniform"` is that of the
   returned transformation (second commit of the branch; sections 2.1 and 3).
 * An earlier version of this document said that one alignment call per point set is "about 1000 times" slower
   than the stacked one. Measured with scipy 1.17 it is 25 times (2.1).

## 6. Who uses what

multitrackpy uses from `main`: `rot_from_nanmatrix`, `from_rotvec_rot` (rotation matrices and rotation vectors
of pose tables, NaN for frames without pose), `intersect`, `point_line_distance` (point where rays of several
cameras meet, and the residual of each ray), and `RigidTransform` (`TrackingResult.transforms()` returns the
poses in this class).

From this branch:

| Function of this branch | Used by | Compared with the code it replaced |
|---|---|---|
| `align_points(B, A, return_rssd=False, return_class="tuple")` | `multitrackpy.geometry.kabsch(A, B)` | identical arrays; 5.4 ms instead of 5.1 ms for 3000 sets of 3 points |
| `closest_points_between_line_pairs(..., normalized=True)` | `multitrackpy.geometry`, `calibcamlib.helper.triangulate_bundles` | equal within 1e-11 relative, same NaN for parallel rays; 21 us instead of 13 us for 12 x 12 rays, 660 us instead of 474 us for 100 x 100 (the replaced code used matrix products, which only works for all pairs of two bundles) |
| `best_fit_line` | `multitrackpy.geometry.line_fit` | identical results |
| `intersect` (stacks) | `calibcamlib.helper.intersect` is this function now | the copy in calibcamlib gave identical results at the same speed; it raised for integer directions in stacks |

Not used by multitrackpy, and why: inside its pose search, poses stay `(R, t)` arrays, because thousands per
frame are multiplied and compared in stacked form, and `Rotation` / `RigidTransform` objects cost about 10 us
each to create. The Euler angles of its MATLAB compatible method follow the MATLAB convention
(`R = Rz(-yaw) Ry(-pitch) Rx(-roll)`, both solutions needed) and are kept as explicit matrices.

## 7. Observations on existing code (nothing changed)

Found while reading and by small experiments. Each is a candidate for a fix, but would change what a call
returns, so they are only listed. "Raises" and "returns" were verified in the environment above.

| # | Where | What happens | Suggested fix |
|---|---|---|---|
| 1 | `AffineTransformation(3x3 array)` | Taken as a homogeneous 2d transform (last row overwritten by 0, 0, 1). `test_constructor` expects a 3d rotation and fails. | Decide: treat `(3, 3)` as linear part, or fix the test |
| 2 | `test_flip_quaternions` | `Rotation.from_euler("x", array of 100 angles)` raises with scipy 1.17 (angles need a last axis of length 1) | `angles[:, None]` in the test |
| 3 | `RigidTransform.identity()` and `identity_like(number)` | Raise `TypeError` (`*shape` with `shape=None`) | `translation=np.zeros(3)` for `shape is None` |
| 4 | `RigidTransform.identity((2, 3))` | Raises: rotation gets length 6, translation shape `(2, 3, 3)` | Same root as the TODO on rotation shapes |
| 5 | `RigidTransform(rotation=<ndarray>)` without translation | Raises `AttributeError` (`rotation.single` is read before the array is converted) | Convert first |
| 6 | `RigidTransform.as_matrix()` for a stack | Last row is all zeros for fewer than 4 transforms: `rg` is computed from `min(shape)` including the stack axis, and `res[(rg, rg)]` indexes the first two axes. For 4 or more transforms, `res[3, 3]` (a row of the 4th matrix) is set to 1 instead | `res[..., 3, 3] = 1` |
| 7 | `RigidTransform.__eq__` | `False` for two equal transforms (`np.array_equal` on `Rotation` objects) | Compare `as_quat()` (up to sign) |
| 8 | `spherical2cart(degrees=True)` | `azimuth = np.deg2rad(inclination)`: the azimuth is replaced by the inclination. Round trip of (1, 2, 3) gives (2.236, 0.025, 3) | `np.deg2rad(azimuth)` |
| 9 | `spherical2cart(center_inclination=True)` | `inclination += pi / 2` modifies the caller's array (a view of the input) | `inclination = inclination + ...` |
| 10 | `rot_from_nanmatrix` | Returns `None` for input with more than 3 dimensions | Raise, or reshape |
| 11 | `intersect` | "No unique intersection" is `det(M) < 1e-10`, an absolute number: for 2 lines `det = 2 sin^2(angle)`, so lines closer than 7e-6 rad count as parallel, independent of scale. Fine for camera rays; noted because the docstring promises NaN only for non-unique cases | Document the threshold or make it a parameter |
| 12 | `Reflection(normal)` with a stack of normals | Normalises along axis 0 (NaN for some inputs) | `axis=-1, keepdims=True` |
| 13 | `LinearTransformation.get_scaling()` | Returns `None` (`pass`); `Mirror.get_scaling()` raises "Not implemented" | Column norms, as `AffineTransformation.get_scaling` |
| 14 | `slerp` | Decorated with `@staticmethod` at module level; works (Python >= 3.10), probably a leftover from a class | Remove the decorator |
| 15 | `get_nan_rot` | `... if size is None else ...` with two identical branches after `size is None` was already returned | Simplify |
| 16 | `cart2equidist`, `cart2spherical` with `invertaxis` | `vec[idx] = -vec[idx]` writes into an array made by fancy indexing, so the input is not modified - but only because of that indexing; fragile | Negate out of place |
| 17 | array modules | Only `angle_between` and `cart2spherical` take `xp`. `intersect`, `point_line_distance`, `best_fit_plane`, `divlim` would be straightforward to extend the same way | - |

The tests of the new functions work around observation 6 (they compare the first three rows of
`RigidTransform.as_matrix()`).

## 8. Not part of this branch

`calibcamlib.Camerasystem.triangulate_nopointcorr` (triangulation without known correspondence) was joined with
the approach of multitrackpy into `Camerasystem.triangulate_unsorted`; see `docs/triangulate_unsorted.md` on the
branch `triangulate-unsorted` of calibcamlib.
