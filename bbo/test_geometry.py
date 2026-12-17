import unittest

import numpy as np
import numpy.testing as testing
from scipy.spatial.transform import Rotation as R
import logging

import bbo.geometry as geometry

logger = logging.getLogger(__name__)

class TestRotations(unittest.TestCase):
    def test_rotation_insert(self):
        data = np.arange(4)
        insertion_indices = np.arange(5)
        insertion_data = -np.arange(5)
        np.testing.assert_equal(np.insert(data, insertion_indices, insertion_data),
                                geometry.rot_insert(data, insertion_indices, insertion_data))


    def test_broadcasting(self):
        v = np.zeros(shape=(7, 1, 3))
        r = R.from_euler('xyz', np.zeros(shape=(5, 3)))
        result = geometry.apply_rot(r, v)
        assert result.shape == (7, 5, 3)


class TestSimpleFunctions(unittest.TestCase):
    @staticmethod
    def run_on_vectors(v0, v1):
        v0, v1 = np.asarray(v0), np.asarray(v1)
        v0, v1 = v0 / np.linalg.norm(v0, axis=v0.ndim - 1, keepdims=True), \
                 v1 / np.linalg.norm(v1, axis=v1.ndim - 1, keepdims=True)
        rot = geometry.get_perpendicular_rotation(v0, v1)
        testing.assert_allclose(rot.apply(v0), v1, atol=1e-7)

    def test_get_perpendicular_rotation(self):
        gen = np.random.default_rng(1)

        TestSimpleFunctions.run_on_vectors((1, 0, 0), (1, 0, 0))
        TestSimpleFunctions.run_on_vectors((1, 0, 0), (0, 1, 0))
        TestSimpleFunctions.run_on_vectors((1, 0, 0), (-1, 1e-3, 0))

        for i in range(10):
            v0 = gen.normal(loc=0.0, scale=3.0, size=3)
            v1 = gen.normal(loc=0.0, scale=3.0, size=3)
            TestSimpleFunctions.run_on_vectors(v0, v1)

        TestSimpleFunctions.run_on_vectors(gen.normal(loc=0.0, scale=3.0, size=(2, 3)), gen.normal(loc=0.0, scale=3.0, size=(2, 3)))
        TestSimpleFunctions.run_on_vectors(gen.normal(loc=0.0, scale=3.0, size=(1, 3)), gen.normal(loc=0.0, scale=3.0, size=(2, 3)))


class TestCoordinateTransformations(unittest.TestCase):
    def test_coordinate_inverse(self):
        rng = np.random.default_rng(1)
        for i in range(10):
            cart = [rng.normal(loc=0, size=3)]
            sph = geometry.cart2spherical(cart)
            np.testing.assert_allclose(geometry.spherical2cart(sph), cart)

    def test_chain(self):
        rng = np.random.default_rng(1)
        mirror0 = geometry.AffineTransformation(geometry.Mirror(normal=rng.normal(size=3), tr=rng.normal()))
        rigid0 = geometry.RigidTransform(rotation=R.from_rotvec(rng.normal(size=3)), translation=rng.normal(size=3))
        mirror1 = geometry.AffineTransformation(geometry.Reflection(normal=np.array([1, 0, 0])))
        point = np.array([1, 2, 3])
        ppoint = np.asarray([1, 2, 3, 1])
        np.testing.assert_allclose(mirror0.apply(point), (mirror0.as_matrix(shape=(3, 4)) @ ppoint))
        np.testing.assert_allclose(rigid0.apply(point), (rigid0.as_matrix(shape=(3, 4)) @ ppoint))
        np.testing.assert_allclose(mirror1.apply(point), (mirror1.as_matrix(shape=(3, 4)) @ ppoint))
        combined = geometry.RigidTransform.from_matrix((mirror0 * rigid0 * mirror1).as_matrix())

        np.testing.assert_allclose(combined.apply(point), mirror0.apply(rigid0.apply(mirror1.apply(point))))

    def test_chain2(self):
        def run_on_data(c2t, pom, normal, p):
            m = geometry.Mirror(point_on_mirror=pom, normal=normal)
            np.testing.assert_allclose((c2t * m).apply(p), c2t.apply(m.apply(p)))

        #Rigid Transformation
        c2mat = np.array([[0, 1, 0, 2],
                          [-1, 0, 0, 3],
                          [0, 0, 1, 4],
                          [0, 0, 0, 1]])
        run_on_data(
            c2t=geometry.RigidTransform.from_matrix(c2mat),
            pom=np.array([1, 2, 3]),
            normal=np.array([0, 1, 0]),
            p=np.array([1, 5, 8]))

        rng = np.random.default_rng(1)
        run_on_data(
            c2t=geometry.RigidTransform(rotation=R.random(random_state=rng),translation=rng.normal(size=3)),
            pom=rng.normal(size=3),
            normal=rng.normal(size=3),
            p=rng.normal(size=3))


class TestRigidTransformation(unittest.TestCase):
    def test_linetransformation(self):
        rng = np.random.default_rng(1)

        trafo = geometry.RigidTransform(
            translation=rng.normal(size=(5,3)),
            rotation=R.from_rotvec(rng.normal(size=(5,3)))
        )

        pos = rng.normal(size=(7,3))
        dir = rng.normal(size=(7,3))
        dir /= np.linalg.norm(dir, axis=1, keepdims=True)
        line = geometry.Line(direction=dir[:,np.newaxis],
                             position=pos[:,np.newaxis])

        tline = trafo.apply(line)
        print(tline.position.shape)
        for i, (p, d) in enumerate(zip(pos, dir)):
            np.testing.assert_allclose(
                tline.direction[i],
                trafo.rotation.apply(d)
            )
            np.testing.assert_allclose(
                tline.position[i],
                trafo.rotation.apply(p) + trafo.translation
            )


class TestSmoothGaussian(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.times = np.cumsum(rng.uniform(0.005, 0.015, size=300))  # not equidistant
        self.positions = np.cumsum(rng.normal(size=(300, 3)), axis=0)
        self.rotations = R.from_rotvec(np.cumsum(rng.normal(scale=0.1, size=(300, 3)), axis=0))

    def test_same_as_smooth(self):
        """With a window that is large enough, where smooth() has no missing samples"""
        new = geometry.smooth_gaussian(self.positions, self.times, 0.02, truncate=10)
        np.testing.assert_allclose(new, geometry.smooth(self.positions, self.times, 0.02, 600), atol=1e-9)
        new = geometry.smooth_gaussian(self.rotations, self.times, 0.02, truncate=10)
        old = geometry.smooth(self.rotations, self.times, 0.02, 600)
        np.testing.assert_allclose((new * old.inv()).magnitude(), 0, atol=1e-6)

    def test_constant_turn(self):
        times = np.arange(200) * 10000  # us, as integers
        angles = 1e-5 * times
        rot = geometry.smooth_gaussian(R.from_rotvec(angles[:, np.newaxis] * (0, 0, 1)), times, 20000)
        expected = R.from_rotvec(angles[:, np.newaxis] * (0, 0, 1))
        np.testing.assert_allclose((rot * expected.inv()).magnitude()[10:-10], 0, atol=1e-6)
        assert (rot * expected.inv()).magnitude()[0] > 1e-3  # one-sided at the ends

    def test_missing(self):
        missing = np.zeros(300, dtype=bool)
        missing[[0, 100, 101, 102, 200]] = True
        positions = np.where(missing[:, np.newaxis], np.nan, self.positions)
        quats = np.where(missing[:, np.newaxis], np.nan, self.rotations.as_quat())
        trafo = geometry.smooth_gaussian(
            geometry.RigidTransform(rotation=geometry.from_quat_rot(quats), translation=positions), self.times, 0.02)
        np.testing.assert_array_equal(np.isnan(trafo.translation).any(axis=1), missing)
        np.testing.assert_array_equal(geometry.isnan_rot(trafo.rotation), missing)
        # The same as if they had never been there
        there = geometry.smooth_gaussian(self.positions[~missing], self.times[~missing], 0.02)
        np.testing.assert_allclose(trafo.translation[~missing], there)
        there = geometry.smooth_gaussian(self.rotations[~missing], self.times[~missing], 0.02)
        np.testing.assert_allclose((trafo.rotation[~missing] * there.inv()).magnitude(), 0, atol=1e-6)
        # Elements are missing on their own
        positions = self.positions.copy()
        positions[50, 1] = np.nan
        np.testing.assert_array_equal(np.isnan(geometry.smooth_gaussian(positions, self.times, 0.02)),
                                      np.isnan(positions))

    def test_input(self):
        assert geometry.smooth_gaussian(self.positions, self.times, 0) is self.positions
        kept = self.positions.copy()
        geometry.smooth_gaussian(self.positions, self.times, 0.02)
        np.testing.assert_array_equal(self.positions, kept)
        for times, sigma in ((self.times[::-1], 0.02), (self.times[:-1], 0.02), (self.times, -1)):
            with self.assertRaises(ValueError):
                geometry.smooth_gaussian(self.positions, times, sigma)


class TestAffineTransformation(unittest.TestCase):
    def test_concatenation(self):
        rng = np.random.default_rng(1)
        af = [geometry.AffineTransformation(rng.normal(size=(4,4))) for _ in range(2)]
        randvec = rng.normal(size=3)
        np.testing.assert_allclose((af[1] * af[0]).apply(randvec), af[1].apply(af[0].apply(randvec)))


    def test_apply(self):
        rng = np.random.default_rng(1)
        af = geometry.AffineTransformation(rng.normal(size=(4, 4)))
        randvec = rng.normal(size=3)
        np.testing.assert_allclose(af.apply(randvec), af.as_matrix(shape=(3, 4)) @ np.append(randvec, 1))


    def test_scaling(self):
        rng = np.random.default_rng(1)
        af = geometry.AffineTransformation(rng.normal(size=(4, 4)))
        vi = np.eye(3)
        v0 = af.apply(np.zeros(3))
        matscaling = af.get_scaling()
        vecscaling = [np.linalg.norm(af.apply(vi[i]) - v0) for i in range(3)]
        np.testing.assert_allclose(matscaling, vecscaling)

    def test_constructor(self):
        rng = np.random.default_rng(1)
        r = R.random()
        randvec = rng.normal(size=3)
        np.testing.assert_allclose(geometry.AffineTransformation(r).apply(randvec), r.apply(randvec))
        np.testing.assert_allclose(geometry.AffineTransformation(r.as_matrix()).apply(randvec), r.apply(randvec))


class TestGeometryObjects(unittest.TestCase):
    def test_reflection(self):
        gen = np.random.default_rng(1)
        for i in range(10):
            reflection = [geometry.Reflection(normal=gen.normal(loc=0.0, scale=3.0, size=3)) for _ in range(2)]
            testvec = gen.normal(loc=0.0, scale=3.0, size=3)
            result = reflection[0].apply(reflection[1].apply(testvec))
            chained = reflection[0] * reflection[1]
            testing.assert_allclose(reflection[0].as_matrix() @ testvec, reflection[0].apply(testvec), atol=0.00001)
            testing.assert_allclose(chained.apply(testvec), result, atol=0.00001)
            testing.assert_allclose(reflection[0].as_matrix() @ reflection[1].as_matrix(), chained.as_matrix(),
                                    atol=0.00001)
        reflection_0 = geometry.Reflection(normal=(1, 0, 0))
        reflection_1 = geometry.Reflection(normal=(0, 1, 0))
        testvec = gen.normal(loc=0.0, scale=3.0, size=3)
        testing.assert_allclose((reflection_0 * reflection_1).apply(testvec),
                                reflection_0.apply(reflection_1.apply(testvec)), atol=0.00001)

    def test_mirror_rotation(self):
        m_orig = geometry.Mirror(normal=(1, 1, 1), point_on_mirror=(3, 4, 5))
        point = np.asarray((5, 3, 2))
        rotation = R.from_euler('xyz', (3, 132, 5))
        m_rotated = m_orig.rotate(rotation)
        testing.assert_allclose(m_orig.apply_on_point(point),
                                rotation.inv().apply(m_rotated.apply_on_point(rotation.apply(point))))

    def test_mirror_translation(self):
        m_orig = geometry.Mirror(normal=(1, 1, 1), point_on_mirror=(3, 4, 5))
        point = np.asarray((5, 3, 2))
        translation = np.asarray((3, 132, 5))
        m_translated = m_orig.translate(translation)
        testing.assert_allclose(m_orig.apply_on_point(point),
                                m_translated.apply_on_point(point + translation) - translation)

    def test_create_line(self):
        l0 = geometry.Line((0, 0, 0), (0, 0, 1))
        raveled = l0.ravel()
        raveled[1] = 5
        self.assertEqual(l0, geometry.Line((0, 5, 0), (0, 0, 1)))

    def test_line_mindist(self):
        # 2D
        line = geometry.Line((0, 1), (2, 1))
        self.assertEqual(line.calc_min_point_dist((2, 2)), 0)
        line = geometry.Line((0, 0), (1, 1))
        self.assertEqual(line.calc_min_point_dist((-1, 1)), np.sqrt(2))
        # 3D a line and a point
        line = geometry.Line((0, 0, 0), (1, 1, 1))
        self.assertAlmostEqual(line.calc_min_point_dist((0, 1, 1)), np.sqrt(2)/np.sqrt(3))
        # 3D a line and 2 points
        np.testing.assert_allclose(line.calc_min_point_dist([(0, 1, 1), (1, 1, -2)]),
                                   [np.sqrt(2/3), np.sqrt(6)])
        # 3D 2 lines and a point
        line = geometry.Line(np.zeros((2, 3)), np.arange(6).reshape((2, 3)))
        np.testing.assert_allclose(line.calc_min_point_dist((0, 1, 1)), [1/np.sqrt(5), np.sqrt(19/50)])
        # 3D 2 lines and 2 points
        np.testing.assert_allclose(line.calc_min_point_dist([(0, 1, 1), (1, 1, -2)]), [1/np.sqrt(5), np.sqrt(291/50)])
        # 3D 2 lines and 3 points
        line = geometry.Line([np.ones(3), np.zeros(3)], np.arange(6).reshape((2, 3)))
        np.testing.assert_allclose(line.calc_min_point_dist([(0, 1, 1), (1, 1, -2), (0, 1, 2)], outer=True),
                                   [[1, np.sqrt(9/5), np.sqrt(6/5)],
                                    [np.sqrt(19/50), np.sqrt(291/50), np.sqrt(54/50)]],
                                   atol=1e-5)

    def test_rigid_transform_concatenation(self):
        gen = np.random.default_rng(1)
        for i in range(10):
            tr = [geometry.RigidTransform(rotation=R.from_rotvec(gen.normal(loc=0.0, scale=3.0, size=3)),
                                          translation=gen.normal(loc=0.0, scale=3.0, size=3)) for _ in range(2)]
            test_vector = gen.normal(loc=0.0, scale=3.0, size=3)
            testing.assert_allclose((tr[0] * tr[1]).apply(test_vector), tr[0].apply(tr[1].apply(test_vector)))

    def test_rigid_transform_inverse(self):
        gen = np.random.default_rng(1)
        for i in range(10):
            tr0 = geometry.RigidTransform(rotation=R.from_rotvec(gen.normal(loc=0.0, scale=3.0, size=3)),
                                          translation=gen.normal(loc=0.0, scale=3.0, size=3))
            testvec = gen.normal(loc=0.0, scale=3.0, size=3)
            testing.assert_allclose(tr0.apply(tr0.inv().apply(testvec)), testvec)


class TestAngleBetween(unittest.TestCase):
    @staticmethod
    def angle_between_arccos(u, v, axis=-1):
        """Naive arccos-based angle function (less stable)."""
        u = np.asarray(u)
        v = np.asarray(v)
        dot = np.sum(u * v, axis=axis)
        uu = np.linalg.norm(u, axis=axis)
        vv = np.linalg.norm(v, axis=axis)
        cos_theta = dot / (uu * vv)
        cos_theta = np.clip(cos_theta, -1.0, 1.0)
        return np.arccos(cos_theta)

    def test_simple_vectors(self):
        """Stable and arccos versions should agree on well-conditioned vectors."""
        rnd = np.random.default_rng(1)
        for i in range(10):
            u = np.array(rnd.normal(size=3), dtype=np.float32)
            v = np.array(rnd.normal(size=3), dtype=np.float32)
            theta_stable = geometry.angle_between(u, v)
            theta_arccos = self.angle_between_arccos(u, v)
            self.assertTrue(
                np.allclose(theta_stable, theta_arccos, atol=1e-7),
                "Stable and arccos version differ too much on simple case",
            )

    def test_nearly_parallel_vectors(self):
        """Stable version should be closer to arctan2 than arccos for near-parallel vectors."""
        u = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        v = np.array([1.0, 1e-4, 0.0], dtype=np.float32)

        # stable computation
        theta_stable = geometry.angle_between(u, v)
        # naive arccos
        theta_arccos = self.angle_between_arccos(u, v)
        # direct arctan2 reference from entries
        num = np.linalg.norm(u - v) * np.linalg.norm(u + v)
        den = 2 * np.dot(u, v)
        theta_ref = np.arctan2(num, den)
        logger.log(logging.DEBUG, f"u: {u}, v: {v}, theta_stable: {theta_stable}, "
                   f"theta_arccos: {theta_arccos}, theta_ref: {theta_ref}")
        err_stable = abs(theta_stable - theta_ref)
        err_arccos = abs(theta_arccos - theta_ref)

        self.assertLess(
            err_stable, err_arccos,
            "Stable version should be closer to arctan2 reference than arccos"
        )


class TestSimpleFunctions(unittest.TestCase):
    def test_flip_quaternions(self):
        num_elements = 100
        atol = 10/num_elements
        r = R.from_euler("x", np.linspace(np.pi, 4 * np.pi, num_elements))
        q = r.as_quat(canonical=True)
        assert np.max(np.linalg.norm(np.diff(q, axis=0), axis=1))> atol
        q_flipped = geometry.flip_quaternions(q)
        np.set_printoptions(precision=2, suppress=True)
        np.testing.assert_allclose(np.diff(q_flipped, axis=0), 0, atol=atol)
        np.testing.assert_allclose((r * R.from_quat(q_flipped).inv()).as_quat(canonical=True),
                                          np.repeat(np.asarray([[0, 0, 0, 1]], dtype=float), num_elements, axis=0), atol=1e-6)


class TestPointSetFunctions(unittest.TestCase):
    def test_best_fit_line(self):
        rng = np.random.default_rng(1)
        position, direction = rng.normal(size=3), np.array([1.0, 2.0, -2.0]) / 3
        points = position + rng.normal(size=(20, 1)) * direction
        centroid, fit_direction, rms = geometry.best_fit_line(points)
        np.testing.assert_allclose(np.abs(fit_direction @ direction), 1)
        np.testing.assert_allclose(centroid, points.mean(axis=0))
        np.testing.assert_allclose(rms, 0, atol=1e-12)
        line = geometry.best_fit_line(points, return_class="line")
        np.testing.assert_allclose(line.calc_min_point_dist(points), 0, atol=1e-12)
        # rms distance of points that are not on a line
        square = np.array([[0, 1, 0], [0, -1, 0], [10, 1, 0], [10, -1, 0]], dtype=float)
        np.testing.assert_allclose(geometry.best_fit_line(square)[2], 1)
        # other axis
        np.testing.assert_allclose(geometry.best_fit_line(points.T, axis=0)[0], centroid)

    @staticmethod
    def align_arrays(a, b, weights=None, **kwargs):
        return geometry.align_points(a, b, weights=weights, return_class="tuple", **kwargs)

    def test_align_points_as_arrays(self):
        rng = np.random.default_rng(2)
        b = rng.normal(size=(6, 5, 3))
        rot = R.random(6, random_state=rng)
        t = rng.normal(size=(6, 3))
        a = np.einsum('sij,snj->sni', rot.as_matrix(), b) + t[:, None, :]
        rotation, translation = self.align_arrays(a, b, return_rssd=False)
        np.testing.assert_allclose(rotation, rot.as_matrix(), atol=1e-12)
        np.testing.assert_allclose(translation, t, atol=1e-12)
        # same result as scipy for one point set at a time, also with noise and weights
        a_noisy = a + 0.05 * rng.normal(size=a.shape)
        weights = rng.uniform(0.5, 2, size=5)
        for w in (None, weights):
            (rotation, translation), rssd = self.align_arrays(a_noisy, b, weights=w)
            for i in range(len(b)):
                ref_rotation, ref_translation, ref_rssd = self.align_points_scipy(a_noisy[i], b[i], w)
                np.testing.assert_allclose(rotation[i], ref_rotation.as_matrix(), atol=1e-12)
                np.testing.assert_allclose(translation[i], ref_translation, atol=1e-12)
                np.testing.assert_allclose(rssd[i], ref_rssd, atol=1e-12)
        # single point set, and a mirrored one: the result stays a rotation
        rotation, translation = self.align_arrays(a[0], b[0], return_rssd=False)
        np.testing.assert_allclose(rotation, rot[0].as_matrix(), atol=1e-12)
        rotation, _ = self.align_arrays(a * np.array([1, 1, -1]), b, return_rssd=False)
        np.testing.assert_allclose(np.linalg.det(rotation), 1)
        # more than one stack axis, and points in 2d (arrays only: RigidTransform is 3d with one stack axis)
        (rotation, translation), rssd = self.align_arrays(a.reshape(2, 3, 5, 3), b.reshape(2, 3, 5, 3))
        np.testing.assert_allclose(rotation.reshape(6, 3, 3), rot.as_matrix(), atol=1e-12)
        self.assertEqual((translation.shape, rssd.shape), ((2, 3, 3), (2, 3)))
        with self.assertRaises(ValueError):
            geometry.align_points(a.reshape(2, 3, 5, 3), b.reshape(2, 3, 5, 3))
        angle = 0.4
        rot_2d = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        b_2d = rng.normal(size=(5, 2))
        (rotation, translation), rssd = self.align_arrays(b_2d @ rot_2d.T + [1, 2], b_2d)
        np.testing.assert_allclose(rotation, rot_2d, atol=1e-12)
        np.testing.assert_allclose(translation, [1, 2], atol=1e-12)
        trafo, _ = geometry.align_points(3 * b_2d @ rot_2d.T + [1, 2], b_2d, keep_scale="uniform")
        np.testing.assert_allclose(trafo.as_matrix(), [[*3 * rot_2d[0], 1], [*3 * rot_2d[1], 2], [0, 0, 1]],
                                   atol=1e-12)
        with self.assertRaises(ValueError):
            geometry.align_points(b_2d, b_2d)

    def test_align_points_broadcasting(self):
        rng = np.random.default_rng(11)
        one = rng.normal(size=(10, 3))
        many = (np.einsum('sij,nj->sni', R.random(5, random_state=rng).as_matrix(), one) + rng.normal(size=(5, 1, 3))
                + 0.01 * rng.normal(size=(5, 10, 3)))
        weights_one, weights_many = rng.uniform(0.5, 2, size=10), rng.uniform(0.5, 2, size=(5, 10))
        for keep_scale in (True, "uniform"):
            for a, b in ((one[None], many), (one, many), (many, one[None]), (many, one)):
                for w in (None, weights_one, weights_many):
                    trafo, rssd = geometry.align_points(a, b, weights=w, keep_scale=keep_scale)
                    self.assertEqual((len(trafo), rssd.shape), (5, (5,)))
                    for i in range(5):  # as one set at a time
                        ref, ref_rssd = geometry.align_points(
                            a if a.shape[0] != 5 else a[i], b if b.shape[0] != 5 else b[i],
                            weights=w if w is None or w.ndim == 1 else w[i], keep_scale=keep_scale)
                        np.testing.assert_allclose(trafo[i].as_matrix()[..., :3, :],
                                                   ref.as_matrix()[..., :3, :].reshape(3, 4), atol=1e-12)
                        np.testing.assert_allclose(rssd[i], ref_rssd, atol=1e-12)
        many_nan = many.copy()
        many_nan[2, 3] = np.nan
        trafo, rssd = geometry.align_points(one, many_nan, ignore_nans=True)
        valid = np.arange(10) != 3
        np.testing.assert_allclose(trafo[2].translation,
                                   geometry.align_points(one[valid], many[2][valid])[0].translation, atol=1e-12)

    def test_align_points_arguments(self):
        rng = np.random.default_rng(7)
        b = rng.normal(size=(7, 3))
        a = R.random(random_state=rng).apply(b) + rng.normal(size=3) + 0.05 * rng.normal(size=b.shape)
        weights = rng.uniform(0.5, 2, size=7)
        reference, ref_rssd = geometry.align_points(a, b, weights=weights)
        # without rssd: the transformation alone
        trafo = geometry.align_points(a, b, weights=weights, return_rssd=False)
        self.assertIsInstance(trafo, geometry.RigidTransform)
        np.testing.assert_array_equal(trafo.translation, reference.translation)
        # lists, and dictionaries including the weights
        trafo, rssd = geometry.align_points(a.tolist(), b.tolist(), weights=weights.tolist())
        np.testing.assert_allclose(trafo.translation, reference.translation, atol=1e-12)
        keys = "abcdefg"
        trafo, rssd = geometry.align_points(dict(zip(keys, a)), dict(zip(keys[::-1], b[::-1])),
                                            weights=dict(zip(keys, weights)))
        np.testing.assert_allclose(trafo.translation, reference.translation, atol=1e-12)
        np.testing.assert_allclose(rssd, ref_rssd, atol=1e-12)
        # ignore_nans is available for every keep_scale
        a_nan = a.copy()
        a_nan[3] = np.nan
        valid = np.arange(7) != 3
        for keep_scale in (True, "uniform", False):
            trafo, rssd = geometry.align_points(a_nan, b, weights=weights, keep_scale=keep_scale, ignore_nans=True)
            ref, ref_rssd = geometry.align_points(a[valid], b[valid], weights=weights[valid], keep_scale=keep_scale)
            np.testing.assert_allclose(trafo.as_matrix(), ref.as_matrix(), atol=1e-12)
            np.testing.assert_allclose(rssd, ref_rssd, atol=1e-12)
        with self.assertRaises(ValueError):
            geometry.align_points(a, b, weights=-weights)
        with self.assertRaises(ValueError):
            geometry.align_points(a, b, return_class="unknown")

    def test_align_points_without_solution(self):
        import warnings
        rng = np.random.default_rng(8)
        b = rng.normal(size=(4, 6, 3))
        a = b + 1
        # points on a line: warning as scipy, but only then
        line = np.outer(np.linspace(-1, 1, 6), [1.0, 2.0, 3.0])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            geometry.align_points(a, b)
            geometry.align_points(a[0], b[0], keep_scale="uniform")
            R.align_vectors(a[0] - a[0].mean(axis=0), b[0] - b[0].mean(axis=0))
        with self.assertWarnsRegex(UserWarning, "not uniquely"):
            R.align_vectors(line, line)
        with self.assertWarnsRegex(UserWarning, "not uniquely"):
            trafo, rssd = geometry.align_points(line + 1, line)
        np.testing.assert_allclose(trafo.apply(line), line + 1, atol=1e-12)
        b_line = b.copy()
        b_line[2] = line
        with self.assertWarnsRegex(UserWarning, r"1 of 4 sets"):
            geometry.align_points(b_line + 1, b_line)
        with self.assertWarnsRegex(UserWarning, "not uniquely"):
            self.align_arrays(line.astype(np.float32) + 1, line.astype(np.float32))
        # no point with a weight: NaN and a warning, the other sets are not affected
        reference, ref_rssd = geometry.align_points(a, b)
        a_nan = a.copy()
        a_nan[1] = np.nan
        with self.assertWarnsRegex(RuntimeWarning, "1 of 4 point sets"):
            trafo, rssd = geometry.align_points(a_nan, b, ignore_nans=True)
        self.assertEqual(len(trafo), 4)
        np.testing.assert_array_equal(np.isnan(rssd), [False, True, False, False])
        np.testing.assert_array_equal(np.isnan(trafo.translation[:, 0]), [False, True, False, False])
        np.testing.assert_array_equal(geometry.isnan_rot(trafo.rotation), [False, True, False, False])
        np.testing.assert_allclose(trafo.translation[[0, 2, 3]], reference.translation[[0, 2, 3]], atol=1e-12)
        for keep_scale in (True, "uniform"):
            with self.assertWarnsRegex(RuntimeWarning, "The point set has no point"):
                trafo, rssd = geometry.align_points(a[0], b[0], weights=np.zeros(6), keep_scale=keep_scale)
            self.assertTrue(np.isnan(rssd) and np.all(np.isnan(trafo.as_matrix()[:3])))

    @staticmethod
    def align_points_affine_original(a, b, weights=None):
        """geometry.align_points(..., keep_scale=False) as on main: maps a onto b, returns the lstsq residuals."""
        A = np.hstack([a, np.ones((a.shape[0], 1))])
        if weights is not None:
            W = np.diag(np.sqrt(weights))
            A = W @ A
            b = W @ b
        X, residuals, rank, s = np.linalg.lstsq(A, b, rcond=None)
        mat = np.eye(4)
        mat[0:3, 0:4] = X.T
        return mat, residuals

    def test_align_points_affine(self):
        rng = np.random.default_rng(9)
        b = rng.normal(size=(9, 3))
        a = b @ rng.normal(size=(3, 3)) + rng.normal(size=3) + 0.05 * rng.normal(size=b.shape)
        weights = rng.uniform(0.5, 2, size=9)
        for w in (None, weights):
            trafo, rssd = geometry.align_points(a, b, weights=w, keep_scale=False)
            self.assertIsInstance(trafo, geometry.AffineTransformation)
            self.assertIsInstance(rssd, float)
            # b onto a, as Rotation.align_vectors(a, b) and the other values of keep_scale
            np.testing.assert_allclose(trafo.apply(b), a, atol=0.3)
            # the least squares solution of main with exchanged arguments; rssd from its squared residuals
            ref_mat, ref_residuals = self.align_points_affine_original(b, a, w)
            np.testing.assert_allclose(trafo.as_matrix(), ref_mat, atol=1e-10)
            np.testing.assert_allclose(rssd, np.sqrt(np.sum(ref_residuals)), atol=1e-10)
            residual = a - trafo.apply(b)
            np.testing.assert_allclose(rssd, np.sqrt(np.sum((1 if w is None else w) * np.sum(residual ** 2, axis=1))),
                                       atol=1e-12)
        linear, translation = geometry.align_points(a, b, weights=weights, keep_scale=False, return_rssd=False,
                                                    return_class="tuple")
        np.testing.assert_allclose(linear, ref_mat[:3, :3], atol=1e-10)
        np.testing.assert_allclose(translation, ref_mat[:3, 3], atol=1e-10)
        # stacks, float32, and 2d
        b_stack = rng.normal(size=(4, 9, 3))
        a_stack = b_stack @ rng.normal(size=(4, 3, 3)) + rng.normal(size=(4, 1, 3))
        trafo, rssd = geometry.align_points(a_stack, b_stack, keep_scale=False)
        self.assertEqual((trafo.as_matrix().shape, rssd.shape), ((4, 4, 4), (4,)))
        np.testing.assert_allclose(rssd, 0, atol=1e-6)
        for i in range(4):
            np.testing.assert_allclose(trafo[i].apply(b_stack[i]), a_stack[i], atol=1e-9)
        (linear, translation), rssd = self.align_arrays(a_stack.astype(np.float32), b_stack.astype(np.float32),
                                                        keep_scale=False)
        self.assertEqual([x.dtype for x in (linear, translation, rssd)], [np.float32] * 3)
        b_2d = rng.normal(size=(6, 2))
        shear = np.array([[1.0, 0.5], [0.0, 2.0]])
        trafo, rssd = geometry.align_points(b_2d @ shear.T + [1, 2], b_2d, keep_scale=False)
        np.testing.assert_allclose(trafo.as_matrix(), [[1, 0.5, 1], [0, 2, 2], [0, 0, 1]], atol=1e-12)
        # points in a plane do not define the transformation perpendicular to it: no error, the points are mapped
        flat = rng.normal(size=(7, 3)) * [1, 1, 0]
        trafo, rssd = geometry.align_points(flat + 1, flat, keep_scale=False)
        np.testing.assert_allclose(trafo.apply(flat), flat + 1, atol=1e-9)

    def test_align_points_direction_and_rssd(self):
        # every keep_scale maps b onto a, and its rssd is that of the returned transformation
        rng = np.random.default_rng(12)
        b = rng.normal(size=(8, 3))
        rot = R.random(random_state=rng)
        a = rot.apply(b) + [1, 2, 3]
        for keep_scale in (True, "uniform", False):
            trafo, rssd = geometry.align_points(a, b, keep_scale=keep_scale)
            np.testing.assert_allclose(trafo.apply(b), a, atol=1e-9)
            np.testing.assert_allclose(trafo.as_matrix()[..., :3, :3], rot.as_matrix(), atol=1e-9)
            np.testing.assert_allclose(rssd, 0, atol=1e-6)
        a_noisy = 1.3 * a + 0.1 * rng.normal(size=a.shape)
        weights = rng.uniform(0.5, 2, size=8)
        previous = np.inf
        for keep_scale in (True, "uniform", False):  # more freedom, smaller distance
            for w in (None, weights):
                trafo, rssd = geometry.align_points(a_noisy, b, weights=w, keep_scale=keep_scale)
                residual = a_noisy - trafo.apply(b)
                np.testing.assert_allclose(
                    rssd, np.sqrt(np.sum((1 if w is None else w) * np.sum(residual ** 2, axis=1))), atol=1e-12)
            self.assertLess(rssd, previous)
            previous = rssd

    def test_align_points_uniform_scale_stack(self):
        rng = np.random.default_rng(10)
        b = rng.normal(size=(5, 8, 3))
        a = 1.7 * np.einsum('sij,snj->sni', R.random(5, random_state=rng).as_matrix(), b) + rng.normal(size=(5, 1, 3))
        a += 0.05 * rng.normal(size=a.shape)
        weights = rng.uniform(0.5, 2, size=(5, 8))
        for w in (None, weights):
            trafo, rssd = geometry.align_points(a, b, weights=w, keep_scale="uniform")
            self.assertEqual((trafo.as_matrix().shape, rssd.shape), ((5, 4, 4), (5,)))
            (linear, translation), _ = self.align_arrays(a, b, weights=w, keep_scale="uniform")
            for i in range(5):
                ref_mat, ref_rssd = self.align_points_uniform_scipy(a[i], b[i], None if w is None else w[i])
                np.testing.assert_allclose(trafo.as_matrix()[i], ref_mat, atol=1e-12)
                np.testing.assert_allclose(rssd[i], ref_rssd, atol=1e-12)
                np.testing.assert_allclose(linear[i], ref_mat[:3, :3], atol=1e-12)
                np.testing.assert_allclose(translation[i], ref_mat[:3, 3], atol=1e-12)

    @staticmethod
    def align_points_scipy(a, b, weights=None):
        """RigidTransform.align_points as on main (scipy's Rotation.align_vectors)."""
        amean = np.average(a, weights=weights, axis=0, keepdims=True)
        bmean = np.average(b, weights=weights, axis=0, keepdims=True)
        rotation, rssd = R.align_vectors(a - amean, b - bmean, weights=weights)
        return rotation, amean[0] - rotation.apply(bmean[0]), rssd

    def test_rigid_transform_align_points(self):
        rng = np.random.default_rng(4)
        b = rng.normal(size=(7, 3))
        a = R.random(random_state=rng).apply(b) + rng.normal(size=3) + 0.05 * rng.normal(size=b.shape)
        weights = rng.uniform(0.5, 2, size=7)
        for w in (None, weights):
            trafo, rssd = geometry.RigidTransform.align_points(a, b, weights=w)
            ref_rotation, ref_translation, ref_rssd = self.align_points_scipy(a, b, w)
            self.assertTrue(trafo.single)
            self.assertIsInstance(rssd, float)
            np.testing.assert_allclose(trafo.rotation.as_matrix(), ref_rotation.as_matrix(), atol=1e-12)
            np.testing.assert_allclose(trafo.translation, ref_translation, atol=1e-12)
            np.testing.assert_allclose(rssd, ref_rssd, atol=1e-12)
            np.testing.assert_allclose(geometry.align_points(a, b, weights=w)[0].translation, ref_translation,
                                       atol=1e-12)
        # dictionaries: common keys
        keys = "abcdefg"
        trafo, _ = geometry.RigidTransform.align_points(
            {k: v for k, v in zip(keys, a)}, {k: v for k, v in zip(keys[1:] + "x", b[1:].tolist() + [[0, 0, 0]])})
        np.testing.assert_allclose(trafo.translation, self.align_points_scipy(a[1:], b[1:])[1], atol=1e-12)
        # ignore_nans: as without these points
        a_nan, b_nan = a.copy(), b.copy()
        a_nan[2, 1] = np.nan
        b_nan[5] = np.nan
        valid = np.array([True, True, False, True, True, False, True])
        for w in (None, weights):
            trafo, rssd = geometry.RigidTransform.align_points(a_nan, b_nan, weights=w, ignore_nans=True)
            ref_rotation, ref_translation, ref_rssd = self.align_points_scipy(a[valid], b[valid],
                                                                              None if w is None else w[valid])
            np.testing.assert_allclose(trafo.rotation.as_matrix(), ref_rotation.as_matrix(), atol=1e-12)
            np.testing.assert_allclose(trafo.translation, ref_translation, atol=1e-12)
            np.testing.assert_allclose(rssd, ref_rssd, atol=1e-12)
        # several point sets at once, with different invalid points
        a_stack, b_stack = np.stack((a, a_nan, a[::-1])), np.stack((b, b_nan, b[::-1]))
        trafo, rssd = geometry.RigidTransform.align_points(a_stack, b_stack, ignore_nans=True)
        self.assertEqual(len(trafo), 3)
        self.assertEqual(rssd.shape, (3,))
        for i, sel in enumerate((slice(None), valid, slice(None))):
            ref_rotation, ref_translation, ref_rssd = self.align_points_scipy(a_stack[i][sel], b_stack[i][sel])
            np.testing.assert_allclose(trafo[i].rotation.as_matrix(), ref_rotation.as_matrix(), atol=1e-12)
            np.testing.assert_allclose(trafo[i].translation, ref_translation, atol=1e-12)
            np.testing.assert_allclose(rssd[i], ref_rssd, atol=1e-12)

    @staticmethod
    def align_points_uniform_scipy(a, b, weights=None):
        """The transformation of geometry.align_points(..., keep_scale="uniform") as on main (scipy's
        Rotation.align_vectors), with the rssd of this transformation. (main returned the rssd of align_vectors,
        i.e. of b scaled by `prescale` instead of the fitted `scale`.)"""
        amean = np.average(a, weights=weights, axis=0, keepdims=True)
        bmean = np.average(b, weights=weights, axis=0, keepdims=True)
        a0, b0 = a - amean, b - bmean
        bnorm = np.average(np.sum(b0 ** 2, axis=1), weights=weights)
        prescale = np.sqrt(np.average(np.sum(a0 ** 2, axis=1), weights=weights) / bnorm)
        rotation, _ = R.align_vectors(a0, b0 * prescale, weights=weights)
        scale = np.average(np.sum(a0 * rotation.apply(b0), axis=1), weights=weights) / bnorm
        mat = np.eye(4)
        mat[:3, :3] = scale * rotation.as_matrix()
        mat[:3, -1] = amean[0] - scale * rotation.apply(bmean[0])
        squared = np.sum((a - (b @ mat[:3, :3].T + mat[:3, -1])) ** 2, axis=1)
        return mat, np.sqrt(np.sum(squared if weights is None else weights * squared))

    def test_align_points_uniform_scale(self):
        rng = np.random.default_rng(6)
        b = rng.normal(size=(9, 3))
        rot, t = R.random(random_state=rng), rng.normal(size=3)
        a = 2.5 * rot.apply(b) + t
        # exact data: the transformation is recovered
        trafo, rssd = geometry.align_points(a, b, keep_scale="uniform")
        self.assertIsInstance(trafo, geometry.AffineTransformation)
        np.testing.assert_allclose(trafo.apply(b), a, atol=1e-12)
        np.testing.assert_allclose(trafo.get_scaling(), 2.5)
        np.testing.assert_allclose(rssd, 0, atol=1e-6)
        # noisy data, with and without weights, also as dictionaries: as the previous implementation
        a_noisy = a + 0.05 * rng.normal(size=a.shape)
        weights = rng.uniform(0.5, 2, size=9)
        for w in (None, weights):
            trafo, rssd = geometry.align_points(a_noisy, b, weights=w, keep_scale="uniform")
            ref_mat, ref_rssd = self.align_points_uniform_scipy(a_noisy, b, w)
            np.testing.assert_allclose(trafo.as_matrix(), ref_mat, atol=1e-12)
            np.testing.assert_allclose(rssd, ref_rssd, atol=1e-12)
        keys = "abcdefghi"
        trafo, _ = geometry.align_points(dict(zip(keys, a_noisy)), dict(zip(keys, b)), keep_scale="uniform")
        self.assertEqual(trafo.as_matrix().shape, (4, 4))
        np.testing.assert_allclose(trafo.get_scaling(), 2.5, atol=0.1)

    def test_dtype_is_kept(self):
        rng = np.random.default_rng(5)
        b64 = rng.normal(size=(4, 6, 3))
        a64 = np.einsum('sij,snj->sni', R.random(4, random_state=rng).as_matrix(), b64) + rng.normal(size=(4, 1, 3))
        weights64 = rng.uniform(0.5, 2, size=6)
        for dtype, atol in ((np.float32, 1e-5), (np.float64, 1e-12)):
            a, b, weights = a64.astype(dtype), b64.astype(dtype), weights64.astype(dtype)
            for w in (None, weights, weights64):  # weights do not change the dtype of the points
                for keep_scale in (True, "uniform"):
                    results, rssd = self.align_arrays(a, b, weights=w, keep_scale=keep_scale)
                    self.assertEqual([r.dtype for r in (*results, rssd)], [dtype] * 3)
                    reference, _ = self.align_arrays(a64, b64, weights=w, keep_scale=keep_scale)
                    for r, ref in zip(results, reference):
                        np.testing.assert_allclose(r, ref, atol=10 * atol)
            self.assertEqual(geometry.align_points(a, b)[0].translation.dtype, dtype)
            self.assertEqual(geometry.align_points(a, b, keep_scale="uniform")[0].as_matrix().dtype, dtype)
            results = geometry.closest_points_between_line_pairs(a[:, :, None], b[:, :, None], b[:, None], a[:, None])
            self.assertEqual([r.dtype for r in results], [dtype] * 4)
            self.assertEqual(results[0].shape, (4, 6, 6, 3))
            results = geometry.best_fit_line(a[0])
            self.assertEqual([r.dtype for r in results], [dtype] * 3)
            self.assertEqual(geometry.best_fit_line(a[0], return_class="line").position.dtype, dtype)
            # parallel lines are recognized in every precision
            self.assertTrue(np.all(np.isnan(geometry.closest_points_between_line_pairs(
                a[0, 0], b[0, 0], a[0, 1], -3 * b[0, 0])[0])))
        # mixed precision: usual promotion; integers and lists: floating point; dtype on request
        def align(*args, **kwargs): return self.align_arrays(*args, return_rssd=False, **kwargs)
        self.assertEqual(align(a64.astype(np.float32), b64)[0].dtype, np.float64)
        self.assertEqual(align(np.round(10 * a64[0]).astype(np.int16),
                               np.round(10 * b64[0]).astype(np.int16))[0].dtype, np.float32)
        self.assertEqual(align(np.round(10 * a64[0]).astype(int),
                               np.round(10 * b64[0]).astype(int))[0].dtype, np.float64)
        self.assertEqual(align(a64, b64, dtype=np.float32)[1].dtype, np.float32)
        self.assertEqual(geometry.closest_points_between_line_pairs((0, 0, 0), (2, 0, 0), (3, 5, 1), (0, -1, 0),
                                                               dtype=np.float32)[0].dtype, np.float32)
        array = a64.astype(np.float32)
        self.assertIs(geometry.as_floating(array)[0], array)
        # intersect of stacks keeps what the caller passed, also for integer directions
        positions = np.array([[[0, 0, 0], [1, 1, 0]], [[0, 0, 0], [0, 2, 5]]])
        directions = np.array([[[1, 0, 0], [0, 1, 0]], [[0, 0, 3], [0, 1, 0]]])
        for dtype in (int, np.float32, np.float64):
            pos, direc = positions.astype(dtype), directions.astype(dtype)
            np.testing.assert_allclose(geometry.intersect(pos, direc), [[1, 0, 0], [0, 0, 5]], atol=1e-6)
            np.testing.assert_array_equal(direc, directions)

    def test_closest_points_between_line_pairs(self):
        point_a, point_b, t_a, t_b = geometry.closest_points_between_line_pairs(
            (0, 0, 0), (2, 0, 0), (3, 5, 1), (0, -1, 0))
        np.testing.assert_allclose(point_a, (3, 0, 0))
        np.testing.assert_allclose(point_b, (3, 0, 1))
        np.testing.assert_allclose((t_a, t_b), (1.5, 5))
        # every line of one bundle against every line of another; the connection is perpendicular to both
        rng = np.random.default_rng(3)
        pos_a, dir_a = rng.normal(size=(4, 1, 3)), rng.normal(size=(4, 1, 3))
        pos_b, dir_b = rng.normal(size=(1, 5, 3)), rng.normal(size=(1, 5, 3))
        point_a, point_b, t_a, t_b = geometry.closest_points_between_line_pairs(pos_a, dir_a, pos_b, dir_b)
        self.assertEqual(point_a.shape, (4, 5, 3))
        self.assertEqual(t_b.shape, (4, 5))
        np.testing.assert_allclose(np.sum((point_a - point_b) * dir_a, axis=-1), 0, atol=1e-9)
        np.testing.assert_allclose(np.sum((point_a - point_b) * dir_b, axis=-1), 0, atol=1e-9)
        np.testing.assert_allclose(point_a, pos_a + t_a[..., None] * dir_a)
        # the two-line case of intersect: its point is the middle of the two closest points
        for i in range(4):
            for j in range(5):
                np.testing.assert_allclose(0.5 * (point_a[i, j] + point_b[i, j]), geometry.intersect(
                    np.stack((pos_a[i, 0], pos_b[0, j])), np.stack((dir_a[i, 0], dir_b[0, j]))), atol=1e-9)
        # unit directions: the same with normalized=True, also in float32 and for parallel lines
        unit_a = dir_a / np.linalg.norm(dir_a, axis=-1, keepdims=True)
        unit_b = dir_b / np.linalg.norm(dir_b, axis=-1, keepdims=True)
        unit_b[0, 0] = -unit_a[2, 0]
        for dtype, atol in ((np.float64, 1e-9), (np.float32, 1e-3)):
            args = [x.astype(dtype) for x in (pos_a, unit_a, pos_b, unit_b)]
            reference = geometry.closest_points_between_line_pairs(*args)
            results = geometry.closest_points_between_line_pairs(*args, normalized=True)
            for result, ref in zip(results, reference):
                self.assertEqual(result.dtype, dtype)
                np.testing.assert_allclose(result, ref, atol=atol)
            self.assertTrue(np.all(np.isnan(results[0][2, 0])) and not np.any(np.isnan(results[0][1])))
        # lines through a common point meet there, as intersect finds it
        common = rng.normal(size=3)
        directions = rng.normal(size=(2, 3))
        positions = common + rng.normal(size=(2, 1)) * directions
        point_a, point_b, _, _ = geometry.closest_points_between_line_pairs(positions[0], directions[0], positions[1],
                                                                       directions[1])
        np.testing.assert_allclose(point_a, common)
        np.testing.assert_allclose(point_b, geometry.intersect(positions, directions))
        # intersect, many sets of lines at once: same as one set at a time, also with invalid lines and for
        # sets that have no intersection
        commons = rng.normal(size=(6, 3))
        directions = rng.normal(size=(6, 4, 3))
        positions = commons[:, None, :] + rng.normal(size=(6, 4, 1)) * directions
        positions[1, 2] = np.nan
        directions[4] = directions[4, 0]
        result = geometry.intersect(positions, directions)
        self.assertEqual(result.shape, (6, 3))
        for i in range(6):
            np.testing.assert_allclose(result[i], geometry.intersect(positions[i], directions[i]), atol=1e-9)
        np.testing.assert_allclose(result[:4], commons[:4], atol=1e-9)
        self.assertTrue(np.all(np.isnan(result[4])))
        # parallel lines
        self.assertTrue(np.all(np.isnan(geometry.closest_points_between_line_pairs(
            (0, 0, 0), (1, 0, 0), (0, 1, 0), (-2, 0, 0))[0])))


if __name__ == '__main__':
    unittest.main()
