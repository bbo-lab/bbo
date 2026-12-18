import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from bbo.motion import Graph, Points, Transformation, interpolate


def turn(degrees, axis='z'):
    """Rotation matrices around an axis: (3, 3) for one angle, (n, 3, 3) for several."""
    vector = np.eye(3)['xyz'.index(axis)]
    return Rotation.from_rotvec(np.multiply.outer(np.radians(degrees), vector)).as_matrix()


def angle(rotation):
    """The angles around z in degrees."""
    return np.degrees(rotation.as_rotvec()[..., 2])


class TestTransformation(unittest.TestCase):
    def setUp(self):
        self.times = np.array([0, 10, 20, 30, 40])
        R = turn([0, 10, 20, 30, 40])
        t = np.stack((np.arange(5.0), np.zeros(5), np.zeros(5)), axis=1)
        R[2], t[2] = np.nan, np.nan  # lost
        self.moving = Transformation('leds', 'camera', R, t, self.times, 'cm')
        self.fixed = Transformation('camera', 'world', turn(90, 'x'), [0, 0, 5], unit='cm')

    def test_product_and_inverse(self):
        both = self.fixed * self.moving
        self.assertEqual((both.source, both.target, both.unit, both.dynamic), ('leds', 'world', 'cm', True))
        point = np.array([1.0, 2, 3])
        np.testing.assert_allclose(both.apply(point), self.fixed.apply(self.moving.apply(point)))
        np.testing.assert_allclose(both.inv().apply(both.apply(point), each=True)[[0, 1, 3, 4]], np.tile(point, (4, 1)), atol=1e-12)
        self.assertEqual(both.valid.tolist(), [True, True, False, True, True])
        np.testing.assert_allclose((self.moving.inv() * self.moving).R[0], np.eye(3), atol=1e-12)
        with self.assertRaises(ValueError):
            self.moving * self.fixed
        with self.assertRaises(ValueError):
            self.fixed.in_unit('mm') * self.moving
        self.assertEqual((self.fixed.in_unit('mm') * self.moving.in_unit('mm')).t[1].tolist(), [10, 0, 50])
        self.assertIsNone((Transformation('camera', 'world') * self.moving).unit)

    def test_apply(self):
        points = np.arange(12.0).reshape(2, 2, 3)
        self.assertEqual(self.fixed.apply(points).shape, (2, 2, 3))
        self.assertEqual(self.moving.apply(points).shape, (5, 2, 2, 3))
        np.testing.assert_allclose(self.moving.apply(points)[1, 1, 0], self.moving.R[1] @ points[1, 0] + self.moving.t[1])
        each = self.moving.apply(np.arange(15.0).reshape(5, 3), each=True)
        np.testing.assert_allclose(each[3], self.moving.R[3] @ [9, 10, 11] + self.moving.t[3])

        leds = Points(['a', 'b'], [[1, 0, 0], [0, 1, 0]], 'leds', unit='cm', name='leds')
        moved = self.moving.apply(leds)
        self.assertEqual((moved.system, moved.coords.shape, moved.times.tolist()), ('camera', (5, 2, 3), self.times.tolist()))
        np.testing.assert_allclose(moved['a'][1], self.moving.R[1] @ [1, 0, 0] + [1, 0, 0])
        np.testing.assert_allclose(self.fixed.apply(moved)['b'][3], self.fixed.apply(moved['b'][3]))
        with self.assertRaises(ValueError):
            self.fixed.apply(leds)  # they are not in its source
        with self.assertRaises(ValueError):
            self.moving.apply(Points(['a'], np.zeros((2, 1, 3)), 'leds', times=[0, 1]))

    def test_at(self):
        at = self.moving.at([-1, 0, 5, 10, 15, 25, 35, 40, 41])
        self.assertEqual(at.valid.tolist(), [False, True, True, True, False, False, True, True, False])
        np.testing.assert_allclose(at.t[[2, 6], 0], [0.5, 3.5])
        np.testing.assert_allclose(angle(at.rotation[[2, 6]]), [5, 35])
        self.assertEqual(at.rigid.translation.shape, (9, 3))
        # A gap is only bridged if it is said to be short enough
        self.assertEqual(self.moving.at([15, 25], max_gap=19).valid.tolist(), [False, False])
        bridged = self.moving.at([15, 25], max_gap=20)
        np.testing.assert_allclose(bridged.t[:, 0], [1.5, 2.5])
        np.testing.assert_allclose(angle(bridged.rotation), [15, 25])
        # One time: the transformation of this moment. Times in any order
        single = self.moving.at(5)
        self.assertEqual((single.dynamic, single.R.shape), (False, (3, 3)))
        np.testing.assert_allclose(self.moving.at([35, 5]).t[:, 0], [3.5, 0.5])
        self.assertIs(self.fixed.at([1, 2]), self.fixed)

    def test_smoothed(self):
        smooth = self.moving.smoothed(translation=10, rotation=10)
        self.assertEqual(smooth.valid.tolist(), self.moving.valid.tolist())
        self.assertTrue(0 < smooth.t[0, 0] < smooth.t[1, 0] < 2)
        angles = angle(smooth.rotation[[0, 1, 3, 4]])
        self.assertTrue(np.all(np.diff(angles) > 0) and 0 < angles[0] and angles[-1] < 40)
        self.assertIs(self.moving.smoothed(), self.moving)
        only = self.moving.smoothed(rotation=10)
        np.testing.assert_allclose(only.t[[0, 1, 3, 4]], self.moving.t[[0, 1, 3, 4]])

    def test_derivatives(self):
        times = np.arange(0, 210, 10)  # ms
        s = times / 1000
        # 2 cm/s² along x and 3 cm/s along y, turning around z of the target with 4 rad/s²; z is the y axis of the source
        t = np.stack((s ** 2, 3 * s, np.zeros(len(s))), axis=1)
        R = turn(np.degrees(2 * s ** 2)) @ turn(90, 'x')
        moving = Transformation('head', 'world', R, t, times, 'cm')
        inner = slice(2, -2)
        np.testing.assert_allclose(moving.velocity(time_unit='ms')[inner], np.stack((2 * s, 3 + 0 * s, 0 * s), axis=1)[inner])
        np.testing.assert_allclose(moving.velocity()[1], [0.00002, 0.003, 0], atol=1e-12)  # per ms
        np.testing.assert_allclose(moving.acceleration(time_unit='ms')[inner], [[2, 0, 0]] * 17, atol=1e-9)
        np.testing.assert_allclose(moving.angular_velocity(time_unit='ms', in_target=True)[inner],
                                   np.outer(4 * s, [0, 0, 1])[inner], atol=1e-9)
        np.testing.assert_allclose(moving.angular_velocity(time_unit='ms')[inner], np.outer(4 * s, [0, 1, 0])[inner], atol=1e-9)
        np.testing.assert_allclose(moving.angular_acceleration(time_unit='ms', in_target=True)[inner], [[0, 0, 4]] * 17, atol=1e-9)
        np.testing.assert_allclose(moving.angular_acceleration(time_unit='ms')[inner], [[0, 4, 0]] * 17, atol=1e-9)
        # At other times, and the samples of a way
        np.testing.assert_allclose(interpolate(moving.velocity(), times, [15, 500])[:, 1], [0.003, np.nan])
        graph = Graph()
        graph.add(moving)
        graph.add(self.fixed)
        self.assertEqual(graph.transformation('world', 'head').sample_times().tolist(), times.tolist())
        self.assertEqual(len(graph.transformation('world', 'camera').sample_times()), 0)
        # NaN at the ends, one more for each step, and next to what is not known
        self.assertEqual(np.isfinite(moving.velocity()[:, 0]).tolist(), [False] + [True] * 19 + [False])
        self.assertEqual(np.isfinite(moving.angular_acceleration()[:, 2]).tolist(), [False] * 2 + [True] * 17 + [False] * 2)
        self.assertEqual(np.isfinite(self.moving.velocity()[:, 0]).tolist(), [False] * 5)
        self.assertEqual(np.isfinite(self.moving.angular_velocity()[:, 2]).tolist(), [False] * 5)
        # Smoothing is for what is differentiated: noise gets smaller, a constant velocity stays
        noisy = Transformation('head', 'world', None, t + np.random.default_rng(1).normal(0, 0.01, t.shape), times, 'cm')
        error = [np.nanstd(noisy.velocity(sigma, 'ms')[4:-4, 1] - 3) for sigma in (None, 20)]
        self.assertTrue(error[1] < error[0] / 2 and abs(np.nanmean(noisy.velocity(20, 'ms')[4:-4, 1]) - 3) < 0.1)
        with self.assertRaisesRegex(ValueError, 'is fixed'):
            self.fixed.velocity()

    def test_points(self):
        coords = np.zeros((3, 2, 3))
        coords[:, 0, 0], coords[:, 1, 1] = [0, 1, 2], [0, np.nan, 4]
        points = Points(['a', 'b'], coords, 'world', times=[0, 10, 20], unit='cm')
        at = points.at([5, 15, 30])
        np.testing.assert_allclose(at['a'][:, 0], [0.5, 1.5, np.nan])
        self.assertTrue(np.all(np.isnan(at['b'][:, 1])))
        np.testing.assert_allclose(points.at([5], max_gap=20)['b'][:, 1], [1])
        self.assertEqual(points.at(10)['a'].tolist(), [1, 0, 0])
        self.assertEqual(points.in_unit('mm')['a'][2].tolist(), [20, 0, 0])
        with self.assertRaises(KeyError):
            points['c']
        with self.assertRaises(ValueError):
            Points(['a'], np.zeros((2, 3)), 'world')


class TestGraph(unittest.TestCase):
    def setUp(self):
        self.times = np.arange(0, 50, 10)
        t = np.stack((np.arange(5.0), np.zeros(5), np.zeros(5)), axis=1)
        self.leds2cam = Transformation('leds', 'camera', turn([0, 10, 20, 30, 40]), t, self.times, 'cm')
        self.graph = Graph(default_times=lambda: self.times)
        self.graph.add(self.leds2cam, label='tracking')
        self.graph.add(Transformation('camera', 'world', turn(90, 'x'), [0, 0, 5], unit='cm'))
        self.graph.add(lambda: Transformation('leds', 'anat', turn(180), [0, 1, 0], unit='cm'), 'leds', 'anat', False)

    def test_route(self):
        route = self.graph.transformation('anat', 'world')
        self.assertEqual((route.systems, route.fixed), (['anat', 'leds', 'camera', 'world'], False))
        found = route.at()
        self.assertEqual((found.source, found.target, found.unit, found.times.tolist()), ('anat', 'world', 'cm', self.times.tolist()))
        anat2leds = Transformation('leds', 'anat', turn(180), [0, 1, 0]).inv()
        expected = Transformation('camera', 'world', turn(90, 'x'), [0, 0, 5]) * self.leds2cam * anat2leds
        np.testing.assert_allclose(found.R, expected.R, atol=1e-12)
        np.testing.assert_allclose(found.t, expected.t, atol=1e-12)
        np.testing.assert_allclose(self.graph.transformation('world', 'anat').at(15).R, expected.at(15).inv().R, atol=1e-12)
        fixed = self.graph.transformation('world', 'camera')
        self.assertTrue(fixed.fixed and not fixed.at([1, 2]).dynamic)
        self.assertEqual(self.graph.transformation('anat', 'anat').at().R.tolist(), np.eye(3).tolist())
        self.assertEqual(self.graph.systems, ['leds', 'camera', 'world', 'anat'])
        for source, target in (('anat', 'moon'), ('moon', 'anat')):
            with self.assertRaises(ValueError):
                self.graph.transformation(source, target)
        self.graph.add(Transformation('moon', 'sun'))
        with self.assertRaisesRegex(ValueError, "No transformations connect"):
            self.graph.transformation('anat', 'moon')
        with self.assertRaisesRegex(ValueError, "needs times"):
            graph = Graph()
            graph.add(self.leds2cam)
            graph.transformation('leds', 'camera').at()

    def test_several_for_the_same_systems(self):
        # A second tracking for later times: each one is used where it is
        late = Transformation('leds', 'camera', turn([50, 60]), [[5, 0, 0], [6, 0, 0]], [50, 60], 'cm')
        second = self.graph.add(late, label='second tracking')
        found = self.graph.transformation('leds', 'camera').at([35, 45, 55, 70])
        np.testing.assert_allclose(found.t[:, 0], [3.5, np.nan, 5.5, np.nan])
        # Both for the same time: an error, unless a rank decides
        second.transformation = Transformation('leds', 'camera', turn([50, 60]), [[5, 0, 0], [6, 0, 0]], [30, 60], 'cm')
        with self.assertRaisesRegex(ValueError, "tracking, second tracking"):
            self.graph.transformation('leds', 'camera').at([35])
        self.assertEqual(self.graph.transformation('leds', 'camera').at([20, 61]).valid.tolist(), [True, False])
        second.rank = -1
        np.testing.assert_allclose(self.graph.transformation('leds', 'camera').at([20, 45]).t[:, 0], [2, 5.5])
        # Limited by hand
        second.rank, second.start = 0, 41
        np.testing.assert_allclose(self.graph.transformation('leds', 'camera').at([35, 45]).t[:, 0], [3.5, 5.5])

    def test_several_ways(self):
        other = self.graph.add(Transformation('anat', 'world', unit='cm'), label='direct')
        self.assertEqual(self.graph.transformation('world', 'anat').systems, ['world', 'anat'])
        self.graph.add(Transformation('world', 'room'))
        self.graph.add(Transformation('leds', 'room'))
        with self.assertRaisesRegex(ValueError, "several ways from anat to room"):
            self.graph.transformation('anat', 'room')
        other.rank = 1
        self.assertEqual(self.graph.transformation('anat', 'room').systems, ['anat', 'leds', 'room'])


if __name__ == '__main__':
    unittest.main()
