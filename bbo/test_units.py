import unittest

import numpy as np

from bbo import units


class TestUnits(unittest.TestCase):
    def test_convert(self):
        np.testing.assert_allclose(units.convert([1.5, 2], 's', 'ms'), [1500, 2000])
        np.testing.assert_allclose(units.convert(2.5, 'cm', 'mm'), 25)
        np.testing.assert_allclose(units.convert(180, 'deg', 'rad'), np.pi)
        np.testing.assert_allclose(units.convert(50, 'ms', 'frames', fps=200), 10)
        np.testing.assert_allclose(units.convert(np.arange(5), 'frames', 's', fps=59.94), np.arange(5) / 59.94)
        assert units.convert(3, 'cm', 'cm') == 3 and np.isnan(units.convert(np.nan, 'm', 'cm'))

    def test_to_us(self):
        times = units.to_us([1, 2], 's')
        assert times.dtype == np.int64 and times.tolist() == [1000000, 2000000]
        assert units.to_us(0.0000014, 's') == 1
        unix = 1789000000123456  # exact, also where a float would not be
        assert units.to_us(np.array([unix * 5 + 1]), 'us')[0] == unix * 5 + 1
        assert units.to_us(np.array([unix * 1000 + 499, unix * 1000 + 500, -1500]), 'ns').tolist() == [unix, unix + 1, -1]
        assert units.to_us([1499.0, 2500.5], 'ns').tolist() == [1, 3] and units.convert(1, 'us', 'ns') == 1000
        # Frame times are rounded each on its own: the error does not add up
        frames = np.arange(10 ** 6)
        assert np.max(np.abs(units.to_us(frames, 'frames', fps=60) - frames / 60 * 1e6)) <= 0.5 + 1e-3
        with self.assertRaises(ValueError):
            units.to_us([0, np.nan], 's')

    def test_wrong_units(self):
        for source, target, fps in (('s', 'cm', None), ('x', 's', None), ('s', 'sec', None), ('frames', 's', None),
                                    ('frames', 'us', 0)):
            with self.assertRaises(ValueError):
                units.convert(1, source, target, fps)

    def test_split(self):
        for name, expected in (('offset_ms', ('offset', 'ms')), ('t_us', ('t', 'us')), ('offset', ('offset', None)),
                               ('smooth_rotation_ms', ('smooth_rotation', 'ms')), ('offset_frames', ('offset', 'frames')),
                               ('max_gap', ('max_gap', None)), ('us', ('us', None)), ('_us', ('_us', None))):
            assert units.split(name) == expected
        assert units.split('x_cm', 'time') == ('x_cm', None) and units.split('x_cm', 'length') == ('x', 'cm')


if __name__ == '__main__':
    unittest.main()
