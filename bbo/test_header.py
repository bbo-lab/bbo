import tempfile
import unittest
import warnings
from pathlib import Path

from bbo import header


class TestMissingDependencies(unittest.TestCase):
    """c depends on b and other, b depends on a."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.a, self.b, self.c, self.other = (Path(folder.name) / f'{name}.txt' for name in ('a', 'b', 'c', 'other'))
        self.a.write_text('a\n')
        self.other.write_text('other\n')
        self.b.write_text(header.make_header({'a': self.a}, relative_to=folder.name) + 'b\n')
        self.c.write_text(header.make_header({'b': self.b, 'other': self.other}, relative_to=folder.name) + 'c\n')

    def warned(self, **kwargs):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            self.assertTrue(header.check_header(self.c, missing='warn', **kwargs))
        self.assertTrue(all(w.category is header.MissingDependencyWarning for w in caught))
        return [str(w.message) for w in caught]

    def test_all_there(self):
        self.assertTrue(header.check_header(self.c, recursive=True))
        self.assertEqual(self.warned(recursive=True), [])

    def test_missing_is_an_error_by_default(self):
        self.b.unlink()
        self.assertRaises(header.MissingDependencyError, header.check_header, self.c)

    def test_missing_gives_a_warning(self):
        self.b.unlink()
        texts = self.warned(recursive=True)
        self.assertEqual(len(texts), 1)
        self.assertIn('Dependency b', texts[0])

    def test_missing_dependency_of_a_dependency(self):
        self.a.unlink()
        self.assertRaises(header.MissingDependencyError, header.check_header, self.c, recursive=True)
        for recursive, n in ((None, 0), (1, 1), (True, 1)):
            self.assertEqual(len(self.warned(recursive=recursive)), n)

    def test_changed_is_an_error_in_any_case(self):
        self.b.unlink()  # comes before the one that has changed
        self.other.write_text('changed\n')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with self.assertRaises(header.DependencyError) as caught:
                header.check_header(self.c, missing='warn')
        self.assertNotIsInstance(caught.exception, header.MissingDependencyError)

    def test_unknown_value(self):
        self.assertRaises(ValueError, header.check_header, self.c, missing='ignore')


if __name__ == '__main__':
    unittest.main()
