import unittest

from qlib.utils import auto_filter_kwargs


class TestAutoFilterKwargs(unittest.TestCase):
    def test_preserves_keyword_only_arguments(self):
        def target(x, *, reweighter=None):
            return x, reweighter

        wrapped = auto_filter_kwargs(target, warning=False)
        self.assertEqual(wrapped(1, reweighter="w", unused=42), (1, "w"))

    def test_preserves_positional_and_drops_unknown(self):
        def target(x, y=2):
            return x, y

        wrapped = auto_filter_kwargs(target, warning=False)
        self.assertEqual(wrapped(1, y=5, extra=9), (1, 5))


if __name__ == "__main__":
    unittest.main()
