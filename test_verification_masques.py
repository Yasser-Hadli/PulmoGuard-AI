import unittest

import numpy as np

from verification_masques import decode_rle, fusionner


class TestRLE(unittest.TestCase):
    def test_offsets_relative_and_column_order(self):
        expected = np.array([[0, 1, 0], [1, 0, 1], [1, 0, 1]], dtype=np.uint8)
        np.testing.assert_array_equal(decode_rle("1 3 3 2", (3, 3)), expected)

    def test_empty_and_boundaries(self):
        self.assertFalse(decode_rle("-1", (2, 3)).any())
        np.testing.assert_array_equal(decode_rle("0 1 4 1", (2, 3)), [[1, 0, 0], [0, 0, 1]])

    def test_union_overlap(self):
        np.testing.assert_array_equal(fusionner(["0 2", "1 2"], (2, 2)), [[1, 1], [1, 0]])

    def test_invalid(self):
        for rle in (None, "", "1", "a 2", "-2 1", "1 0", "3 2"):
            with self.subTest(rle=rle), self.assertRaises(ValueError):
                decode_rle(rle, (2, 2))


if __name__ == "__main__":
    unittest.main()
