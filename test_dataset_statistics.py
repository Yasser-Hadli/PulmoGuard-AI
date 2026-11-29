import unittest
import pandas as pd
from dataset_statistics import summarize


class StatisticsTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({'ImageId': ['a', 'b'], 'positive': [True, False], 'mask_pixels': [2, 0], 'total_pixels': [10, 10], 'surface_pct': [20., 0.]})

    def test_proportions_and_values(self):
        s = summarize(self.df)
        self.assertEqual((s['images'], s['positive'], s['negative'], s['positive_pct']), (2, 1, 1, 50))
        self.assertEqual(s['positive_surface']['median'], 20)

    def test_missing(self):
        self.df.loc[0, 'surface_pct'] = None
        with self.assertRaises(ValueError): summarize(self.df)

    def test_out_of_range(self):
        self.df.loc[0, 'surface_pct'] = 101
        with self.assertRaises(ValueError): summarize(self.df)

    def test_missing_category(self):
        s = summarize(self.df.iloc[[1]])
        self.assertIsNone(s['positive_surface']); self.assertIsNone(s['negative_positive_ratio'])

    def test_contradiction(self):
        self.df.loc[0, 'surface_pct'] = 0
        with self.assertRaises(ValueError): summarize(self.df)


if __name__ == '__main__': unittest.main()
