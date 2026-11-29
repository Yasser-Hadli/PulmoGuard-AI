import unittest
import pandas as pd
from validate_splits import validate_tables


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.splits = {'train': pd.DataFrame({'ImageId': ['a', 'b'], 'positive': ['True', 'False']}),
                       'val': pd.DataFrame({'ImageId': ['c'], 'positive': ['False']}),
                       'test': pd.DataFrame({'ImageId': ['d'], 'positive': ['True']})}
        self.annotations = {'a': ['0 1'], 'b': ['-1'], 'c': ['-1'], 'd': ['0 1']}
        self.paths = dict.fromkeys(self.annotations, 'path')

    def check(self):
        return validate_tables(self.splits, self.annotations, self.paths)

    def test_valid(self):
        self.assertEqual(len(self.check()), 4)

    def test_duplicate(self):
        self.splits['train'] = pd.concat([self.splits['train'], self.splits['train'].iloc[[0]]])
        with self.assertRaises(ValueError): self.check()

    def test_overlap(self):
        self.splits['val'].loc[0, 'ImageId'] = 'b'
        with self.assertRaises(ValueError): self.check()

    def test_missing_and_empty(self):
        self.splits['train'].loc[0, 'ImageId'] = None
        with self.assertRaises(ValueError): self.check()
        self.setUp(); self.splits['val'] = self.splits['val'].iloc[0:0]
        with self.assertRaises(ValueError): self.check()

    def test_label_and_file(self):
        self.splits['train'].loc[0, 'positive'] = 'False'
        with self.assertRaises(ValueError): self.check()
        self.setUp(); del self.paths['a']
        with self.assertRaises(ValueError): self.check()


if __name__ == '__main__': unittest.main()
