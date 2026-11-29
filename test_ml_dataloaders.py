import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from ml_dataloaders import make_loader


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.splits = {n: pd.DataFrame({'ImageId': [n], 'positive': ['True']}) for n in ('train', 'val', 'test')}
        self.annotations = {n: ['5 2'] for n in self.splits}
        self.paths = {n: n for n in self.splits}
        self.mock = patch('segmentation_dataset.read_dicom', return_value=(np.arange(16, dtype=np.float32).reshape(4, 4)/15, (4, 4)))
        self.mock.start()
        self.addCleanup(self.mock.stop)

    def loader(self, split='train', task='segmentation', **kwargs):
        return make_loader(split, task, size=4, shuffle=False, paths=self.paths, annotations=self.annotations, splits=self.splits, **kwargs)

    def test_batch_and_binary(self):
        b = next(iter(self.loader()))
        self.assertEqual(tuple(b['image'].shape), (1, 1, 4, 4))
        self.assertEqual(b['image'].dtype, torch.float32)
        self.assertTrue(torch.isfinite(b['image']).all())
        self.assertTrue(set(torch.unique(b['target']).tolist()) <= {0, 1})
        self.assertEqual(b['target'].sum().item(), 2)

    def test_classification(self):
        b = next(iter(self.loader(task='classification')))
        self.assertEqual(b['target'].item(), 1)

    def test_regression(self):
        df = pd.DataFrame({'ImageId': ['train'], 'surface_pct': [12.5]})
        with patch('ml_dataloaders.pd.read_csv', return_value=df):
            b = next(iter(self.loader(task='regression')))
        self.assertEqual(b['target'].item(), 12.5)

    def test_reproducible_and_mask_unchanged(self):
        a = next(iter(self.loader(augment=True, seed=11)))
        b = next(iter(self.loader(augment=True, seed=11)))
        base = next(iter(self.loader()))
        self.assertTrue(torch.equal(a['image'], b['image']))
        self.assertTrue(torch.equal(a['target'], base['target']))

    def test_validation_and_test(self):
        for split in ('val', 'test'):
            a = next(iter(self.loader(split)))
            b = next(iter(self.loader(split)))
            self.assertTrue(torch.equal(a['image'], b['image']))
            with self.assertRaises(ValueError): self.loader(split, augment=True)


if __name__ == '__main__': unittest.main()
