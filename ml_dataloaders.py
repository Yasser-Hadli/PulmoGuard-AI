"""Chargement à la demande ; augmentation limitée à l'intensité du train."""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from preprocessing import ROOT, index_dicoms
from segmentation_dataset import SegmentationDataset, load_annotations, load_splits


class PulmoDataset(Dataset):
    def __init__(self, split, task, size=256, augment=False, paths=None, annotations=None, splits=None):
        if task not in ('classification', 'segmentation', 'regression'):
            raise ValueError('Tâche inconnue')
        if augment and split != 'train':
            raise ValueError('Augmentation réservée au train')
        self.base = SegmentationDataset(split, size, paths, annotations, splits)
        self.task, self.augment = task, augment
        self.targets = None
        if task == 'regression':
            df = pd.read_csv(ROOT / 'Dataset' / 'processed' / f'regression_targets_{split}.csv', dtype={'ImageId': str})
            if df.ImageId.duplicated().any() or set(df.ImageId) != set(self.base.rows.ImageId) or df.surface_pct.isna().any() or not df.surface_pct.between(0, 100).all():
                raise ValueError('Cibles de régression invalides')
            self.targets = df.set_index('ImageId').surface_pct.to_dict()

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        try:
            sample = self.base[index]
            image = torch.from_numpy(np.ascontiguousarray(sample['image'])).float()
            mask = torch.from_numpy(np.ascontiguousarray(sample['mask'])).float()
            if self.augment:
                # Gain et décalage modestes ; géométrie et masque inchangés.
                gain = 0.95 + 0.10 * torch.rand(())
                offset = -0.02 + 0.04 * torch.rand(())
                image = (image * gain + offset).clamp(0, 1)
            if self.task == 'classification':
                target = torch.tensor(float(self.base.rows.iloc[index].positive == 'True'), dtype=torch.float32)
            elif self.task == 'segmentation':
                target = mask
            else:
                target = torch.tensor(self.targets[sample['ImageId']], dtype=torch.float32)
            return {'ImageId': sample['ImageId'], 'image': image, 'target': target,
                    'original_shape': torch.tensor(sample['original_shape'], dtype=torch.int64)}
        except Exception as exc:
            raise RuntimeError(f'Impossible de charger l’échantillon d’indice {index}') from exc


def make_loader(split, task, batch_size=2, size=256, shuffle=None, num_workers=0, seed=42, augment=False, paths=None, annotations=None, splits=None):
    dataset = PulmoDataset(split, task, size, augment, paths, annotations, splits)
    if shuffle is None:
        shuffle = split == 'train'
    generator = torch.Generator().manual_seed(seed)
    # Avec num_workers=0, les transformations consomment le générateur global PyTorch.
    torch.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, generator=generator)
