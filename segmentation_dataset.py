"""Dataset paresseux de segmentation basé sur les partitions du Sprint 1."""
from pathlib import Path
import numpy as np
import pandas as pd
from preprocessing import ROOT, index_dicoms, read_dicom, resize
from verification_masques import fusionner

def load_annotations(path=ROOT / 'Dataset' / 'train-rle.csv'):
    df = pd.read_csv(path, dtype=str)
    df.columns = df.columns.str.strip()
    if not {'ImageId', 'EncodedPixels'}.issubset(df.columns):
        raise ValueError('Colonnes annotations manquantes')
    for col in ('ImageId', 'EncodedPixels'):
        df[col] = df[col].str.strip()
        if df[col].isna().any() or df[col].eq('').any():
            raise ValueError('Annotation ou identifiant manquant')
    groups = df.groupby('ImageId', sort=False)['EncodedPixels'].agg(list).to_dict()
    for annotations in groups.values():
        if '-1' in annotations and any(x != '-1' for x in annotations):
            raise ValueError('Annotations positives et négatives contradictoires')
    return groups

def load_splits(directory=ROOT / 'splits'):
    splits, all_ids = {}, set()
    for name in ('train', 'val', 'test'):
        df = pd.read_csv(Path(directory) / f'{name}.csv', dtype={'ImageId': str, 'positive': str})
        if not {'ImageId', 'positive'}.issubset(df.columns) or df.ImageId.isna().any() or df.ImageId.duplicated().any():
            raise ValueError('Partition invalide')
        if not df.positive.isin(['True', 'False']).all():
            raise ValueError('Étiquette invalide')
        if all_ids.intersection(df.ImageId):
            raise ValueError('Fuite entre partitions')
        all_ids.update(df.ImageId)
        splits[name] = df
    return splits

class SegmentationDataset:
    def __init__(self, split, size=256, paths=None, annotations=None, splits=None):
        self.paths = index_dicoms() if paths is None else paths
        self.annotations = load_annotations() if annotations is None else annotations
        self.splits = load_splits() if splits is None else splits
        self.rows = self.splits[split].reset_index(drop=True)
        self.size = size
        for row in self.rows.itertuples(index=False):
            if row.ImageId not in self.paths or row.ImageId not in self.annotations:
                raise ValueError('DICOM ou annotation manquant')
            positive = any(x != '-1' for x in self.annotations[row.ImageId])
            if positive != (row.positive == 'True'):
                raise ValueError('Étiquette incohérente')
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, index):
        row = self.rows.iloc[index]
        image, shape = read_dicom(self.paths[row.ImageId])
        mask = fusionner(self.annotations[row.ImageId], shape)
        if bool(mask.any()) != (row.positive == 'True'):
            raise ValueError('Masque et étiquette incohérents')
        return {'ImageId': row.ImageId, 'image': resize(image, self.size)[None, ...],
                'mask': resize(mask, self.size, mask=True)[None, ...], 'original_shape': shape}
