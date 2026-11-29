"""Contrôles intégrés et visualisations locales sans identifiants patients."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from preprocessing import ROOT, index_dicoms, read_dicom
from segmentation_dataset import load_annotations, load_splits, SegmentationDataset
from verification_masques import fusionner
from regression_targets import target

def main():
    paths, annotations, splits = index_dicoms(), load_annotations(), load_splits()
    out = ROOT / 'Dataset' / 'processed'
    out.mkdir(parents=True, exist_ok=True)
    selected = {}
    for split, df in splits.items():
        ds = SegmentationDataset(split, paths=paths, annotations=annotations, splits=splits)
        targets = pd.read_csv(out / f'regression_targets_{split}.csv').set_index('ImageId')
        if len(targets) != len(df) or targets.index.has_duplicates or set(targets.index) != set(df.ImageId):
            raise ValueError('Cibles et partition différentes')
        for i, row in df.iterrows():
            a = annotations[row.ImageId]
            category = 'multiple' if sum(x != '-1' for x in a) > 1 else ('positive' if row.positive == 'True' else 'negative')
            if category not in selected:
                selected[category] = (ds, i, targets)
    stats = []
    for category, (ds, i, targets) in selected.items():
        sample = ds[i]
        image, shape = read_dicom(paths[sample['ImageId']])
        mask = fusionner(annotations[sample['ImageId']], shape)
        expected = target(annotations[sample['ImageId']], shape)
        row = targets.loc[sample['ImageId']]
        if int(row.mask_pixels) != expected['mask_pixels'] or int(row.total_pixels) != expected['total_pixels'] or not np.isclose(row.surface_pct, expected['surface_pct']):
            raise ValueError('Cible incohérente')
        assert sample['image'].shape == sample['mask'].shape == (1, 256, 256)
        assert np.isfinite(sample['image']).all() and np.isin(sample['mask'], [0,1]).all()
        fig, ax = plt.subplots(1, 5, figsize=(16,4))
        ax[0].imshow(image, cmap='gray'); ax[0].set_title('Original normalisé')
        ax[1].imshow(mask, cmap='gray'); ax[1].set_title('Masque original')
        ax[2].imshow(image, cmap='gray'); ax[2].imshow(np.ma.masked_where(mask == 0, mask), cmap='Reds', alpha=.5); ax[2].set_title('Superposition')
        ax[3].imshow(sample['image'][0], cmap='gray', vmin=0, vmax=1); ax[3].set_title('Image 256')
        ax[4].imshow(sample['mask'][0], cmap='gray', vmin=0, vmax=1); ax[4].set_title('Masque 256')
        for a in ax: a.axis('off')
        fig.tight_layout(); fig.savefig(out / f'exemple_{category}.png', dpi=120); plt.close(fig)
        stats.append((category, shape, float(image.min()), float(image.max()), float(image.mean()), int(mask.sum())))
    if len(selected) != 3:
        raise ValueError('Trois types d’exemples non trouvés')
    for item in stats: print(item)
    print('Validation intégrée : 3 exemples cohérents ; validation médicale spécialisée nécessaire.')

if __name__ == '__main__': main()
