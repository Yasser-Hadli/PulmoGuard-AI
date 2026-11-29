"""Calcul des surfaces sur les masques de référence à la résolution DICOM."""
import json
import numpy as np
import pandas as pd
import pydicom
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from preprocessing import ROOT, index_dicoms
from segmentation_dataset import load_annotations, load_splits
from verification_masques import fusionner

def target(annotations, shape):
    if len(shape) != 2 or min(shape) <= 0:
        raise ValueError('Dimensions invalides')
    mask = fusionner(annotations, shape)
    count = int(mask.sum())
    positive = any(rle != '-1' for rle in annotations)
    if positive != bool(count):
        raise ValueError('Masque vide contradictoire')
    return {'positive': positive, 'mask_pixels': count, 'total_pixels': mask.size,
            'surface_pct': 100.0 * count / mask.size}

def main():
    paths, annotations, splits = index_dicoms(), load_annotations(), load_splits()
    all_ids = set().union(*(set(df.ImageId) for df in splits.values()))
    if all_ids != set(annotations):
        raise ValueError('Les partitions ne couvrent pas exactement les annotations')
    if not all_ids.issubset(paths):
        raise ValueError('DICOM manquants')
    out = ROOT / 'Dataset' / 'processed'
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for name, df in splits.items():
        rows = []
        for index, row in enumerate(df.itertuples(index=False), start=1):
            ds = pydicom.dcmread(paths[row.ImageId], stop_before_pixels=True)
            shape = (int(ds.Rows), int(ds.Columns))
            values = target(annotations[row.ImageId], shape)
            if values['positive'] != (row.positive == 'True'):
                raise ValueError('Étiquette de partition incohérente')
            rows.append({'ImageId': row.ImageId, **values})
            if index % 500 == 0:
                print(f'{name}: {index}/{len(df)} images traitées', flush=True)
        result = pd.DataFrame(rows)
        if len(result) != len(df) or result.ImageId.duplicated().any():
            raise ValueError('Perte ou duplication de lignes')
        result.to_csv(out / f'regression_targets_{name}.csv', index=False)
        results.append(result)
        print(f'{name}: {len(result)} images')
    df = pd.concat(results, ignore_index=True)
    positives = df.loc[df.positive, 'surface_pct']
    stats = {'images': len(df), 'positives': len(positives), 'negatives': int((~df.positive).sum()),
             'minimum_pct': float(df.surface_pct.min()), 'maximum_pct': float(df.surface_pct.max()),
             'moyenne_positives_pct': float(positives.mean()), 'mediane_positives_pct': float(positives.median()),
             'surfaces_zero': int((df.surface_pct == 0).sum()),
             'quantiles_positives_pct': {str(k): float(v) for k, v in positives.quantile([0,.25,.5,.75,1]).items()},
             'multi_annotations_positives': sum(sum(x != '-1' for x in a) > 1 for a in annotations.values())}
    (out / 'regression_stats.json').write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding='utf-8')
    fig, ax = plt.subplots(); ax.hist(positives, bins=40); ax.set(xlabel='Surface annotée (% de l’image)', ylabel='Images', title='Surfaces positives'); fig.tight_layout(); fig.savefig(out / 'surfaces_positives.png', dpi=150); plt.close(fig)
    print(json.dumps(stats, indent=2, ensure_ascii=False))

if __name__ == '__main__':
    main()
