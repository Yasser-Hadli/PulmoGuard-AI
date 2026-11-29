"""Statistiques descriptives des cibles déjà vérifiées du Sprint 2."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from preprocessing import ROOT, index_dicoms
from segmentation_dataset import load_annotations, load_splits
from validate_splits import validate_tables


def summarize(frame):
    required = {'ImageId', 'positive', 'mask_pixels', 'total_pixels', 'surface_pct'}
    if not required.issubset(frame.columns) or frame[list(required)].isna().any().any() or frame.ImageId.astype(str).str.strip().eq('').any() or frame.ImageId.duplicated().any():
        raise ValueError('Données manquantes ou dupliquées')
    if not frame.positive.isin([True, False]).all():
        raise ValueError('Labels invalides')
    s = pd.to_numeric(frame.surface_pct, errors='coerce')
    if not np.isfinite(s).all() or not s.between(0, 100).all():
        raise ValueError('Surfaces invalides')
    pos = frame.positive.astype(bool)
    if ((s > 0) != pos).any():
        raise ValueError('Surface et label incohérents')
    p = s[pos]
    return {'images': len(frame), 'positive': int(pos.sum()), 'negative': int((~pos).sum()),
            'positive_pct': 100 * float(pos.mean()) if len(frame) else None,
            'negative_positive_ratio': float((~pos).sum()/pos.sum()) if pos.sum() else None,
            'zero': int((s == 0).sum()),
            'all_surface': describe(s), 'positive_surface': describe(p)}


def describe(values):
    if values.empty:
        return None
    return {'min': float(values.min()), 'max': float(values.max()), 'mean': float(values.mean()),
            'median': float(values.median()), 'std_population': float(values.std(ddof=0)),
            'q1': float(values.quantile(.25)), 'q3': float(values.quantile(.75))}


def main():
    out = ROOT / 'Dataset' / 'processed'
    splits, annotations, paths = load_splits(), load_annotations(), index_dicoms()
    targets = {n: pd.read_csv(out / f'regression_targets_{n}.csv', dtype={'ImageId': str}) for n in splits}
    validate_tables(splits, annotations, paths, targets)
    full = pd.concat(targets.values(), ignore_index=True)
    stats = {'global': summarize(full), 'splits': {n: summarize(df) for n, df in targets.items()}}
    (out / 'dataset_statistics.json').write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding='utf-8')
    pd.DataFrame({n: {'images': s['images'], 'positives': s['positive'], 'negatives': s['negative'], 'positives_pct': s['positive_pct']} for n, s in stats['splits'].items()}).T.to_csv(out / 'class_summary.csv')
    fig, ax = plt.subplots(); ax.bar(['Négatives', 'Positives'], [stats['global']['negative'], stats['global']['positive']]); ax.set_ylabel('Images'); fig.tight_layout(); fig.savefig(out / 'classes.png', dpi=140); plt.close(fig)
    fig, ax = plt.subplots(); ax.hist(full.loc[full.positive, 'surface_pct'], bins=40); ax.set(xlabel='Surface annotée (% image)', ylabel='Images'); fig.tight_layout(); fig.savefig(out / 'sprint3_surfaces_positives.png', dpi=140); plt.close(fig)
    fig, ax = plt.subplots(); names = list(targets); ax.bar(names, [stats['splits'][n]['negative'] for n in names], label='Négatives'); ax.bar(names, [stats['splits'][n]['positive'] for n in names], bottom=[stats['splits'][n]['negative'] for n in names], label='Positives'); ax.legend(); ax.set_ylabel('Images'); fig.tight_layout(); fig.savefig(out / 'classes_par_partition.png', dpi=140); plt.close(fig)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
