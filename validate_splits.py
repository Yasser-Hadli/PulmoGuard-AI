"""Contrôle des partitions sans réécriture et sans divulgation des identifiants patients."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
from sklearn.model_selection import train_test_split

from preprocessing import ROOT, index_dicoms
from segmentation_dataset import load_annotations, load_splits


def validate_tables(splits, annotations, paths, targets=None):
    seen = set()
    for name, df in splits.items():
        if not {'ImageId', 'positive'}.issubset(df.columns) or df.empty:
            raise ValueError(f'Partition invalide ou vide : {name}')
        ids = df.ImageId
        if ids.isna().any() or ids.astype(str).str.strip().eq('').any() or ids.duplicated().any():
            raise ValueError(f'Identifiants absents ou dupliqués : {name}')
        if seen.intersection(ids):
            raise ValueError('Chevauchement entre partitions')
        seen.update(ids)
        for row in df.itertuples(index=False):
            if row.ImageId not in annotations or row.ImageId not in paths:
                raise ValueError('Annotation ou fichier DICOM manquant')
            if row.positive not in ('True', 'False') or (row.positive == 'True') != any(a != '-1' for a in annotations[row.ImageId]):
                raise ValueError('Label incohérent')
        if targets is not None:
            t = targets[name]
            cols = {'ImageId', 'positive', 'mask_pixels', 'total_pixels', 'surface_pct'}
            if not cols.issubset(t.columns) or t[list(cols)].isna().any().any() or t.ImageId.duplicated().any() or set(t.ImageId) != set(ids):
                raise ValueError('Cibles invalides ou couverture incorrecte')
            joined = df.merge(t, on='ImageId', suffixes=('_split', '_target'), validate='one_to_one')
            p = joined.positive_target.astype(str)
            if not (p == joined.positive_split).all():
                raise ValueError('Labels des cibles incohérents')
            m, n, s = joined.mask_pixels, joined.total_pixels, joined.surface_pct
            if ((m < 0) | (n <= 0) | (m > n) | ~s.between(0, 100) | ((m > 0) != (p == 'True'))).any() or not np.allclose(s, 100 * m / n):
                raise ValueError('Surfaces incohérentes')
    if seen != set(annotations):
        raise ValueError('Couverture des annotations incorrecte')
    return seen


def reproducible(splits, csv_path=ROOT / 'Dataset' / 'train-rle.csv'):
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    df['positive'] = df.EncodedPixels.fillna('-1').astype(str).str.strip().ne('-1')
    images = df.groupby('ImageId', as_index=False).positive.max()
    train, rest = train_test_split(images, test_size=.30, stratify=images.positive, random_state=42)
    val, test = train_test_split(rest, test_size=.50, stratify=rest.positive, random_state=42)
    return {name: set(frame.ImageId) == set(splits[name].ImageId) for name, frame in [('train', train), ('val', val), ('test', test)]}


def audit_metadata(splits, paths):
    groups = {'PatientID': {}, 'StudyInstanceUID': {}}
    missing = Counter()
    dims = Counter()
    errors = 0
    for name, df in splits.items():
        for i, image_id in enumerate(df.ImageId, 1):
            try:
                ds = pydicom.dcmread(paths[image_id], stop_before_pixels=True, specific_tags=['PatientID', 'StudyInstanceUID', 'Rows', 'Columns'])
                dims[f'{int(ds.Rows)}x{int(ds.Columns)}'] += 1
                for tag in groups:
                    value = str(getattr(ds, tag, '')).strip()
                    if value:
                        groups[tag].setdefault(value, set()).add(name)
                    else:
                        missing[tag] += 1
            except Exception:
                errors += 1
            if i % 1000 == 0:
                print(f'{name}: {i}/{len(df)} en-têtes', flush=True)
    return {'dimensions': dict(dims), 'header_errors': errors,
            'metadata': {tag: {'distinct': len(v), 'missing': missing[tag], 'cross_split': sum(len(s) > 1 for s in v.values())} for tag, v in groups.items()}}


def main():
    splits, annotations, paths = load_splits(), load_annotations(), index_dicoms()
    out = ROOT / 'Dataset' / 'processed'
    targets = {name: pd.read_csv(out / f'regression_targets_{name}.csv', dtype={'ImageId': str}) for name in splits}
    seen = validate_tables(splits, annotations, paths, targets)
    total_pos = sum((df.positive == 'True').sum() for df in splits.values())
    overall = total_pos / len(seen)
    table = {}
    for name, df in splits.items():
        pos = int((df.positive == 'True').sum())
        table[name] = {'images': len(df), 'positive': pos, 'negative': len(df)-pos,
                       'positive_pct': 100*pos/len(df), 'negative_pct': 100*(len(df)-pos)/len(df),
                       'positive_difference_pp': 100*(pos/len(df)-overall)}
    report = {'images': len(seen), 'unannotated_dicoms_excluded': len(set(paths)-set(annotations)),
              'stratification': table, 'reproducible': reproducible(splits), **audit_metadata(splits, paths)}
    out.mkdir(parents=True, exist_ok=True)
    (out / 'split_audit.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if report['header_errors'] or not all(report['reproducible'].values()):
        raise SystemExit('Contrôle incomplet ou partitions non reproductibles')


if __name__ == '__main__':
    main()
