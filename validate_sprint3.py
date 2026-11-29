"""Contrôle d'intégration sur un petit batch train sans entraîner de modèle."""
import numpy as np
import torch
from preprocessing import index_dicoms
from segmentation_dataset import load_annotations, load_splits
from regression_targets import target
from ml_dataloaders import make_loader
from validate_splits import validate_tables


def main():
    splits, annotations, paths = load_splits(), load_annotations(), index_dicoms()
    validate_tables(splits, annotations, paths)
    batches = {task: next(iter(make_loader('train', task, batch_size=2, shuffle=False, paths=paths, annotations=annotations, splits=splits))) for task in ('classification', 'segmentation', 'regression')}
    c, s, r = (batches[n] for n in ('classification', 'segmentation', 'regression'))
    assert c['ImageId'] == s['ImageId'] == r['ImageId']
    assert torch.equal(c['image'], s['image']) and torch.equal(c['image'], r['image'])
    assert tuple(s['image'].shape) == tuple(s['target'].shape) == (2, 1, 256, 256)
    assert torch.isfinite(s['image']).all() and torch.all((s['target'] == 0) | (s['target'] == 1))
    for i, image_id in enumerate(c['ImageId']):
        expected = target(annotations[image_id], tuple(s['original_shape'][i].tolist()))
        assert bool(c['target'][i]) == expected['positive']
        assert np.isclose(r['target'][i].item(), expected['surface_pct'], atol=1e-5)
    print('Trois batches cohérents : images, labels, masques et surfaces.')


if __name__ == '__main__': main()
