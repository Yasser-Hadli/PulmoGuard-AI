"""Exemples locaux, issus exclusivement du train."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from preprocessing import ROOT, index_dicoms
from segmentation_dataset import load_annotations, load_splits
from ml_dataloaders import make_loader


def main():
    paths, annotations, splits = index_dicoms(), load_annotations(), load_splits()
    out = ROOT / 'Dataset' / 'processed'
    out.mkdir(parents=True, exist_ok=True)
    batches = {}
    for task in ('classification', 'segmentation', 'regression'):
        loader = make_loader('train', task, batch_size=4, shuffle=False, paths=paths, annotations=annotations, splits=splits)
        batches[task] = next(iter(loader))
        fig, axes = plt.subplots(1, len(batches[task]['image']), figsize=(12, 3))
        for image, target, ax in zip(batches[task]['image'], batches[task]['target'], axes):
            ax.imshow(image[0], cmap='gray', vmin=0, vmax=1)
            if task == 'segmentation':
                ax.contour(target[0], levels=[.5], colors='red') if target.max() else None
            else:
                ax.set_title(f'{target.item():.2f}')
            ax.axis('off')
        fig.tight_layout(); fig.savefig(out / f'batch_{task}.png', dpi=120); plt.close(fig)
    positive_splits = dict(splits)
    positive_splits['train'] = splits['train'].loc[splits['train'].positive == 'True'].reset_index(drop=True)
    before = next(iter(make_loader('train', 'segmentation', batch_size=1, shuffle=False, seed=42, paths=paths, annotations=annotations, splits=positive_splits)))
    after = next(iter(make_loader('train', 'segmentation', batch_size=1, shuffle=False, seed=42, augment=True, paths=paths, annotations=annotations, splits=positive_splits)))
    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    axes[0].imshow(before['image'][0, 0], cmap='gray', vmin=0, vmax=1); axes[0].set_title('Avant')
    axes[1].imshow(after['image'][0, 0], cmap='gray', vmin=0, vmax=1); axes[1].set_title('Après')
    axes[2].imshow(after['image'][0, 0], cmap='gray', vmin=0, vmax=1)
    mask = after['target'][0, 0]
    if mask.max(): axes[2].contour(mask, levels=[.5], colors='red')
    axes[2].set_title('Masque associé')
    for ax in axes: ax.axis('off')
    fig.tight_layout(); fig.savefig(out / 'augmentation.png', dpi=120); plt.close(fig)
    print('Visualisations enregistrées localement.')


if __name__ == '__main__': main()
