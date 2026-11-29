"""Lecture DICOM et géométrie commune aux images et masques."""
from pathlib import Path
import numpy as np
import pydicom
from pydicom.pixels import apply_modality_lut, apply_voi_lut
from PIL import Image

ROOT = Path(__file__).resolve().parent

def index_dicoms(directory=ROOT / 'Dataset' / 'dicom-images-train'):
    paths = {}
    for path in Path(directory).rglob('*.dcm'):
        if path.stem in paths:
            raise ValueError('Identifiant DICOM dupliqué')
        paths[path.stem] = path
    if not paths:
        raise ValueError('Aucun DICOM trouvé')
    return paths

def normalize(pixels):
    pixels = np.asarray(pixels, dtype=np.float64)
    if pixels.ndim != 2 or not pixels.size or not np.isfinite(pixels).all():
        raise ValueError('Pixels invalides ou non finis')
    lo, hi = pixels.min(), pixels.max()
    if hi == lo:
        return np.zeros(pixels.shape, dtype=np.float32)
    return ((pixels - lo) / (hi - lo)).astype(np.float32)

def read_dicom(path):
    try:
        ds = pydicom.dcmread(path)
        pixels = ds.pixel_array
        if pixels.ndim != 2 or not np.issubdtype(pixels.dtype, np.number) or pixels.shape != (int(ds.Rows), int(ds.Columns)):
            raise ValueError('Dimensions ou type de pixels incorrects')
        photo = str(ds.PhotometricInterpretation)
        if photo not in ('MONOCHROME1', 'MONOCHROME2'):
            raise ValueError('PhotometricInterpretation non prise en charge')
        pixels = apply_voi_lut(apply_modality_lut(pixels, ds), ds)
        result = normalize(pixels)
        if photo == 'MONOCHROME1' and np.ptp(result) > 0:
            result = 1.0 - result
        return result, tuple(result.shape)
    except Exception as exc:
        raise ValueError(f'Lecture DICOM impossible : {type(exc).__name__}: {exc}') from exc

def geometry(shape, size):
    h, w = shape
    th, tw = (size, size) if isinstance(size, int) else size
    if min(h, w, th, tw) <= 0:
        raise ValueError('Dimensions invalides')
    scale = min(th / h, tw / w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    return (nh, nw), ((th - nh) // 2, (tw - nw) // 2), (th, tw)

def resize(array, size=256, mask=False):
    array = np.asarray(array)
    if array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError('Tableau 2D fini requis')
    if mask and not np.isin(array, [0, 1]).all():
        raise ValueError('Masque non binaire')
    (nh, nw), (top, left), (th, tw) = geometry(array.shape, size)
    mode = Image.Resampling.NEAREST if mask else Image.Resampling.BILINEAR
    data = array.astype(np.uint8 if mask else np.float32)
    resized = np.asarray(Image.fromarray(data).resize((nw, nh), mode))
    result = np.zeros((th, tw), dtype=data.dtype)
    result[top:top+nh, left:left+nw] = resized
    return result
