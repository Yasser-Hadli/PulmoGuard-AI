import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid
from preprocessing import normalize, read_dicom, resize
from regression_targets import target
from segmentation_dataset import load_splits
import pandas as pd

class TestSprint2(unittest.TestCase):
    def test_normalize(self):
        self.assertFalse(normalize(np.ones((3,4))).any())
        a = normalize(np.array([[1,2],[3,4]]))
        self.assertEqual((float(a.min()),float(a.max())), (0,1))
        self.assertTrue(np.isfinite(a).all())
        with self.assertRaises(ValueError): normalize([[float('nan')]])
    def test_geometry(self):
        a = np.zeros((2,4), dtype=np.uint8); a[:,1:3] = 1
        mask = resize(a, (8,8), mask=True)
        image = resize(a.astype(np.float32), (8,8))
        self.assertEqual(mask.shape, (8,8))
        self.assertTrue(set(np.unique(mask)) <= {0,1})
        self.assertFalse(mask[:2].any()); self.assertFalse(image[:2].any())
        np.testing.assert_array_equal(mask, resize(a, (8,8), mask=True))
    def test_dicom(self):
        with TemporaryDirectory() as d:
            path = Path(d)/'sample.dcm'
            meta = FileMetaDataset(); meta.TransferSyntaxUID = ExplicitVRLittleEndian
            meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage; meta.MediaStorageSOPInstanceUID = generate_uid()
            ds = FileDataset(str(path), {}, file_meta=meta, preamble=b'\0'*128)
            ds.Rows=2; ds.Columns=2; ds.SamplesPerPixel=1; ds.PhotometricInterpretation='MONOCHROME1'
            ds.BitsAllocated=16; ds.BitsStored=16; ds.HighBit=15; ds.PixelRepresentation=0
            ds.RescaleSlope=2; ds.RescaleIntercept=-1
            ds.PixelData=np.array([[0,1],[2,3]],dtype='<u2').tobytes(); ds.save_as(path)
            image, shape = read_dicom(path)
            self.assertEqual(shape,(2,2)); self.assertEqual(image[0,0],1); self.assertEqual(image[1,1],0)
            np.testing.assert_array_equal(image, read_dicom(path)[0])
    def test_targets(self):
        self.assertEqual(target(['-1'], (2,2))['surface_pct'],0)
        r = target(['0 2','1 2'], (2,2))
        self.assertEqual(r['mask_pixels'],3); self.assertEqual(r['surface_pct'],75)
        with self.assertRaises(ValueError): target(['0 5'],(2,2))
    def test_split_leak(self):
        with TemporaryDirectory() as d:
            for name in ('train','val','test'):
                pd.DataFrame({'ImageId':['same'], 'positive':['False']}).to_csv(Path(d)/f'{name}.csv',index=False)
            with self.assertRaises(ValueError): load_splits(d)
if __name__ == '__main__': unittest.main()
