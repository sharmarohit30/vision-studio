import tempfile
import unittest
from pathlib import Path
from training.audit import audit

class AuditTests(unittest.TestCase):
    def test_rejects_cross_split_duplicate(self):
        with tempfile.TemporaryDirectory() as d:
            for split in ['train','val']:
                path=Path(d)/split/'cats'; path.mkdir(parents=True); (path/'a.jpg').write_bytes(b'same image')
            with self.assertRaisesRegex(ValueError,'Data leakage'): audit(d)
    def test_manifest_includes_holdout(self):
        with tempfile.TemporaryDirectory() as d:
            for split in ['train','val','test']:
                path=Path(d)/split/'cats'; path.mkdir(parents=True); (path/'a.jpg').write_bytes(split.encode())
            result=audit(d)
            self.assertEqual(result['counts'],{'train':1,'val':1,'test':1})
            self.assertEqual(len(result['files'][0]['sha256']),64)
    def test_requires_validation(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,'Both train and val'): audit(d)
