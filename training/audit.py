"""Record image hashes and reject exact train/val/test leakage before training."""
import argparse
import hashlib
import json
from pathlib import Path

EXTENSIONS = {'.jpg','.jpeg','.png','.webp'}

def audit(root):
    root=Path(root); seen={}; rows=[]; counts={}
    for split in ('train','val','test'):
        files=sorted(p for p in (root/split).rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS and 'masks' not in p.relative_to(root/split).parts)
        counts[split]=len(files)
        for path in files:
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen and seen[digest][0]!=split:
                raise ValueError(f'Data leakage: {path} duplicates {seen[digest][1]}')
            seen[digest]=(split,str(path))
            rows.append({'path':str(path.relative_to(root)),'sha256':digest,'split':split})
    if not counts['train'] or not counts['val']: raise ValueError('Both train and val need images.')
    return {'counts':counts,'files':rows,'limitation':'Exact byte duplicates only; also review near-duplicates and subject overlap.'}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('root',type=Path); p.add_argument('--output',type=Path,default=Path('manifest.json')); args=p.parse_args()
    report=audit(args.root); args.output.write_text(json.dumps(report,indent=2)); print(json.dumps(report['counts']))
