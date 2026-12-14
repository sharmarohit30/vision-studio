"""Prepare Oxford-IIIT Pet breed classification with an official held-out test set."""
import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path
from torchvision.datasets import OxfordIIITPet
from training.audit import audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('data/pets'))
    p.add_argument('--cache', type=Path, default=Path('data/downloads'))
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    if args.output.exists():
        p.error('Output already exists. Use a fresh directory to avoid mixing dataset versions.')
    # Torchvision verifies the published archive checksums during download.
    OxfordIIITPet(args.cache, split='trainval', download=True)
    OxfordIIITPet(args.cache, split='test', download=True)
    source = args.cache / 'oxford-iiit-pet'
    groups = defaultdict(list)
    for line in (source/'annotations/trainval.txt').read_text().splitlines():
        if line and not line.startswith('#'):
            name = line.split()[0]
            groups[name.rsplit('_', 1)[0].lower()].append(name)
    rng = random.Random(args.seed)
    assignments = []
    for breed, names in sorted(groups.items()):
        rng.shuffle(names)
        nval = max(1, round(len(names)*0.2))
        assignments.extend((name, breed, 'val' if i < nval else 'train') for i, name in enumerate(names))
    for line in (source/'annotations/test.txt').read_text().splitlines():
        if line and not line.startswith('#'):
            name = line.split()[0]
            assignments.append((name, name.rsplit('_', 1)[0].lower(), 'test'))
    for name, breed, split in assignments:
        dest = args.output / split / breed / f'{name}.jpg'
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source/'images'/f'{name}.jpg', dest)
    manifest = audit(args.output)
    manifest.update(dataset='Oxford-IIIT Pet', source='https://www.robots.ox.ac.uk/~vgg/data/pets/',
                    seed=args.seed, split_policy='Official test; seeded stratified 80/20 trainval')
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest['counts']))

if __name__ == '__main__':
    main()
