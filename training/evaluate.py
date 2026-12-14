"""Evaluate a selected checkpoint on a separate, untouched test split."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from app.engine import build_inference_model
from training.audit import audit
from training.train import DetectionData, SegmentationData, collate, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True, choices=['classify', 'detect', 'segment'])
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, help='Omit to measure the pretrained baseline.')
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--output', type=Path, default=Path('runs/test-report.json'))
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error('batch-size must be positive and workers nonnegative')
    manifest = audit(args.data)
    if not manifest['counts']['test']:
        parser.error('An untouched test split is required.')
    model, transform, classes, custom = build_inference_model(args.task, args.checkpoint)
    if args.task == 'classify':
        data = datasets.ImageFolder(args.data / 'test', transform)
        if data.classes != classes:
            parser.error('Test class folder names and ordering must match checkpoint classes.')
    elif args.task == 'detect':
        data = DetectionData(args.data, 'test')
    else:
        data = SegmentationData(args.data, 'test')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    loader = DataLoader(data, batch_size=args.batch_size, num_workers=args.workers,
                        collate_fn=collate if args.task == 'detect' else None)
    metrics = evaluate(model.to(device), loader, args.task, device, len(classes))
    checkpoint_hash = None
    if args.checkpoint:
        digest = hashlib.sha256()
        with args.checkpoint.open('rb') as source:
            for block in iter(lambda: source.read(1024 * 1024), b''):
                digest.update(block)
        checkpoint_hash = digest.hexdigest()
    report = {'task': args.task, 'split': 'test', 'samples': len(data), 'metrics': metrics,
              'custom_checkpoint': custom, 'checkpoint_sha256': checkpoint_hash,
              'dataset_manifest_sha256': hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
              'device': str(device), 'torch_version': str(torch.__version__),
              'limitation': manifest['limitation']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
