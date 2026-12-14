# Data and training plan

## Baseline before scaling

First run inference and evaluate the pretrained baseline. Choose a target domain (general objects, products, people, pets, etc.). Collect representative, licensed images and annotations. Keep all images from the same person, video, object or session in a single split, and inspect near-duplicates. Run the exact byte-hash audit; it cannot detect resized duplicates.

## Dataset layouts

Classification: `data/name/{train,val,test}/{class_name}/*.jpg`. Classes must match between splits. The loader streams files from disk and trains EfficientNet-B0 with augmentation. Start with the relevant domain, then expand systematically. ImageNet access/licensing must be arranged through its official source; no automatic redistribution is included.

Segmentation: `data/name/{train,val,test}/images/*.jpg` and matching `masks/{same_stem}.png`. Use indexed masks in the PASCAL VOC taxonomy: background=0, foreground=1..20, ignored pixels=255. Ignored pixels remain ignored in loss and mIoU. RGB colored masks need conversion to indexed masks before use. Oxford Pets uses another taxonomy and must be explicitly remapped or use a different head; do not feed its trimaps directly to this VOC model.

Detection: `data/name/{train,val,test}/images/` and `annotations.json` in each split. Use standard COCO instance annotations with category IDs, boxes and segmentation masks. This model is Mask R-CNN; boxes alone are insufficient for its training loss. Start with COCO train2017/val2017 if general object detection is the goal. Store data outside Git and preserve dataset terms. Adding custom detection categories requires adapting both heads and metadata; the current loader deliberately rejects incompatible labels.

## Commands

```bash
python -m training.audit data/voc --output data/voc_manifest.json
python -m training.train --task segment --data data/voc --batch-size 4 --epochs 30 --output runs/segmentation
python -m training.train --task detect --data data/coco --batch-size 2 --epochs 20 --output runs/detection
python -m training.train --task classify --data data/classification --batch-size 32 --epochs 30 --output runs/classification
```

Resume the same run with `--resume runs/detection/last.pth`. Keep the original task, dataset, seed and epoch schedule when resuming. Lower batch size for GPU memory errors (segmentation minimum 2). Runs save config, metric history, last optimizer/scheduler state and best inference weights. A seed is recorded; resumed random-number sequences and hardware-specific kernels are not guaranteed bit-for-bit reproducible.

## Evaluation and promotion

Validation chooses the checkpoint: top-1 accuracy for classification, mean IoU over present classes for semantic segmentation, COCO box mAP@[.50:.95] for detection. Never compare these as if they were the same metric. Inspect per-class and small-object failures. Run the chosen checkpoint on an untouched test set before publishing a score; validation scores are not final test scores. Use the independent holdout command after choosing the best checkpoint:

```bash
python -m training.evaluate --task classify --data data/classification --checkpoint runs/classification/best.pth --output runs/classification/test-report.json
```

Use `--task detect` or `--task segment` for those datasets. Reports include the checkpoint hash, dataset-manifest hash, sample count and measured metric. Exact cross-split duplicates are rejected before evaluation. Classification folder names must match the checkpoint labels in the same order. Omitting the checkpoint measures the pretrained baseline, provided the dataset uses its exact taxonomy.

Record dataset version/license, split counts and hashes, model weights, image size, hardware, run configuration and checkpoint hash. Compare baseline and fine-tuned models on identical examples. Promote only after real improvements and regression checks. No large dataset has been downloaded and no training job has run as part of this initial implementation.

## GPU scale

Begin with a small real-data smoke run and one GPU. Measure throughput and memory before estimating a full run. This initial trainer supports single-device training and disk-based datasets, not distributed multi-node training. Multi-GPU, mixed precision, experiment tracking and domain-specific annotation tools are subsequent milestones.
