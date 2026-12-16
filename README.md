---
title: Vision Studio
emoji: ◈
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
---
# Vision Studio

[Launch Vision Studio](https://sharmarohit30.github.io/vision-studio/) · [Browser tests and screenshots](https://github.com/sharmarohit30/vision-studio/actions/runs/49742926693)

Upload a photo to classify it, locate objects or isolate a subject for background editing. The first run downloads model weights. Try a street photo in detection mode to see separate predictions for people and vehicles.

## What the browser tests cover

| Input | Check |
| --- | --- |
| Dog photo | Classification, detection and segmentation each produce a visible result and predictions. |
| [Street photo](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/assets/bus.jpg) | The detector must identify both a bus and a person. |

The [browser workflow](https://github.com/sharmarohit30/vision-studio/actions/workflows/browser.yml) saves screenshots and the street predictions in the `browser-results` artifact. These checks catch regressions on two examples. They do not estimate detection accuracy across a dataset.

**Status:** source is public. API/dataset checks and a real pretrained-model smoke test passed in GitHub Actions on 14 December 2026. [View the real-model run](https://github.com/sharmarohit30/vision-studio/actions/runs/49248727853). The API uses pretrained weights by default.

**Pet breed classification**

A fine-tuned classifier achieved **89.86% top-1 accuracy** on 3,669 Oxford-IIIT Pet test images. This score applies only to that checkpoint and dataset. It does not measure general image classification, detection, segmentation or the live demo. The data audit checked exact duplicates only. [View the test report](results/oxford-pets-test.json).

## Features

- EfficientNet-B0 classification with top-five ImageNet predictions.
- Mask R-CNN ResNet50 FPN V2 object detection, labels, boxes and adjustable threshold.
- DeepLabV3 ResNet101 semantic segmentation with people, pets, animals and vehicle presets.
- Transparent PNG, background blur, solid color and uploaded background replacement.
- Download result images, masks and JSON metadata; responsive web interface.
- Explicit dataset splits, exact duplicate auditing, fine-tuning, validation and checkpoints.

This is a separately structured web version of the supplied Colab project. The original notebook remains untouched. Colab webcam, batch ZIP, optional SAM and TensorFlow U-Net demonstrations are not ported into this first web release.

## Run locally

Use Python 3.11. From this directory:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 7860
```

Open http://localhost:7860. Models download from PyTorch on first use; allow startup time and several hundred MB of storage. CPU inference can be slow. The server supports CUDA when an appropriate PyTorch build and GPU are installed; the Docker image uses CPU wheels. Images are processed at a maximum 1024-pixel long edge. Boxes refer to that resized image. DeepLab only supports its 20 foreground categories, not arbitrary objects.

## Training

[Open the pet-breed training notebook in Colab](https://colab.research.google.com/github/sharmarohit30/vision-studio/blob/main/notebooks/train_pets.ipynb). It prepares a real 37-class dataset, fine-tunes the classifier, and writes an independent test report. A GPU runtime is needed to repeat training.

See [TRAINING.md](TRAINING.md). Choose a task, use labeled data with separate train/val/test splits, audit it, then train on a GPU. No synthetic fallback is used. Larger datasets alone do not guarantee improved accuracy.

```bash
pip install pycocotools
python -m training.audit data/my_dataset --output data/manifest.json
python -m training.train --task classify --data data/my_dataset --epochs 20 --batch-size 32 --output runs/classifier
```

To serve the selected model, set `CLASSIFIER_CHECKPOINT`, `DETECTOR_CHECKPOINT` or `SEGMENTER_CHECKPOINT` to the corresponding `best.pth` path before starting the app. Only use trusted checkpoints. Detection/segmentation preserve COCO/VOC label spaces; classification supports new class folders.

## Test

```bash
pip install httpx
python -m unittest discover -s tests -v
```

API tests stub the inference engine. They test routing, validation, overload responses and error propagation; they are not evidence of model accuracy or successful model downloads. A deployment must additionally exercise real JPG/PNG images through every task and run held-out evaluation.

## Deploy

See [DEPLOY.md](DEPLOY.md). GitHub stores source code. A Python-capable service runs the models; GitHub Pages alone cannot run this backend.

## Real inference verification

Run `python -m scripts.smoke_models` after installing dependencies and `httpx`. The Real model smoke tests workflow downloads official pretrained weights and exercises all three API tasks on a sample dog photo. This verifies execution, not dataset accuracy.

## Model and dataset references

- [Torchvision models and weight documentation](https://docs.pytorch.org/vision/stable/models.html)
- [COCO dataset](https://cocodataset.org/)
- [PASCAL VOC](http://host.robots.ox.ac.uk/pascal/VOC/)
- [ImageNet](https://www.image-net.org/)
- [Hugging Face Docker Spaces](https://huggingface.co/docs/hub/en/spaces-sdks-docker)

Upstream models and datasets retain their own terms. Do not commit datasets, private images, access tokens or model binaries. This repository does not redistribute the uploaded source notebook or third-party datasets.
