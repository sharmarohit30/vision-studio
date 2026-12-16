# Vision Studio results

[Oxford Pets classifier](oxford-pets-test.json) measured 89.86% top-1 accuracy on 3,669 held-out pet photos. The COCO pilot below evaluates object detection and instance segmentation separately.

## COCO CPU pilot

Both runs used the same split with 128 training, 32 validation, and 128 held-out COCO images. The pretrained and fine-tuned models were scored on the same held-out images. The metric is COCO mAP across IoU thresholds from 0.50 to 0.95.

| Model | Box mAP | Mask mAP | Checkpoint and logs |
|---|---:|---:|---|
| Pretrained Mask R-CNN | 55.00% | 49.35% | [Baseline report](coco-cpu-pilot.json) |
| One epoch at learning rate 0.0001 | 35.63% | 32.73% | [Run and artifacts](https://github.com/sharmarohit30/vision-studio/actions/runs/49751151824) |
| One epoch at learning rate 0.000001 | 46.36% | 41.67% | [Run and artifacts](https://github.com/sharmarohit30/vision-studio/actions/runs/49758719884) |

The [machine-readable report](coco-cpu-pilot.json) records exact metrics, settings, validation loss, dataset and checkpoint hashes, and artifact links. Actions artifacts were configured for seven-day retention. Raw images and weights are tracked through their source and artifact links.

The pretrained baseline scored highest on this sample. The [90,000-image notebook](../notebooks/train_general_vision.ipynb) is configured with separate 5,000-image validation and test splits. The large run is pending.
