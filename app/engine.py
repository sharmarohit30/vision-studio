"""Pretrained vision inference. Model confidence is not measured accuracy."""
import base64
import io
import os
import threading
from functools import lru_cache

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from torchvision import models

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
LOCK = threading.Lock()
PRESETS = {'all': list(range(1, 21)), 'person': [15], 'pets': [8, 12],
           'animals': [3, 8, 10, 12, 13, 17], 'vehicles': [1, 2, 4, 6, 7, 14, 19]}


def decode_image(data):
    if not data or len(data) > 12 * 1024 * 1024:
        raise ValueError('Choose an image smaller than 12 MB.')
    try:
        image = Image.open(io.BytesIO(data))
        if image.format not in {'JPEG', 'PNG', 'WEBP'}:
            raise ValueError('Use a JPG, PNG, or WebP image.')
        if image.width * image.height > 25_000_000:
            raise ValueError('Image exceeds the 25 megapixel limit.')
        image = ImageOps.exif_transpose(image).convert('RGB')
        image.thumbnail((1024, 1024))
        return image
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError('The uploaded image could not be decoded.') from exc


def encode(image):
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode()


def build_inference_model(task, checkpoint=None):
    """Load a complete trusted checkpoint without any network download."""
    state = torch.load(checkpoint, map_location='cpu', weights_only=True) if checkpoint else None
    if state and state.get('task') != task:
        raise ValueError('Checkpoint task does not match the requested model.')
    if task == 'classify':
        weights = models.EfficientNet_B0_Weights.DEFAULT
        model = models.efficientnet_b0(weights=None if state else weights)
    elif task == 'detect':
        weights = models.detection.MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        model = models.detection.maskrcnn_resnet50_fpn_v2(
            weights=None if state else weights, weights_backbone=None)
    elif task == 'segment':
        weights = models.segmentation.DeepLabV3_ResNet101_Weights.DEFAULT
        model = models.segmentation.deeplabv3_resnet101(
            weights=None if state else weights, weights_backbone=None, aux_loss=True)
    else:
        raise ValueError('Unsupported model task.')
    labels = weights.meta['categories']
    if state:
        saved_labels = state.get('classes')
        if not isinstance(saved_labels, list) or not saved_labels or not all(isinstance(x, str) for x in saved_labels):
            raise ValueError('Checkpoint must contain a nonempty list of class names.')
        if task == 'classify':
            labels = saved_labels
            model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, len(labels))
        elif saved_labels != labels:
            raise ValueError('Checkpoint classes do not match the model taxonomy.')
        model.load_state_dict(state['model'])
    return model.eval(), weights.transforms(), labels, bool(state)


@lru_cache(maxsize=3)
def load_model(task):
    checkpoint = os.getenv({'classify': 'CLASSIFIER_CHECKPOINT', 'detect': 'DETECTOR_CHECKPOINT',
                            'segment': 'SEGMENTER_CHECKPOINT'}[task])
    model, transform, labels, custom = build_inference_model(task, checkpoint)
    return model.to(DEVICE), transform, labels, custom


def composite(image, mask, effect, color, background=None):
    if effect == 'transparent':
        result = image.copy().convert('RGBA')
        result.putalpha(mask)
        return result
    if effect == 'blur':
        bg = image.filter(ImageFilter.GaussianBlur(18))
    elif effect == 'replace':
        if background is None:
            raise ValueError('Upload a replacement background image.')
        bg = ImageOps.fit(background, image.size)
    else:
        bg = Image.new('RGB', image.size, color)
    return Image.composite(image, bg, mask)


@torch.inference_mode()
def predict(image, task, threshold=0.5, preset='all', effect='transparent', color='#ffffff', background=None):
    # Serialize inference to bound memory use on a small hosting instance.
    with LOCK:
        model, transform, labels, custom = load_model(task)
        x = transform(image).to(DEVICE)
        result = {'task': task, 'size': list(image.size), 'custom_checkpoint': custom,
                  'training_status': 'Custom checkpoint' if custom else 'Pretrained baseline; no project fine-tuning yet'}
        if task == 'classify':
            scores, ids = model(x.unsqueeze(0)).softmax(-1)[0].topk(min(5, len(labels)))
            result['predictions'] = [{'label': labels[i], 'confidence': float(s)} for s, i in zip(scores, ids)]
            result['image'] = encode(image)
        elif task == 'detect':
            output = model([x])[0]
            canvas = image.copy()
            draw = ImageDraw.Draw(canvas)
            detections = []
            for box, score, label in zip(output['boxes'], output['scores'], output['labels']):
                if float(score) < threshold:
                    continue
                coords = [round(float(v), 2) for v in box]
                name = labels[int(label)]
                detections.append({'label': name, 'confidence': float(score), 'box': coords})
                draw.rectangle(coords, outline='#39dcab', width=3)
                draw.text((coords[0]+4, max(0, coords[1]-12)), f'{name} {float(score):.0%}', fill='#116044', stroke_width=1, stroke_fill='white')
            result.update(predictions=detections, image=encode(canvas))
        else:
            logits = model(x.unsqueeze(0))['out']
            logits = torch.nn.functional.interpolate(logits, size=(image.height, image.width), mode='bilinear', align_corners=False)
            mask = logits.argmax(1)[0].cpu().numpy()
            alpha = Image.fromarray((np.isin(mask, PRESETS[preset])*255).astype('uint8')).filter(ImageFilter.GaussianBlur(0.8))
            counts = np.bincount(mask.ravel(), minlength=len(labels))
            result['predictions'] = [{'label': labels[i], 'pixel_fraction': int(count)/mask.size} for i, count in enumerate(counts) if count]
            result['mask'] = encode(alpha)
            result['image'] = encode(composite(image, alpha, effect, color, background))
            result['foreground_found'] = bool(np.isin(mask, PRESETS[preset]).any())
        return result
