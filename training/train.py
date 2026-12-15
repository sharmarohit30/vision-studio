"""Fine-tune baseline models on explicit train/val splits. Never fabricate data."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, models, transforms as T
from torchvision.transforms import functional as F

class SegmentationData(Dataset):
    def __init__(self, root, split, augment=False):
        self.root = Path(root)/split
        self.files = sorted((self.root/'images').glob('*'))
        self.files = [p for p in self.files if p.suffix.lower() in {'.jpg','.jpeg','.png','.webp'}]
        self.augment = augment
        if not self.files:
            raise ValueError(f'No images in {self.root}/images')
    def __len__(self): return len(self.files)
    def __getitem__(self, i):
        path = self.files[i]
        image = Image.open(path).convert('RGB')
        mask = Image.open(self.root/'masks'/f'{path.stem}.png')
        image = F.resize(image, [384,384])
        mask = F.resize(mask, [384,384], interpolation=T.InterpolationMode.NEAREST)
        if self.augment and random.random() < .5:
            image, mask = F.hflip(image), F.hflip(mask)
        target = torch.tensor(np.array(mask), dtype=torch.long)
        if target.ndim != 2 or not torch.all(((target >= 0) & (target <= 20)) | (target == 255)):
            raise ValueError('Masks must be indexed PNGs: VOC classes 0..20, ignore=255.')
        return F.normalize(F.to_tensor(image), [.485,.456,.406], [.229,.224,.225]), target

class DetectionData(Dataset):
    def __init__(self, root, split):
        from pycocotools.coco import COCO
        self.root = Path(root)/split/'images'
        self.coco = COCO(str(Path(root)/split/'annotations.json'))
        self.ids = sorted(self.coco.imgs)
        labels = models.detection.MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT.meta['categories']
        for category in self.coco.cats.values():
            cid = category['id']
            if cid <= 0 or cid >= len(labels) or labels[cid] != category['name'] or labels[cid] == 'N/A':
                raise ValueError('Detection requires standard COCO category IDs and names.')
        if not self.ids: raise ValueError('COCO annotation set is empty.')
    def __len__(self): return len(self.ids)
    def __getitem__(self, i):
        iid = self.ids[i]
        meta = self.coco.imgs[iid]
        path = (self.root/meta['file_name']).resolve()
        if self.root.resolve() not in path.parents:
            raise ValueError('Image path leaves the dataset directory.')
        image = Image.open(path).convert('RGB')
        boxes, labels, masks, area, crowd = [], [], [], [], []
        for a in self.coco.loadAnns(self.coco.getAnnIds(imgIds=[iid])):
            x,y,w,h = a['bbox']
            if w <= 0 or h <= 0: continue
            if 'segmentation' not in a: raise ValueError('Mask R-CNN training requires instance masks, not only boxes.')
            boxes.append([x,y,x+w,y+h]); labels.append(a['category_id'])
            masks.append(self.coco.annToMask(a)); area.append(a['area']); crowd.append(a.get('iscrowd',0))
        target = {'boxes': torch.tensor(boxes,dtype=torch.float32).reshape(-1,4),
                  'labels': torch.tensor(labels,dtype=torch.int64), 'image_id': torch.tensor(iid),
                  'masks': torch.tensor(np.stack(masks) if masks else np.zeros((0,image.height,image.width)),dtype=torch.uint8),
                  'area': torch.tensor(area,dtype=torch.float32), 'iscrowd': torch.tensor(crowd,dtype=torch.int64)}
        return F.to_tensor(image), target

def collate(batch): return tuple(zip(*batch))

def build(task, root):
    if task == 'classify':
        weights = models.EfficientNet_B0_Weights.DEFAULT
        train = datasets.ImageFolder(Path(root)/'train', T.Compose([T.RandomResizedCrop(224),T.RandomHorizontalFlip(),T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])]))
        val = datasets.ImageFolder(Path(root)/'val', weights.transforms())
        if train.class_to_idx != val.class_to_idx: raise ValueError('Train/val class folders must match.')
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features,len(train.classes))
        return model, train, val, train.classes
    if task == 'segment':
        weights = models.segmentation.DeepLabV3_ResNet101_Weights.DEFAULT
        return models.segmentation.deeplabv3_resnet101(weights=weights), SegmentationData(root,'train',True), SegmentationData(root,'val'), weights.meta['categories']
    weights = models.detection.MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    return models.detection.maskrcnn_resnet50_fpn_v2(weights=weights), DetectionData(root,'train'), DetectionData(root,'val'), weights.meta['categories']

@torch.inference_mode()
def evaluate(model, loader, task, device, nclasses):
    model.eval()
    confusion = torch.zeros((nclasses,nclasses),dtype=torch.int64)
    records = []
    mask_records = []
    if task == "detect":
        from pycocotools import mask as coco_mask
    count = correct = 0
    for images, targets in loader:
        if task == 'detect':
            predictions = model([x.to(device) for x in images])
            for p,t in zip(predictions,targets):
                for box, score, label, mask in zip(p['boxes'].cpu(), p['scores'].cpu(),
                                                   p['labels'].cpu(), p['masks'].cpu()):
                    x1,y1,x2,y2 = box.tolist()
                    identity = {'image_id': int(t['image_id']), 'category_id': int(label), 'score': float(score)}
                    records.append({**identity, 'bbox': [x1, y1, x2-x1, y2-y1]})
                    encoded_mask = coco_mask.encode(np.asfortranarray(mask[0].numpy() >= 0.5, dtype=np.uint8))
                    encoded_mask['counts'] = encoded_mask['counts'].decode('ascii')
                    mask_records.append({**identity, 'segmentation': encoded_mask})
        else:
            outputs = model(images.to(device))
            if task == 'classify':
                pred = outputs.argmax(1).cpu()
                correct += int((pred==targets).sum()); count += targets.numel()
            else:
                pred = outputs['out'].argmax(1).cpu()
                valid = targets != 255
                encoded = nclasses*targets[valid]+pred[valid]
                confusion += torch.bincount(encoded,minlength=nclasses*nclasses).reshape(nclasses,nclasses)
    if task == 'classify': return {'top1_accuracy':correct/count}
    if task == 'segment':
        intersection = confusion.diag().float()
        union = confusion.sum(0)+confusion.sum(1)-intersection
        valid = union>0
        if not valid.any(): raise ValueError('Validation masks have no labeled pixels.')
        return {'miou':float((intersection[valid]/union[valid]).mean())}
    if not records:
        return {'bbox_map': 0.0, 'mask_map': 0.0}
    from pycocotools.cocoeval import COCOeval
    scores = {}
    for metric, kind, results in [('bbox_map', 'bbox', records), ('mask_map', 'segm', mask_records)]:
        ground_truth = loader.dataset.coco
        evaluator = COCOeval(ground_truth, ground_truth.loadRes(results), kind)
        evaluator.params.imgIds = loader.dataset.ids
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
        scores[metric] = float(evaluator.stats[0])
    return scores

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',choices=['classify','detect','segment'],required=True)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--output',type=Path,default=Path('runs/experiment'))
    p.add_argument('--resume',type=Path)
    args = p.parse_args()
    if args.epochs<1 or args.batch_size<1 or args.lr<=0: p.error('epochs, batch-size and lr must be positive')
    if args.task=='segment' and args.batch_size<2: p.error('DeepLab training requires batch-size >= 2 for BatchNorm')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model,train,val,classes = build(args.task,args.data)
    if len(train)<args.batch_size: raise ValueError('Training set is smaller than a batch.')
    model.to(device)
    train_loader = DataLoader(train,batch_size=args.batch_size,shuffle=True,num_workers=args.workers,collate_fn=collate if args.task=='detect' else None,drop_last=args.task=='segment')
    val_loader = DataLoader(val,batch_size=args.batch_size,num_workers=args.workers,collate_fn=collate if args.task=='detect' else None)
    optimizer = torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs)
    start, best, history = 0,-1,[]
    if args.resume:
        saved = torch.load(args.resume,map_location='cpu',weights_only=True)
        if saved['task']!=args.task or saved['classes']!=classes: raise ValueError('Resume task or labels mismatch.')
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer']); scheduler.load_state_dict(saved['scheduler'])
        start,best,history = saved['epoch']+1,saved['best'],saved['history']
    args.output.mkdir(parents=True,exist_ok=True)
    config = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    (args.output/'config.json').write_text(json.dumps(config,indent=2))
    for epoch in range(start,args.epochs):
        model.train(); loss_total=0
        for images,targets in train_loader:
            optimizer.zero_grad(set_to_none=True)
            if args.task=='detect':
                losses=model([x.to(device) for x in images],[{k:v.to(device) for k,v in t.items()} for t in targets]); loss=sum(losses.values())
            else:
                output=model(images.to(device)); targets=targets.to(device)
                if args.task=='segment':
                    loss=torch.nn.functional.cross_entropy(output['out'],targets,ignore_index=255)
                    if 'aux' in output: loss=loss+.4*torch.nn.functional.cross_entropy(output['aux'],targets,ignore_index=255)
                else: loss=torch.nn.functional.cross_entropy(output,targets)
            if not torch.isfinite(loss): raise ValueError('Non-finite loss; inspect labels and learning rate.')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step(); loss_total+=float(loss.detach())
        scheduler.step()
        metrics=evaluate(model,val_loader,args.task,device,len(classes)); score=next(iter(metrics.values()))
        row={'epoch':epoch+1,'train_loss':loss_total/len(train_loader),**metrics}; history.append(row); print(json.dumps(row),flush=True)
        improved=score>best; best=max(best,score)
        checkpoint={'model':model.state_dict(),'classes':classes,'task':args.task,'epoch':epoch,'best':best,'history':history,'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict()}
        torch.save(checkpoint,args.output/'last.pth')
        if improved: torch.save({'model':model.state_dict(),'classes':classes,'task':args.task,'metrics':metrics},args.output/'best.pth')
        (args.output/'metrics.json').write_text(json.dumps(history,indent=2))

if __name__=='__main__': main()
