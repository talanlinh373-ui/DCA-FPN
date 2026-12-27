import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path


def ship_id(names):
    pairs = names.items() if isinstance(names, dict) else enumerate(names)
    hits = [int(k) for k, v in pairs if str(v).strip().casefold() == 'ship']
    if len(hits) != 1:
        raise ValueError(f"Expected one Ship class; check class names: {names}")
    return hits[0]


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--dcafpn', required=True)
    parser.add_argument('--data', default='configs/datasets/DIOR.yaml')
    parser.add_argument('--project-root', default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument('--device', default='0')
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--output', default='runs/cross_eval')
    parser.add_argument('--images', required=True, type=Path,
                        help='Dedicated DIOR transfer image directory or Ultralytics list, not the main test split')
    parser.add_argument('--expected-images', type=int, default=4693)
    args = parser.parse_args()
    root = Path(args.project_root).resolve()
    if not (root/'ultralytics').is_dir() or args.batch < 1:
        parser.error('Run from the custom Ultralytics project or set --project-root. batch must be positive.')
    for path in (args.data, args.baseline, args.dcafpn):
        if not Path(path).is_file():
            parser.error(f'File not found: {path}')
    if Path(args.baseline).samefile(args.dcafpn):
        parser.error('Choose two different RS-STOD checkpoints.')
    sys.path.insert(0, str(root))
    import torch
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.models.yolo.detect.predict import DetectionPredictor
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    class SquarePredictor(DetectionPredictor):
        def pre_transform(self, images):
            transform = LetterBox(new_shape=(640, 640), auto=False)
            return [transform(image=image) for image in images]

    import yaml
    cfg = yaml.safe_load(Path(args.data).read_text())
    data = dict(names=dict(enumerate(cfg['names'])) if isinstance(cfg['names'],list) else cfg['names'],
                nc=len(cfg['names']), transfer=str(args.images.resolve()))
    split = 'transfer'
    target = ship_id(data['names'])
    dataset = YOLODataset(img_path=data[split], data=data, imgsz=640, augment=False,
                          rect=False, batch_size=args.batch, cache=False)
    images, annotations, paths = [], [], []
    for idx, label in enumerate(dataset.labels, 1):
        path = str(Path(label['im_file']).resolve())
        h,w = map(int,label['shape'])
        images.append(dict(id=idx,file_name=path,height=h,width=w))
        paths.append(path)
        if not label['normalized'] or label['bbox_format'] != 'xywh' or len(label.get('segments', [])):
            raise ValueError(f'Expected normalized horizontal YOLO boxes: {path}')
        for cls, box in zip(label['cls'].reshape(-1), label['bboxes']):
            if int(cls) != target:
                continue
            x,y,bw,bh = map(float,box)
            annotations.append(dict(id=len(annotations)+1,image_id=idx,category_id=1,
                                    bbox=[(x-bw/2)*w,(y-bh/2)*h,bw*w,bh*h],
                                    area=bw*w*bh*h,iscrowd=0))
    if not annotations or len(set(paths)) != len(paths):
        raise ValueError('No Ship GT or duplicate images. Check DIOR labels and split.')
    if len(paths) != args.expected_images:
        raise ValueError(f'Expected {args.expected_images} transfer images, found {len(paths)}')
    if args.expected_images == 4693 and len(annotations) != 11638:
        raise ValueError(f'Expected 11638 ship boxes, found {len(annotations)}. Check IDs and the split.')
    gt = COCO()
    gt.dataset = dict(info={},images=images,annotations=annotations,categories=[dict(id=1,name='Ship')])
    gt.createIndex()
    parent = Path(args.output).resolve()
    parent.mkdir(parents=True,exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix='RSSTOD_to_DIOR_',dir=parent))
    dump(out/'ship_gt.json',gt.dataset)
    protocol=dict(vars(args), images=str(args.images), split=split, split_path=data[split], target_ship_id=target,
                  imgsz=640,conf=0.001,nms_iou=0.70,all_class_prediction_cap=300,
                  COCO_maxDets=[1,10,100], precision='FP32',source_ship_ids={})
    print(f'{len(paths)} {split} images, {len(annotations)} Ship boxes. Output: {out}',flush=True)
    rows=[]
    for name,weights in [('PAN-FPN',args.baseline),('DCA-FPN',args.dcafpn)]:
        model=YOLO(weights)
        source=ship_id(model.names)
        protocol['source_ship_ids'][name]=source
        print(f'{name}: checkpoint Ship={source}, DIOR Ship={target}',flush=True)
        detections=[]
        records=[]
        for offset in range(0,len(paths),args.batch):
            chunk=paths[offset:offset+args.batch]
            results=model.predict(source=chunk,predictor=SquarePredictor,imgsz=640,
                                  conf=0.001,iou=0.70,max_det=300,half=False,device=args.device,
                                  agnostic_nms=False,augment=False,save=False,verbose=False)
            if len(results)!=len(chunk):
                raise RuntimeError('Unexpected prediction count.')
            for j,result in enumerate(results):
                idx=offset+j+1
                if str(Path(result.path).resolve())!=paths[idx-1] or tuple(result.orig_shape)!=(images[idx-1]['height'],images[idx-1]['width']):
                    raise RuntimeError(f'Image identity or dimensions mismatch for {paths[idx-1]}')
                boxes=result.boxes
                preds=[]
                if boxes is not None:
                    boxes=boxes[boxes.cls==source]
                    for box,score in zip(boxes.xyxy.cpu().tolist(),boxes.conf.cpu().tolist()):
                        x1,y1,x2,y2=box
                        det=dict(image_id=idx,category_id=1,bbox=[x1,y1,x2-x1,y2-y1],score=score)
                        detections.append(det)
                        preds.append(det)
                records.append(dict(image_id=idx,file_name=paths[idx-1],predictions=preds))
            if offset%(args.batch*50)==0:
                print(f'{name}: {offset+len(chunk)}/{len(paths)}',flush=True)
        dump(out/f'{name}_per_image.json',records)
        if detections:
            dt=gt.loadRes(detections)
        else:
            dt=COCO()
            dt.dataset=dict(images=images,categories=gt.dataset['categories'],annotations=[])
            dt.createIndex()
        evaluator=COCOeval(gt,dt,'bbox')
        evaluator.params.maxDets=[1,10,100]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
        rows.append(dict(model=name,split=split,images=len(paths),ship_GT=len(annotations),
                         Ship_AP50_pct=100*evaluator.stats[1],Ship_AP50_95_pct=100*evaluator.stats[0]))
        with (out/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        dump(out/'settings.json',protocol)
        del model, results
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print('Saved:',out/'summary.csv')


if __name__=='__main__':
    main()
