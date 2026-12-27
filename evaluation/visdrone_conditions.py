import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

NAMES = ['pedestrian', 'people', 'bicycle', 'car', 'van', 'truck', 'tricycle',
         'awning-tricycle', 'bus', 'motor']
MODELS = ('baseline', 'dcafpn')


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False), encoding='utf8')


def table(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def quantile_group(values, upper):
    if not values:
        return set(), None
    cutoff = float(np.quantile(list(values.values()), .75 if upper else .25))
    return {k for k, v in values.items() if (v >= cutoff if upper else v <= cutoff)}, cutoff


def ground_truth(split):
    images, annotations, targets, contrasts, counts, texture = [], [], {}, {}, {}, {}
    paths = sorted(p for p in (split/'images').iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png'})
    if not paths:
        raise ValueError('No images found under ' + str(split/'images'))
    for folder in ('annotations', 'labels'):
        if all((split / folder / (path.stem + '.txt')).is_file() for path in paths):
            break
    else:
        raise ValueError(f'No complete annotations/ or labels/ folder for the images in {split}')
    print(f'Using {split / folder} for {len(paths)} images.', flush=True)
    for image_id, path in enumerate(paths, 1):
        with Image.open(path) as im:
            gray = im.convert('L')
        lum = np.asarray(gray)
        w, h = gray.size
        images.append(dict(id=image_id, file_name=path.name, width=w, height=h))
        bg = np.ones((h,w), dtype=bool)
        counts[image_id] = 0
        objects = []
        label = split/folder/(path.stem+'.txt')
        for line in label.read_text(encoding='utf-8-sig').splitlines():
            if not line.strip():
                continue
            if folder == 'labels':
                cls, cx, cy, nw, nh = map(float, line.split())
                if not cls.is_integer() or int(cls) not in range(len(NAMES)):
                    raise ValueError(f'Unexpected YOLO class {cls} in {label}')
                cat = int(cls) + 1
                x, y = (cx - nw / 2) * w, (cy - nh / 2) * h
                bw, bh = nw * w, nh * h
                valid, occ = 1, None
            else:
                vals = [float(v) for v in line.strip().rstrip(',').split(',')]
                x,y,bw,bh,valid,cat,_,occ = vals[:8]
                cat, occ = int(cat), int(occ)
            if cat not in range(12):
                raise ValueError(f'Unexpected category {cat} in {label}')
            x0,y0=max(0,x),max(0,y)
            x1,y1=min(w,x+bw),min(h,y+bh)
            if x1<=x0 or y1<=y0:
                continue
            a,b,c,d = math.floor(x0),math.floor(y0),math.ceil(x1),math.ceil(y1)
            bg[b:d,a:c] = False
            ignore = valid<=0 or cat in (0,11)

            for cls in (range(1,11) if ignore else (cat,)):
                aid = len(annotations)+1
                annotations.append(dict(id=aid,image_id=image_id,category_id=cls,
                                        bbox=[x0,y0,x1-x0,y1-y0],area=(x1-x0)*(y1-y0),
                                        iscrowd=int(ignore)))
                if not ignore:
                    targets[aid] = (image_id, occ)
                    counts[image_id] += 1
                    objects.append((aid,a,b,c,d))
        for aid,a,b,c,d in objects:
            dx,dy=max(1,math.ceil((c-a)*.25)),max(1,math.ceil((d-b)*.25))
            ys,xs=slice(max(0,b-dy),min(h,d+dy)),slice(max(0,a-dx),min(w,c+dx))
            ring=lum[ys,xs][bg[ys,xs]]
            if ring.size:
                contrasts[aid]=abs(float(lum[b:d,a:c].mean())-float(ring.mean()))

        interior=np.asarray(Image.fromarray(bg.astype('uint8')*255).filter(ImageFilter.MinFilter(3)))[1:-1,1:-1]>0
        if interior.any():
            g=lum.astype('float32')
            dx=(g[1:-1,2:]-g[1:-1,:-2])*.5
            dy=(g[2:,1:-1]-g[:-2,1:-1])*.5
            texture[image_id]=float((np.hypot(dx,dy)[interior]>=20).mean())
    dataset=dict(images=images,annotations=annotations,
                 categories=[dict(id=i,name=n) for i,n in enumerate(NAMES,1)],info={})
    return dataset, paths, targets, contrasts, counts, texture, folder


def normalize(name):
    return ''.join(c for c in name.lower() if c.isalnum())


def predict(args, paths, weights):
    sys.path.insert(0,str(args.project_root.resolve()))
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    from ultralytics.models.yolo.detect.predict import DetectionPredictor
    class SquarePredictor(DetectionPredictor):
        def pre_transform(self, images):
            pad = LetterBox(new_shape=(args.imgsz, args.imgsz), auto=False)
            return [pad(image=im) for im in images]
    model=YOLO(str(weights))
    names=model.names
    items=names.items() if isinstance(names,dict) else enumerate(names)
    ids={int(k): [normalize(n) for n in NAMES].index(normalize(v))+1 for k,v in items}
    if len(ids)!=10 or set(ids.values())!=set(range(1,11)):
        raise ValueError(f'Expected ten VisDrone classes; got {names}')
    detections=[]
    for start in range(0,len(paths),args.batch):
        chunk=paths[start:start+args.batch]
        source=str(chunk[0]) if len(chunk)==1 else [str(p) for p in chunk]
        results=model.predict(source,predictor=SquarePredictor,imgsz=args.imgsz,device=args.device,
                              conf=args.conf,iou=args.nms,max_det=args.pred_max,batch=args.batch,
                              augment=False,half=False,rect=False,verbose=False)
        if len(results)!=len(chunk):
            raise RuntimeError('Prediction count does not match the image batch.')
        for j,result in enumerate(results):
            if Path(result.path).resolve()!=chunk[j].resolve():
                raise RuntimeError('Prediction image order mismatch.')
            for x,y,r,b,score,cls in result.boxes.data.cpu().tolist():
                detections.append(dict(image_id=start+j+1,category_id=ids[int(cls)],
                                       bbox=[x,y,r-x,b-y],score=score))
    return detections


def evaluate(gt, predictions, image_ids, limit):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    if predictions:
        dt=gt.loadRes(predictions)
    else:
        dt=COCO()
        dt.dataset=dict(images=gt.dataset['images'],categories=gt.dataset['categories'],annotations=[])
        dt.createIndex()
    ev=COCOeval(gt,dt,'bbox')
    ev.params.imgIds=sorted(image_ids)
    ev.params.maxDets=[1,10,limit]
    ev.evaluate()
    ev.accumulate()
    return ev


def ap(ev, area):
    idx=ev.params.areaRngLbl.index(area)
    values=ev.eval['precision'][:,:,:,idx,-1]
    valid=values[values>=0]
    return float(valid.mean()*100) if valid.size else None


def recovered(ev, cutoff):
    hits=set()
    for item in ev.evalImgs:
        if item is None or item['aRng']!=ev.params.areaRng[0]:
            continue
        row=np.flatnonzero(np.isclose(ev.params.iouThrs,.5)).item()
        keep=(np.asarray(item['dtScores'])>=cutoff) & ~item['dtIgnore'][row]
        hits.update(int(x) for x in item['dtMatches'][row,keep] if x)
    return hits


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',type=Path,default=Path('datasets/VisDrone2019/val'),help='Validation split containing images/ and labels/ or annotations/')
    p.add_argument('--baseline', type=Path, default=None)
    p.add_argument('--dcafpn', type=Path, default=None)
    p.add_argument('--project-root',type=Path,default=Path.cwd())
    p.add_argument('--reuse',type=Path,help='Earlier output directory containing saved predictions')
    p.add_argument('--out',type=Path,default=Path('runs/visdrone_conditions_01'),help='New or empty output directory')
    p.add_argument('--imgsz',type=int,default=640)
    p.add_argument('--batch',type=int,default=1)
    p.add_argument('--device',default='0')
    p.add_argument('--conf',type=float,default=.001)
    p.add_argument('--nms',type=float,default=.70)
    p.add_argument('--pred-max',type=int,default=300)
    p.add_argument('--eval-max',type=int,default=100)
    p.add_argument('--recall-conf',type=float,default=.25)
    args=p.parse_args()
    required_paths = {'VISDRONE_VAL': args.split}
    if not args.reuse:
        required_paths.update(BASELINE_WEIGHTS=args.baseline, DCA_FPN_WEIGHTS=args.dcafpn)
    missing = [name for name, path in required_paths.items() if path is None]
    if missing:
        p.error('Supply both --baseline and --dcafpn or pass --reuse.')
    if args.out.exists() and any(args.out.iterdir()):
        p.error('Choose a new or empty --out directory.')
    if not args.reuse and not all(v and v.is_file() for v in (args.baseline,args.dcafpn)):
        p.error('Supply both checkpoints, or --reuse a previous output.')
    if not args.reuse and args.baseline.samefile(args.dcafpn):
        p.error('Choose different baseline and DCA-FPN checkpoints.')
    from pycocotools.coco import COCO
    data,paths,targets,contrast,counts,texture,folder=ground_truth(args.split)
    if not targets:
        p.error('No valid VisDrone targets found.')
    digest=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
    protocol=dict(imgsz=args.imgsz,conf=args.conf,nms=args.nms,pred_max=args.pred_max,
                  batch=args.batch,device=args.device)
    if args.reuse:
        cached=json.loads((args.reuse/'settings.json').read_text())
        if cached['dataset_digest']!=digest:
            p.error('Prediction cache and validation annotations differ.')
        protocol=cached['prediction']
    if not (10<=args.eval_max<=protocol['pred_max'] and 0<protocol['conf']<=args.recall_conf<=1):
        p.error('Check evaluation cap and score cutoffs against prediction settings.')
    dense,dcut=quantile_group(counts,True)
    low,lcut=quantile_group(contrast,False)
    complex_imgs,tcut=quantile_group(texture,True)
    occluded={aid for aid,(i,occ) in targets.items() if i in dense and occ in (1,2)}
    groups = [('dense_scene', {k for k,(i,_) in targets.items() if i in dense}),
              ('low_contrast', low)]
    if folder == 'annotations':
        groups.append(('dense_occlusion', occluded))
    args.out.mkdir(parents=True, exist_ok=True)
    table(args.out/'images.csv',[dict(image_id=i,file_name=im['file_name'],targets=counts[i],
        dense=int(i in dense),edge_density=texture.get(i),complex_background=int(i in complex_imgs))
        for im in data['images'] for i in [im['id']]])
    table(args.out/'targets.csv',[dict(target_id=k,image_id=i,occlusion=o,contrast=contrast.get(k),
        low_contrast=int(k in low),dense_occlusion=None if o is None else int(k in occluded)) for k,(i,o) in targets.items()])
    gt=COCO()
    gt.dataset=data
    gt.createIndex()
    rows={}
    def add(group,metric,imgs,n,value,model):
        row=rows.setdefault(group,dict(group=group,metric=metric,images=imgs,targets=n))
        row[model]=value
    for model in MODELS:
        name=model+'_predictions.json'
        preds=json.loads((args.reuse/name).read_text()) if args.reuse else predict(args,paths,getattr(args,model))
        save(args.out/name,preds)
        ev=evaluate(gt,preds,counts,args.eval_max)
        for area in ('small','medium','large'):
            lower,upper=ev.params.areaRng[ev.params.areaRngLbl.index(area)]
            subset=[ann['image_id'] for ann in data['annotations'] if not ann['iscrowd'] and lower<=ann['area']<=upper]
            add(area,'AP50:95 (%)',len(set(subset)),len(subset),ap(ev,area),model)
        hits=recovered(ev,args.recall_conf)
        for group,subset in groups:
            add(group,'Recall@IoU0.50 (%)',len({targets[k][0] for k in subset}),len(subset),
                100*len(hits & subset)/len(subset) if subset else None,model)
        value=ap(evaluate(gt,preds,complex_imgs,args.eval_max),'all') if complex_imgs else None
        add('complex_background','AP50:95 (%)',len(complex_imgs),sum(counts[i] for i in complex_imgs),value,model)
    for row in rows.values():
        a,b=(row[k] for k in MODELS)
        row['gain_pp']=None if a is None or b is None else b-a
        for k in (*MODELS,'gain_pp'):
            if row[k] is not None:
                row[k]=round(row[k],4)
    table(args.out/'summary.csv',list(rows.values()))
    weights=cached['weights'] if args.reuse else {k:str(getattr(args,k).resolve()) for k in MODELS}
    save(args.out/'settings.json',dict(annotation_folder=folder,dataset_digest=digest,split=str(args.split.resolve()),
        prediction=protocol,weights=weights,eval_max=args.eval_max,recall_conf=args.recall_conf,
        total_images=len(paths),total_targets=len(targets),contrast_eligible=len(contrast),
        texture_eligible=len(texture),dense_min_count=dcut,low_max_luma_difference=lcut,
        complex_min_edge_density=tcut))
    print('Saved:',(args.out/'summary.csv').resolve())


if __name__=='__main__':
    main()
