import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', required=True, type=Path)
    p.add_argument('--data', required=True, type=Path)
    p.add_argument('--split', choices=('val', 'test'), default='val')
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--device', default='0')
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--out', type=Path, default=Path('runs/area.json'))
    a = p.parse_args()
    if not a.weights.is_file() or a.batch < 1 or a.imgsz % 32:
        p.error('Use a local checkpoint, a positive batch size and an image size divisible by 32.')
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.models.yolo.detect.predict import DetectionPredictor

    class SquarePredictor(DetectionPredictor):
        def pre_transform(self, images):
            pad = LetterBox(new_shape=(a.imgsz, a.imgsz), auto=False)
            return [pad(image=im) for im in images]

    cfg = check_det_dataset(str(a.data.resolve()), autodownload=False)
    if not cfg.get(a.split):
        p.error(f'No {a.split} split defined')
    dataset = YOLODataset(img_path=cfg[a.split], data=cfg, imgsz=a.imgsz, augment=False,
                          rect=False, batch_size=a.batch, cache=False)
    model = YOLO(str(a.weights))
    if model.names != cfg['names']:
        p.error('Checkpoint class order/names must match the data configuration.')
    images, anns, predictions, paths = [], [], [], []
    for i, label in enumerate(dataset.labels, 1):
        h, w = map(int, label['shape'])
        path = Path(label['im_file']).resolve()
        paths.append(str(path))
        images.append(dict(id=i, width=w, height=h, file_name=path.name))
        if not label['normalized'] or label['bbox_format'] != 'xywh' or label.get('segments'):
            raise ValueError(f'Expected normalized horizontal boxes: {path}')
        for c, (x,y,bw,bh) in zip(label['cls'].flatten(), label['bboxes'].astype(float).tolist()):
            anns.append(dict(image_id=i, id=len(anns)+1, category_id=int(c)+1, iscrowd=0,
                             bbox=[(x-bw/2)*w, (y-bh/2)*h, bw*w, bh*h], area=bw*w*bh*h))
    if not anns or len(set(paths)) != len(paths):
        raise ValueError('Empty annotations or duplicate images')
    for start in range(0, len(paths), a.batch):
        files = paths[start:start+a.batch]
        results = model.predict(files, predictor=SquarePredictor, device=a.device, imgsz=a.imgsz,
                                conf=.001, iou=.70, max_det=300, half=False, verbose=False, save=False)
        if len(results) != len(files):
            raise ValueError('Prediction count mismatch')
        for i,r in enumerate(results, start+1):
            im = images[i-1]
            if str(Path(r.path).resolve()) != paths[i-1] or r.orig_shape != (im['height'], im['width']):
                raise ValueError(f'Prediction and ground truth do not match at {i}')
            for x,y,x2,y2,score,c in r.boxes.data.cpu().tolist():
                predictions.append(dict(image_id=i, category_id=int(c)+1, bbox=[x,y,x2-x,y2-y], score=score))
    gt = COCO()
    gt.dataset = dict(info={}, images=images, annotations=anns,
                      categories=[dict(id=k+1, name=v) for k,v in cfg['names'].items()])
    gt.createIndex()
    if predictions:
        dt = gt.loadRes(predictions)
    else:
        dt = COCO()
        dt.dataset = dict(gt.dataset, annotations=[])
        dt.createIndex()
    ev = COCOeval(gt, dt, 'bbox')
    ev.params.maxDets = [1,10,100]
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    summary = dict(images=len(images), targets=len(anns), split=a.split, imgsz=a.imgsz, maxDets=100)
    for key,value in zip(['AP','AP50','AP75','AP_S','AP_M','AP_L'], ev.stats[:6]):
        summary[key+'_pct'] = None if value < 0 else float(value*100)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(summary, indent=2)+'\n')
    print(summary)


if __name__ == '__main__':
    main()
