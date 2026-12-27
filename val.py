import argparse
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--split', choices=['val', 'test'], default='val')
    p.add_argument('--device', default='0')
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--batch', type=int, default=8)
    args = p.parse_args()
    if not args.weights.is_file():
        p.error('Missing local checkpoint')
    from ultralytics import YOLO
    metrics = YOLO(str(args.weights)).val(data=str(args.data.resolve()), split=args.split,
            imgsz=args.imgsz, device=args.device, batch=args.batch, workers=0,
            conf=0.001, iou=0.70, max_det=300, plots=False)
    print({key: round(100*v, 4) for key, v in zip(
        ['precision_pct', 'recall_pct', 'mAP50_pct', 'mAP75_pct', 'mAP50_95_pct'],
        [metrics.box.mp, metrics.box.mr, metrics.box.map50, metrics.box.map75, metrics.box.map])})


if __name__ == '__main__':
    main()
