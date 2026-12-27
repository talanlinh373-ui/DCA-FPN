import argparse
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--source', required=True)
    p.add_argument('--device', default='0')
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--conf', type=float, default=0.25)
    args = p.parse_args()
    if not args.weights.is_file():
        p.error('Missing local checkpoint')
    from ultralytics import YOLO
    for result in YOLO(str(args.weights)).predict(source=args.source, device=args.device,
            imgsz=args.imgsz, conf=args.conf, iou=0.70, max_det=300, stream=True, save=True):
        print(result.path, len(result.boxes))


if __name__ == '__main__':
    main()
