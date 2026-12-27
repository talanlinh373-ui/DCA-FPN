import argparse
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=ROOT/'configs/training/VisDrone2019_DCA-FPN.yaml')
    p.add_argument('--data', type=Path)
    p.add_argument('--device')
    for key in ['epochs', 'seed', 'batch', 'workers', 'imgsz']:
        p.add_argument('--'+key, type=int)
    p.add_argument('--smoke', action='store_true', help='Run a synthetic CPU forward and backward pass only')
    args = p.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    model = ROOT / cfg.pop('model')
    data = (args.data or ROOT/cfg['data']).resolve()
    cfg['data'] = str(data)
    for key in ('device', 'epochs', 'batch', 'seed', 'workers', 'imgsz'):
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value
    cfg['name'] += f"_seed{cfg['seed']}"
    from ultralytics import YOLO
    if args.smoke:
        import torch
        from ultralytics.nn.tasks import DetectionModel
        torch.set_num_threads(2)
        nc = len(yaml.safe_load(data.read_text())['names'])
        net = DetectionModel(str(model), nc=nc, verbose=False)
        z = torch.rand(2, 3, 128, 128)
        feats = net.train()(z)
        assert [t.shape[-1] for t in feats] == [16, 8, 4]
        sum(t.square().mean() for t in feats).backward()
        assert all(t.grad is not None and torch.isfinite(t.grad).all()
                   for t in net.parameters() if t.requires_grad)
        with torch.no_grad():
            y = net.eval()(z[:1])[0]
            assert y.shape == (1, nc+4, 336) and torch.isfinite(y).all()
        print('PASS', model.name, nc, 'classes,', sum(t.numel() for t in net.parameters()), 'parameters')
        net.info()
        return
    YOLO(str(model), task='detect').train(**cfg)


if __name__ == '__main__':
    main()
