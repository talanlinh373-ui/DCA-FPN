import argparse
import csv
import gc
import json
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', default=ROOT)
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--dcafpn', required=True)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=8, help='Throughput batch; latency always uses batch=1')
    parser.add_argument('--warmup', type=int, default=50)
    parser.add_argument('--iterations', type=int, default=200)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--half', action='store_true', help='FP16; default FP32 with TF32 disabled')
    parser.add_argument('--fuse', action='store_true', help='Apply Ultralytics Conv-BN fusion to both models')
    parser.add_argument('--output', default='runs/efficiency')
    args = parser.parse_args()
    if min(args.imgsz, args.batch, args.warmup, args.iterations, args.repeats) < 1:
        parser.error('Sizes, warmup, iterations and repeats must be positive.')
    root = Path(args.project_root).resolve()
    if not (root / 'ultralytics').is_dir():
        parser.error('project-root must contain your custom ultralytics package.')
    sys.path.insert(0, str(root))
    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops
    if not torch.cuda.is_available():
        raise RuntimeError('This benchmark requires a CUDA device.')
    for path in (args.baseline, args.dcafpn):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    torch.cuda.set_device(args.device)
    device = torch.device('cuda', args.device)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output = Path(args.output) / time.strftime('%Y%m%d_%H%M%S')
    output.mkdir(parents=True, exist_ok=False)
    metadata = dict(vars(args))
    metadata.update(gpu=torch.cuda.get_device_name(device), python=platform.python_version(),
                    torch=torch.__version__, cuda=torch.version.cuda,
                    cudnn=torch.backends.cudnn.version(), ultralytics=ultralytics.__version__,
                    ultralytics_path=ultralytics.__file__, precision='FP16' if args.half else 'FP32',
                    timing='synchronized wall clock, model forward only', input='synthetic uniform [0,1] RGB',
                    memory='peak PyTorch allocated bytes / 2**20, includes model, input and output',
                    flops='Ultralytics get_flops on the unfused model',
                    tf32=False, cudnn_benchmark=True)
    (output / 'settings.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    rows = []
    for name, weights in [('Baseline', args.baseline), ('DCA-FPN', args.dcafpn)]:
        print('\nLoading', name, weights, flush=True)
        wrapper = YOLO(weights)
        model = wrapper.model.cpu().float().eval()
        params = sum(p.numel() for p in model.parameters()) / 1e6
        try:
            flops = float(get_flops(model, imgsz=args.imgsz))
            if flops <= 0:
                flops = None
        except Exception as exc:
            print('GFLOPs unavailable:', exc, flush=True)
            flops = None
        if args.fuse:
            model.fuse()
        model.to(device)
        if args.half:
            model.half()
        dtype = torch.float16 if args.half else torch.float32
        for batch in sorted(set([1, args.batch])):
            x = torch.rand(batch, 3, args.imgsz, args.imgsz, device=device, dtype=dtype)
            with torch.inference_mode():
                for _ in range(args.warmup):
                    pred = model(x)
                    del pred
                torch.cuda.synchronize(device)
                for repeat in range(1, args.repeats + 1):
                    gc.collect()
                    torch.cuda.empty_cache()

                    pred = model(x)
                    del pred
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    times = []
                    if batch == 1:
                        for _ in range(args.iterations):
                            torch.cuda.synchronize(device)
                            start = time.perf_counter()
                            pred = model(x)
                            torch.cuda.synchronize(device)
                            times.append((time.perf_counter() - start) * 1000)
                            del pred
                        batch_ms = statistics.mean(times)
                        sd_ms = statistics.stdev(times) if len(times) > 1 else 0
                    else:
                        start = time.perf_counter()
                        for _ in range(args.iterations):
                            pred = model(x)
                            del pred
                        torch.cuda.synchronize(device)
                        batch_ms = (time.perf_counter() - start) * 1000 / args.iterations
                        sd_ms = ''
                    row = dict(model=name, repeat=repeat, batch=batch, imgsz=args.imgsz,
                               precision=metadata['precision'], fused=args.fuse,
                               params_M_unfused=params, GFLOPs_estimate=flops,
                               mean_batch_ms=batch_ms, iteration_sd_ms=sd_ms,
                               single_image_latency_ms=batch_ms if batch == 1 else '',
                               FPS_batch1=1000/batch_ms if batch == 1 else '',
                               throughput_images_s=batch*1000/batch_ms,
                               peak_allocated_MiB=torch.cuda.max_memory_allocated(device)/2**20)
                    rows.append(row)
                    with (output/'results.csv').open('w', newline='', encoding='utf-8-sig') as stream:
                        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                        writer.writeheader()
                        writer.writerows(rows)
                    print(f'{name} batch={batch} repeat={repeat}: {batch_ms:.3f} ms/batch, '
                          f'{row["throughput_images_s"]:.2f} images/s, '
                          f'{row["peak_allocated_MiB"]:.1f} MiB', flush=True)
            del x
        del model, wrapper
        gc.collect()
        torch.cuda.empty_cache()
    print('\nSaved:', output.resolve())
    print('Report batch=1 latency/FPS separately from larger-batch throughput.')
    print('GFLOPs is an estimate; inspect custom-module profiling before publication.')


if __name__ == '__main__':
    main()
