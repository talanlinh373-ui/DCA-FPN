# DCA-FPN

Detail-preserving and context-adaptive feature pyramid network for remote sensing small-object detection.

[Model configuration](configs/models/dca-fpn.yaml) · [Baseline](configs/models/baseline.yaml) · [Training settings](configs/training) · [Evaluation protocol](supplementary/Training_and_evaluation.txt)

## Model

The neck uses two [DAD](ultralytics/nn/modules/dad.py) downsampling blocks and four fusion nodes. Each node applies [CAFM](ultralytics/nn/modules/cafm.py) to the aligned inputs and [DCRM](ultralytics/nn/modules/dcrm.py) to the fused features. The neck width is 192 channels. Detection strides are 8, 16 and 32.

## Results reported in the paper

Section IV-H reports the following complexity figures for the complete detectors with 20 DIOR classes and 640 × 640 inputs.

| Neck | Parameters (M) | GFLOPs |
| --- | ---: | ---: |
| PAN-FPN | 2.58 | 6.3 |
| DCA-FPN | 4.45 | 14.7 |

The following scores are from the main comparisons and Table VII. All values are percentages.

| Dataset | Neck | mAP50 | mAP50:95 | AP_S |
| --- | --- | ---: | ---: | ---: |
| VisDrone2019 | PAN-FPN | 32.83 | 19.12 | 9.45 |
| VisDrone2019 | DCA-FPN | 35.85 | 20.88 | 10.49 |
| RS-STOD | PAN-FPN | 76.64 | 49.34 | 41.49 |
| RS-STOD | DCA-FPN | 77.49 | 49.99 | 42.67 |
| DIOR | PAN-FPN | 85.83 | 65.06 | 24.27 |
| DIOR | DCA-FPN | 87.04 | 65.81 | 25.38 |

These tables summarize the paper. The 192-channel reference implementation in this repository has different parameter counts and computational costs. Trained checkpoints will be released here upon acceptance. Datasets are distributed by their respective providers.

## Setup

Run from the repository root. Use the bundled Ultralytics 8.3.9 source. The CPU test environment uses Python 3.12, PyTorch 2.5.1 and torchvision 0.20.1.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python train.py --smoke
~~~

For CUDA, install the matching GPU builds of PyTorch and torchvision in place of the CPU wheels. The smoke test uses synthetic inputs for a forward pass, backpropagation and inference.

## Data

~~~text
datasets/
  VisDrone2019/{train,val}/{images,labels}/
  VisDrone2019/val/annotations/
  RS-STOD/{train,val}/{images,labels}/
  DIOR/{train,val,test}/{images,labels}/
  DIOR/transfer/{images,labels}/
~~~

Match image and label filenames by stem. Each label row contains a zero-based class ID followed by normalized center x, center y, width and height. Use an empty label file for a negative image. Class IDs follow the order in [the dataset YAMLs](configs/datasets). Split paths are relative to those YAMLs.

## Training

~~~bash
python train.py --config configs/training/VisDrone2019_baseline.yaml --device 0
python train.py --config configs/training/VisDrone2019_DCA-FPN.yaml --device 0
python train.py --config configs/training/RS-STOD_baseline.yaml --device 0
python train.py --config configs/training/RS-STOD_DCA-FPN.yaml --device 0
python train.py --config configs/training/DIOR_baseline.yaml --device 0
python train.py --config configs/training/DIOR_DCA-FPN.yaml --device 0
~~~

Use --seed to set paired runs to 0, 11, 42, 123 and 3407. Each training run saves checkpoints under runs/train. The examples below use seed 0.

## Validation and prediction

~~~bash
W=runs/train/VisDrone2019_DCA-FPN_seed0/weights/best.pt
B=runs/train/VisDrone2019_baseline_seed0/weights/best.pt
python val.py --weights "$W" --data configs/datasets/VisDrone2019.yaml --device 0
python predict.py --weights "$W" --source datasets/VisDrone2019/val/images --device 0
python val.py --weights runs/train/DIOR_DCA-FPN_seed0/weights/best.pt --data configs/datasets/DIOR.yaml --split test --device 0
~~~

Use --device cpu on machines without CUDA. Select checkpoints on the validation split. Reserve DIOR test for the final within-dataset comparison.

## Evaluation

~~~bash
python evaluation/evaluate_ap.py --weights "$W" --data configs/datasets/VisDrone2019.yaml --device 0 --out runs/vis_area.json
python evaluation/visdrone_conditions.py --baseline "$B" --dcafpn "$W" --split datasets/VisDrone2019/val --device 0
python evaluation/cross_eval_ship.py --baseline runs/train/RS-STOD_baseline_seed0/weights/best.pt --dcafpn runs/train/RS-STOD_DCA-FPN_seed0/weights/best.pt --images datasets/DIOR/transfer/images --device 0
python evaluation/benchmark.py --baseline "$B" --dcafpn "$W" --device 0
~~~

- Area AP uses COCOeval with maxDets 100 and original image coordinates. Undefined metrics are null.
- Occlusion recall uses field 8 of the VisDrone DET annotations. Values 1 and 2 identify partially and heavily occluded targets.
- Ship transfer requires a separate DIOR subset of 4,693 images and 11,638 ship boxes. Supply the subset through --images. The image list is external.
- The CUDA benchmark measures FP32 forward passes with batch 1 for latency, FPS and peak memory, and batch 8 for throughput. It excludes preprocessing and NMS.

## Study records

[VisDrone2019_seeds.csv](supplementary/VisDrone2019_seeds.csv) contains the five paired runs reported in Table XIII. The tests on this package used synthetic images.

## License

[GNU AGPL v3](LICENSE). Based on [Ultralytics 8.3.9](https://pypi.org/project/ultralytics/8.3.9/). Changes dated 2026-12-27 cover DCA-FPN modules, model parsing, CPU thread limits, offline font handling and experiment scripts.
