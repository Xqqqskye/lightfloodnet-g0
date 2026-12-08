# LightFloodNet-G0

G0 is a lightweight model for segmenting surface water in flood-event Sentinel-1 imagery. It retains the LightFloodNet encoder–decoder and skip connections, uses two max-pooling stages followed by two learned downsampling stages, and replaces the four transposed convolutions with 1×1 projections and DySample. A cross-scale head combines two encoder and two decoder features before prediction.

The project contains one implementation of the G0 training and evaluation workflow. Existing G0 model state dictionaries load with their original parameter names.

| Historical experiment | Trainable parameters | Per-image mean water IoU | Per-image mean water F1 |
| --- | ---: | ---: | ---: |
| Retrained original LightFloodNet | 1,568,879 | 36.24% | 48.23% |
| G0 | 1,155,408 | 39.89% | 52.16% |

The historical runs used the same 111 test images and test-time augmentation. The original-model checkpoint was selected by validation boundary F1, and G0 by validation mean IoU. These results describe the two runs and do not isolate the contribution of any single change.

## Install

Use Python 3.10 or above. For GPU training, install a CUDA-enabled build of PyTorch for your system first.

```bash
python -m pip install .
python -m pip install ".[train]"  # only needed for training
```

The historical run used Python 3.10 and PyTorch 2.1. For PyTorch 2.1, install with `numpy<2` to match its NumPy compatibility.

## Data and training

Download the [Sen1Floods11 hand-labeled data](https://github.com/cloudtostreet/Sen1Floods11). Put `S1Hand/` and `LabelHand/` under `Data/flood_events/HandLabeled/`, or point directly at their common parent. The experiment uses a geographical split with 279 training, 56 validation and 111 test images. Images with no valid labels are excluded from training.

```bash
python -m lightfloodnet_g0 train --data-root Data --output runs/g0 --device cuda
```

Training uses fixed 256×256 crops, a mix of water-centered and random sampling, and focal plus Tversky loss. Defaults are 100 epochs, seed 42, batch size 8 and early-stopping patience 20. Validation mean per-image IoU selects `best_macro_iou.pth`. Test evaluation uses the full image, four-view TTA and a 0.5 threshold. The output directory must be new. On Windows, `--workers 0` avoids copying the training cache into worker processes.

For Slurm, run from the repository root. Use your cluster's account and partition and a Python environment with the training dependencies installed.

```bash
export DATA_ROOT=/path/to/Data
export OUTPUT_ROOT=/path/to/results
export VENV_DIR=/path/to/venv
sbatch --account=YOUR_ACCOUNT --partition=YOUR_GPU_PARTITION scripts/train_g0.slurm.sh
```

## Evaluate or predict

```bash
python -m lightfloodnet_g0 evaluate --data-root Data --checkpoint runs/g0/best_macro_iou.pth --output runs/g0_eval --save-masks
python -m lightfloodnet_g0 predict --input scene_S1Hand.tif --checkpoint runs/g0/best_macro_iou.pth --output water.tif
```

Both commands support `--device cpu`. Evaluation defaults to the geographical test split, with per-image and pooled IoU, boundary metrics, water-frequency groups and small-object recall. Prediction expects VV and VH in the first two bands and writes a georeferenced mask with 0 for non-water, 1 for water and 255 for NoData. The 3-channel input uses clipped and scaled VV, VH, and their scaled ratio. G0 predicts surface water, including permanent water where present.

This repository shares code. Use a locally trained checkpoint or your existing G0 checkpoint and obtain the dataset separately.

## Sources and licensing

- [LightFloodNet, Kınalıoğlu (2026)](https://doi.org/10.51489/tuzal.1947416). The original LightFloodNet MIT notice is retained in `LICENSE`.
- [DySample, Liu et al. (2023)](https://github.com/tiny-smart/dysample). Its MIT notice is retained in `LICENSES/DySample.txt`.
- [Sen1Floods11, Bonafilia et al. (2020)](https://openaccess.thecvf.com/content_CVPRW_2020/html/w11/Bonafilia_Sen1Floods11_A_Georeferenced_Dataset_to_Train_and_Test_Deep_Learning_CVPRW_2020_paper.html).
