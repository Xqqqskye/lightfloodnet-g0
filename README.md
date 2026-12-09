# LightFloodNet-G0

G0 is a lightweight model for segmenting surface water in flood-event Sentinel-1 imagery. It retains the LightFloodNet encoder–decoder and skip connections, uses two max-pooling stages followed by two learned downsampling stages, and replaces the four transposed convolutions with 1×1 projections and DySample. A cross-scale head combines two encoder and two decoder features before prediction.

The project contains one implementation of the G0 training and evaluation workflow. Existing G0 model state dictionaries load with their original parameter names.

## Parameter comparison

G0 reduces the trainable parameter count from **1,568,879 to 1,155,408**, a net saving of **413,471 parameters (26.4%)**. The four upsampling layers account for the reduction. Replacing the transposed convolutions with 1×1 projections and DySample cuts their parameter count from 696,800 to 190,048, saving enough to add learned downsampling and cross-scale fusion.

![Parameter comparison. Original LightFloodNet has 1,568,879 trainable parameters and G0 has 1,155,408. The upsampling layers account for 696,800 and 190,048 parameters, respectively.](docs/figures/parameter-comparison.svg)

| Architecture change | Parameter change | Running total |
| --- | ---: | ---: |
| Original LightFloodNet | — | 1,568,879 |
| Replace four transposed convolutions with 1×1 projections and DySample | −506,752 | 1,062,127 |
| Add two learned downsampling stages | +86,144 | 1,148,271 |
| Add cross-scale fusion head and learnable fusion weight | +7,137 | 1,155,408 |
| **G0 vs. original LightFloodNet** | **−413,471 (−26.4%)** | **1,155,408** |

## Test results

The table compares the retrained original LightFloodNet baseline with G0 on the same **111 Sen1Floods11 test chips** from Sri Lanka and the USA. Both runs used test-time augmentation. Macro scores average chips equally, and pooled scores combine pixel counts before calculating the metric. Boundary scores use the **109 chips** with defined scores for both models.

| Metric | Original LightFloodNet | LightFloodNet-G0 | Change (pp) |
| --- | ---: | ---: | ---: |
| **Macro water IoU** | 36.24% | **39.89%** | **+3.65** |
| Macro water F1 | 48.23% | 52.16% | +3.93 |
| Macro water precision | 61.29% | 60.81% | −0.48 |
| Macro water recall | 49.79% | 53.93% | +4.14 |
| **Pooled water IoU** | 59.75% | **63.20%** | **+3.45** |
| Pooled water F1 | 74.80% | 77.45% | +2.65 |
| Pooled water precision | 75.74% | 77.76% | +2.02 |
| Pooled water recall | 73.89% | 77.14% | +3.25 |
| **Boundary F1 @ 2 px** | 39.78% | **43.70%** | **+3.92** |
| Boundary IoU @ 2 px | 15.48% | 17.07% | +1.58 |

The baseline checkpoint was selected by validation boundary F1, and G0 by validation mean IoU. The reported runs differ in architecture, crop sampling, and checkpoint selection.

### Small water bodies

Macro IoU on chips with less than 1% reference water coverage increased from 25.22% to 28.48% (39 chips). A reference object is counted as recovered when the prediction covers at least 50% of its pixels.

| Reference object area | Objects | Original recall | G0 recall |
| --- | ---: | ---: | ---: |
| 1–16 pixels | 5,135 | 15.56% | 15.87% |
| 17–64 pixels | 1,876 | 22.76% | 24.47% |
| 65–256 pixels | 965 | 40.93% | 46.84% |
| 257+ pixels | 516 | 61.82% | 64.73% |

![Sentinel-1 inputs, reference mask, original LightFloodNet prediction, and G0 prediction for USA_778194. G0 recovers more fragmented water patches and also produces more false positives on this chip.](docs/figures/usa-778194-comparison.png)

*Selected test example, USA_778194. IoU increased from 9.92% to 58.80%. Missed water pixels fell from 3,456 to 1,027, while false positives rose from 14 to 943.*

## Architecture

![G0 encoder, decoder, skip connections, and cross-scale fusion. The final two downsampling stages are learnable, and all four decoder stages use DySample.](docs/figures/g0-architecture.png)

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
