# LightFloodNet-G0

G0 is a lightweight encoder–decoder for segmenting surface water in flood-event Sentinel-1 imagery. It uses depthwise separable convolutions, CBAM attention, dynamic upsampling and cross-scale feature fusion. The model has **1,155,408 trainable parameters**.

## Parameter comparison

G0 uses **1.16 million parameters**, about **2.8–3.7%** of the parameter counts in the reference U-Net, FCN–ResNet-50 and DeepLabV3–ResNet-50 configurations below.

![Parameter counts in millions for G0 (1.16), U-Net (31.04), FCN–ResNet-50 (35.32) and DeepLabV3–ResNet-50 (42.00).](docs/figures/parameter-comparison.svg)

| Model | Parameters | Reference configuration |
| --- | ---: | --- |
| **LightFloodNet-G0** | **1,155,408** | Three input channels and two output classes. [G0 implementation](lightfloodnet_g0/model.py) |
| U-Net | ≈31,040,000 | U-Net baseline in a published flood extraction study. [Published complexity comparison](https://doi.org/10.3390/rs18142373) |
| FCNN (FCN–ResNet-50) | 35,322,218 | TorchVision pretrained configuration with COCO weights and VOC labels. [TorchVision model card](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.segmentation.fcn_resnet50.html) |
| DeepLabV3–ResNet-50 | 42,004,074 | TorchVision pretrained configuration with COCO weights and VOC labels. [TorchVision model card](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.segmentation.deeplabv3_resnet50.html) |

Parameter counts are specific to these implementations and can vary with the backbone, channel widths and prediction heads. The G0 test scores below come from the Sen1Floods11 flood segmentation experiment.

## Architecture

![G0 encoder–decoder with two max-pooling stages, two learned downsampling stages, four DySample stages, matched skip connections, a cross-scale prediction head and a detail view of CBAM.](docs/figures/g0-network.svg)

### CBAM attention

Each encoder block, decoder block and the bottleneck applies **two depthwise separable convolutions followed by CBAM** (Convolutional Block Attention Module). Each convolution uses a 3×3 depthwise convolution for spatial filtering and a 1×1 pointwise convolution to mix channels.

1. **Channel attention** uses global average and max pooling over space. A shared MLP with reduction ratio 16 processes both descriptors. Their sum passes through sigmoid to weight each channel.
2. **Spatial attention** computes the mean and maximum across channels of the reweighted feature map. A 7×7 convolution and sigmoid turn these two maps into a spatial weight map. [Woo et al., ECCV 2018](https://www.ecva.net/papers/eccv_2018/papers_ECCV/html/Sanghyun_Woo_Convolutional_Block_Attention_ECCV_2018_paper.php)

### Sampling and feature fusion

- **Encoder and input.** G0 takes VV, VH and a scaled VV/VH feature. The encoder uses two 2×2 max-pooling stages, followed by two learned stages with 3×3 stride-2 depthwise convolution and 1×1 projection.
- **Decoder.** Each stage uses a 1×1 projection and 2× DySample upsampling. It concatenates the upsampled features with the encoder skip at the same resolution before applying the decoder block.
- **Cross-scale fusion.** The head projects `e1`, `e2`, `d2` and `d1` to 16 channels each and aligns them to the spatial size of `d1`. It concatenates and fuses the features with two depthwise separable convolutions. A learned scalar weights the fused features before residual addition to `d1`, followed by a 1×1 classifier for water and non-water. [G0 implementation](lightfloodnet_g0/model.py)

## Test results

G0 was evaluated with four-view test-time augmentation on **111 Sen1Floods11 test chips** from Sri Lanka and the USA. Macro scores average per-chip scores. Pooled scores combine pixel counts before calculating each metric.

| Water segmentation metric | Per-chip mean | Pooled pixels |
| --- | ---: | ---: |
| IoU | **39.89%** | **63.20%** |
| F1 | 52.16% | 77.45% |
| Precision | 60.81% | 77.76% |
| Recall | 53.93% | 77.14% |

Across the **109 chips** with defined boundary scores, G0 scored **43.70% boundary F1** and **17.07% boundary IoU**, both at 2 pixels.

![G0 IoU, precision, recall and F1 averaged per chip and computed from pooled pixels.](docs/figures/g0-macro-pooled.png)

<details>
<summary>Per-chip IoU distribution and boundary scores</summary>

![Histogram of per-chip test IoU and box plots for Sri Lanka and the USA.](docs/figures/g0-iou-distribution.png)

![Mean boundary F1 at 1, 2 and 3 pixels and mean boundary IoU at 2 pixels.](docs/figures/g0-boundary-metrics.png)

</details>

### Small water bodies

On the 39 chips with less than 1% reference water coverage, G0 scored **28.48% macro IoU**. A reference water object counts as recovered when the prediction covers at least 50% of its pixels.

![G0 IoU, precision, recall and F1 grouped by the reference water fraction in each test chip.](docs/figures/g0-water-coverage.png)

| Reference object area | Reference objects | Recovered objects | Object recall |
| --- | ---: | ---: | ---: |
| 1–16 pixels | 5,135 | 815 | 15.87% |
| 17–64 pixels | 1,876 | 459 | 24.47% |
| 65–256 pixels | 965 | 452 | 46.84% |
| 257+ pixels | 516 | 334 | 64.73% |

![G0 water-object recall for connected components of 1–16, 17–64, 65–256 and 257 or more pixels.](docs/figures/g0-object-recall.png)

### Prediction examples

Each row shows Sentinel-1 VV and VH, the hand-labeled water mask, the G0 prediction and a pixel error map. The selected chips show a larger inundated area, sparse water and a case with substantial false positives. [Sen1Floods11 data](https://github.com/cloudtostreet/Sen1Floods11)

![G0 predictions and error maps for Sri-Lanka_612594, USA_1039203 and USA_519181, with IoU of 80.61%, 46.60% and 34.07%, respectively.](docs/figures/g0-prediction-examples.png)

<details>
<summary>Three more prediction examples</summary>

![G0 predictions and error maps for Sri-Lanka_152185, USA_778194 and USA_198411.](docs/figures/g0-prediction-examples-extra.png)

</details>

### Training and validation curves

The selected checkpoint came from **epoch 47**, which had the highest validation per-image IoU. Training stopped at epoch 67. The validation curves were computed without test-time augmentation.

![G0 training loss and validation IoU and boundary F1 across 67 epochs, with the selected checkpoint marked at epoch 47.](docs/figures/g0-training-validation.png)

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
