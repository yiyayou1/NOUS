# NOUS: Neural Operator Search for Unified Multi-Modality Adaptive Super-Resolution

Official implementation of **Neural Operator Search for Unified Multi-Modality
Adaptive Super-Resolution**, accepted by **AAAI 2027**.

**Chunyan Yang<sup>1</sup>, Yibo He<sup>1</sup>, Ludan Sun<sup>1</sup>,
Xingyuan Li<sup>2</sup>, Xinwei Xue<sup>1*</sup>, Jinyuan Liu<sup>1</sup>**

<sup>1</sup>Dalian University of Technology, Dalian, Liaoning, China

<sup>2</sup>Zhejiang University, Hangzhou, Zhejiang, China


NOUS learns one x4 super-resolution model across heterogeneous imaging
modalities. It combines:

- **DSA** - differentiable operator search for shared degradation modeling.
- **PIDR** - physics-informed dynamic routing for modality-specific constraints.
- **DHSW** - dynamic hard-sample weighting for heterogeneous sample difficulty.

<p align="center">
  <img src="assets/framework.png" alt="NOUS motivation and operator search" width="60%">
</p>

## Method overview

<img src="assets/nous_pipeline.png" alt="NOUS framework with DSA, PIDR, and DHSW" width="100%">

## News

- Code, demo cases, and pretrained weights are publicly available.
- Eight paired demo cases cover astronomy, medical MRI, infrared, and unseen
  natural images.
- The final checkpoint is available from Google Drive. The official paper link
  will be added when the proceedings metadata become available.

## Environment

The code was developed with PyTorch and a single NVIDIA RTX 4090 (24 GB).

```bash
conda create -n nous python=3.10 -y
conda activate nous
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Pretrained weights

Download the pretrained-weight bundle from
[Google Drive](https://drive.google.com/file/d/1HWutjxDGV3tINgwKGVRbFLj0bVZAOIir/view?usp=drivesdk).
The ZIP contains both released files:

Extract them and place them under `checkpoints/`:

```text
checkpoints/
├── nous_x4.pth
└── resnet18_expert.pth   # training only
```

The final paper checkpoint is `260000_G.pth`; release it as `nous_x4.pth`.
Its size and SHA256 are recorded in
[checkpoints/README.md](checkpoints/README.md). The file is intentionally
excluded from Git because it is about 134 MiB.

## Quick inference

Run one image:

```bash
python inference.py \
  --input demo/astronomy/lr/000292.png \
  --output outputs/demo \
  --checkpoint checkpoints/nous_x4.pth
```

Run a directory:

```bash
python inference.py \
  --input demo/infrared/lr \
  --output outputs/infrared \
  --checkpoint checkpoints/nous_x4.pth
```

Use tiled inference for larger inputs:

```bash
python inference.py --input /path/to/lr --output outputs/custom \
  --checkpoint checkpoints/nous_x4.pth --tile 128 --overlap 32
```

The script strictly validates checkpoint keys and writes x4 PNG results with
the original file names.

## Demo data

The repository includes two LR/NOUS/GT examples for each modality.

### Astronomy (Set 2)

| Sample | LR | NOUS | GT |
| --- | --- | --- | --- |
| 000292 | <img src="demo/astronomy/lr/000292.png" width="180"> | <img src="demo/astronomy/nous/000292.png" width="180"> | <img src="demo/astronomy/gt/000292.png" width="180"> |
| 000288 | <img src="demo/astronomy/lr/000288.png" width="180"> | <img src="demo/astronomy/nous/000288.png" width="180"> | <img src="demo/astronomy/gt/000288.png" width="180"> |

### Medical MRI (Set 1)

| Sample | LR | NOUS | GT |
| --- | --- | --- | --- |
| 000599 | <img src="demo/medical/lr/000599.png" width="180"> | <img src="demo/medical/nous/000599.png" width="180"> | <img src="demo/medical/gt/000599.png" width="180"> |
| 000583 | <img src="demo/medical/lr/000583.png" width="180"> | <img src="demo/medical/nous/000583.png" width="180"> | <img src="demo/medical/gt/000583.png" width="180"> |

### Infrared (Set 3)

| Sample | LR | NOUS | GT |
| --- | --- | --- | --- |
| 000855 | <img src="demo/infrared/lr/000855.png" width="180"> | <img src="demo/infrared/nous/000855.png" width="180"> | <img src="demo/infrared/gt/000855.png" width="180"> |
| 000856 | <img src="demo/infrared/lr/000856.png" width="180"> | <img src="demo/infrared/nous/000856.png" width="180"> | <img src="demo/infrared/gt/000856.png" width="180"> |

### Unseen natural images (Set 4)

| Sample | LR | NOUS | GT |
| --- | --- | --- | --- |
| 000979 | <img src="demo/natural/lr/000979.png" width="180"> | <img src="demo/natural/nous/000979.png" width="180"> | <img src="demo/natural/gt/000979.png" width="180"> |
| 000960 | <img src="demo/natural/lr/000960.png" width="180"> | <img src="demo/natural/nous/000960.png" width="180"> | <img src="demo/natural/gt/000960.png" width="180"> |

## Dataset preparation

The paper benchmark contains 3,600 training, 900 validation, and 755 test
images. Training covers astronomy, infrared, and medical MRI. Set 4 contains 57
natural images used only for unseen-modality testing.

Prepare matching LR/GT file names as documented in
[datasets/README.md](datasets/README.md):

```text
datasets/split_80_20/{train,val,test}/{lr,gt}/
```

The modality classifier additionally expects:

```text
datasets/split_80_20/train/gt_resnet18/{astronomy,infrared,medical}/
```

The complete benchmark is not bundled. Follow the licenses of HM-TIR, M3FD,
STAR, BraTS2018, LSDIR, and FFHQ.

## Training

First train the frozen modality expert used by PIDR and DHSW:

```bash
python scripts/train_expert.py \
  --data-root datasets/split_80_20/train/gt_resnet18 \
  --output checkpoints/resnet18_expert.pth
```

Stage 1 searches the operators jointly with the SR network:

```bash
python train.py --opt configs/train_nous_x4_search.json
```

The searched architecture selects **DWConv5** for the MSA branch and **GEGLU**
for the MLP branch in all six blocks of the last RSTB. To continue fixed-operator
training, copy the selected G/E/optimizer checkpoints into
`outputs/nous_fixed/models/`, then run:

```bash
python train.py --opt configs/train_nous_x4_fixed.json
```

Both configurations keep PIDR and DHSW enabled. Dataset paths, batch size, and
checkpoint intervals can be changed directly in the JSON files.

The search configuration uses batch size 2 for a 24 GB GPU. Set
`dataloader_batch_size` to 1 when training on a 16 GB GPU.

## Citation

Please cite the paper if this repository is useful. The official paper link and
BibTeX entry will be added when the proceedings metadata become available.

> Chunyan Yang, Yibo He, Ludan Sun, Xingyuan Li, Xinwei Xue, and Jinyuan Liu.
> Neural Operator Search for Unified Multi-Modality Adaptive Super-Resolution.
> AAAI, 2027.

## Acknowledgements

This repository builds on
[KAIR](https://github.com/cszn/KAIR) and
[SwinIR](https://github.com/JingyunLiang/SwinIR). See [NOTICE.md](NOTICE.md)
for licensing and dataset notes.
