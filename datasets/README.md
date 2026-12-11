# Dataset layout

NOUS expects paired x4 low-resolution and ground-truth images with matching file
names:

```text
datasets/split_80_20/
├── train/
│   ├── lr/
│   ├── gt/
│   └── gt_resnet18/
│       ├── astronomy/
│       ├── infrared/
│       └── medical/
├── val/
│   ├── lr/
│   └── gt/
└── test/
    ├── lr/
    └── gt/
```

The paper benchmark combines HM-TIR/M3FD (infrared), STAR (astronomy),
BraTS2018 (medical MRI), and an unseen natural-image test split sampled from
LSDIR and FFHQ. Download each dataset from its official source and follow its
license. The complete benchmark is not redistributed in this repository.
