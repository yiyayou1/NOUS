# Release checklist

The public repository and pretrained weights are online. The following paper
metadata still requires an author update:

- [x] Add the final author names, affiliations, and contact email to `README.md`.
- [ ] Add the official AAAI paper/arXiv URL and final BibTeX entry.
- [x] Confirm `260000_G.pth` as the final public checkpoint.
- [x] Upload `nous_x4.pth` and `resnet18_expert.pth` to Hugging Face or Google
      Drive and replace the placeholders in `checkpoints/README.md`.
- [x] Confirm redistribution permission for the 24 bundled demo images (LR,
      GT, and NOUS outputs), especially the source-dataset ground truth.
- [x] Use Apache-2.0 for NOUS contributions and preserve the upstream KAIR MIT
      notice separately.
- [x] Create the public repository at <https://github.com/yiyayou1/NOUS>.

Optional release polish:

- [ ] Add the camera-ready paper PDF or project-page link.
- [ ] Re-run the demo outputs after the final checkpoint is confirmed.
