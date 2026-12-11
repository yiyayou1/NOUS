# Release checklist

The code and documentation are organized, but the following publication inputs
still require confirmation from the authors:

- [x] Add the final author names, affiliations, and contact email to `README.md`.
- [ ] Add the official AAAI paper/arXiv URL and final BibTeX entry.
- [x] Confirm `260000_G.pth` as the final public checkpoint.
- [ ] Upload `nous_x4.pth` and `resnet18_expert.pth` to Hugging Face or Google
      Drive and replace the placeholders in `checkpoints/README.md`.
- [x] Confirm redistribution permission for the 24 bundled demo images (LR,
      GT, and NOUS outputs), especially the source-dataset ground truth.
- [x] Use Apache-2.0 for NOUS contributions and preserve the upstream KAIR MIT
      notice separately.
- [ ] Create `yiyayou1/NOUS` and add its URL/badges.

Optional release polish:

- [ ] Add the camera-ready paper PDF or project-page link.
- [ ] Re-run the demo outputs after the final checkpoint is confirmed.
