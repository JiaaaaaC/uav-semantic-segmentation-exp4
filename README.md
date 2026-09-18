# UAV Semantic Segmentation — Experiment 4

Private experiment repository for the fourth UAV semantic-segmentation run.

## Model

- DINOv2-L backbone with a gated top-down FPN
- Mask2Former query decoder plus a dense semantic head
- 8 train-time classes: original IDs `1–8` map to internal IDs `0–7`; original `0` maps to ignore ID `255`
- FP32 model/optimizer/EMA state with BF16 autocast

## Run

Place the competition data outside this repository following the original project layout, then open and run:

`第四次实验_DINOv2L_Mask2Former.py`

The script validates paths and data, resumes automatically from `results/training_resume.pth`, and creates submission PNG/ZIP files in `results/`.

## Repository policy

The raw data, pretrained downloads, checkpoints, pseudo masks, predictions, ZIP submissions and other large generated artifacts are intentionally excluded. Lightweight configuration, diagnostics and data-split summaries remain versioned for reproducibility.
