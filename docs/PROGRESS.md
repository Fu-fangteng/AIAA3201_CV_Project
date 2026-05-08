# Project Deliverables Progress

**Course:** AIAA 3201 Introduction to Computer Vision, Spring 2026  
**Deadline:** 2026-05-17  
**Team:** 2 members

---

## Deliverables Checklist

### Code & Experiments

- [x] **Part 1 — Hand-crafted baselines**
  - [x] Bicubic interpolation (`src/interpolation.py`)
  - [x] Lanczos interpolation (`src/interpolation.py`)
  - [x] Temporal averaging (`src/temporal_fusion.py`)
  - [x] SRCNN training (`src/train_srcnn.py`) — trained 50 epochs, 500 clips
  - [x] Part 1 evaluation (`evaluate.py`) — 100 clips

- [x] **Part 2 — AI-driven methods**
  - [x] Real-ESRGAN inference (`src/realesrgan_inference.py`) — zero-shot pretrained
  - [x] BasicVSR++ checkpoint conversion (`src/basicvsrpp/fix_checkpoint.py`)
  - [x] BasicVSR++ inference (`src/basicvsrpp/inference.py`) — pretrained, no finetune
  - [x] Part 2 evaluation (`evaluate_part2.py`) — 100 clips
  - [ ] BasicVSR++ finetune on Vimeo-90K septuplet — **skipped** (dataset ~33GB unavailable; pretrained model used directly; noted in report)

- [x] **Part 3 — Self-designed method (Conditional Flow Matching)**
  - [x] CFM U-Net architecture (`src/flow_matching/model.py`)
  - [x] CFM training (`src/flow_matching/train.py`) — AMP + grad clipping + early stopping
  - [x] CFM inference (`src/flow_matching/inference.py`) — Euler ODE, batched patches
  - [x] Part 3 evaluation (`evaluate_part3.py`) — 100 clips

- [x] **Full results table** (`outputs/results_all.csv`) — all 7 methods

### Results Summary

| Method | PSNR | SSIM | LPIPS |
|--------|------|------|-------|
| Temporal Avg | 26.39 | 0.7902 | 0.3689 |
| Real-ESRGAN | 27.86 | 0.8266 | 0.1730 |
| Bicubic | 30.24 | 0.8603 | 0.2958 |
| Lanczos | 30.52 | 0.8649 | 0.2945 |
| CFM (ours) | 30.74 | 0.8696 | 0.2417 |
| SRCNN | 31.04 | 0.8761 | 0.2301 |
| BasicVSR++ | 34.97 | 0.9330 | 0.1141 |

### Submission Requirements

- [ ] **PDF Report** — CVPR LaTeX format, 6–8 pages
  - [ ] Introduction & motivation
  - [ ] Related work
  - [ ] Method descriptions (all 7)
  - [ ] Experimental setup
  - [ ] Results table + analysis
  - [ ] Qualitative comparisons (visual figure)
  - [ ] Discussion: perception-distortion tradeoff (Real-ESRGAN PSNR < Bicubic)
  - [ ] Conclusion

- [ ] **GitHub Repository** — public
  - [x] All source code committed
  - [x] README with setup instructions and results
  - [x] `outputs/results_all.csv` committed
  - [ ] Repository set to public
  - [ ] Final push before deadline

- [ ] **Demo Videos**
  - [ ] Side-by-side comparison video (LR / Bicubic / SRCNN / ESRGAN / BasicVSR++ / CFM)
  - [ ] At least one clip from `data/wild_video/` (self-recorded real-world video)

---

## Files for Collaborator (Not in Git — Large Binaries)

Download `checkpoints.zip` shared separately and place in `vsr_project/checkpoints/`:

| File | Size | Required for |
|------|------|-------------|
| `srcnn_best.pth` | ~1 MB | Part 1 eval |
| `cfm_best.pth` | ~1 MB | Part 3 eval |
| `basicvsrpp_pretrained_fixed.pth` | ~270 MB | Part 2 eval |

The raw `basicvsrpp_pretrained.pth` (from OpenMMLab) does NOT work directly — use `basicvsrpp_pretrained_fixed.pth` which has been key-remapped via `src/basicvsrpp/fix_checkpoint.py`.

---

## Remaining Tasks (Due 2026-05-17)

1. **Write report** — 6–8 pages CVPR LaTeX (most time-consuming)
2. **Make demo video** — ffmpeg side-by-side comparison
3. **Push to GitHub** — set repo to public
4. **Package checkpoints** — zip and share with collaborator
