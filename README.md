# Video Super-Resolution — AIAA 3201 Course Project

**Course:** AIAA 3201 Introduction to Computer Vision, Spring 2026  
**Task:** 4× Video Super-Resolution on Vimeo-90K  
**Methods:** 7 methods across 3 parts (hand-crafted → AI-driven → self-designed)

---

## Results

Evaluated on 100 clips, Vimeo-90K SR test set, ×4 upscaling, center frame (im4).

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Category |
|--------|--------|--------|---------|----------|
| Temporal Averaging | 26.39 dB | 0.7902 | 0.3689 | Part 1 |
| Real-ESRGAN | 27.86 dB | 0.8266 | 0.1730 | Part 2 |
| Bicubic | 30.24 dB | 0.8603 | 0.2958 | Part 1 |
| Lanczos | 30.52 dB | 0.8649 | 0.2945 | Part 1 |
| CFM (ours) | 30.74 dB | 0.8696 | 0.2417 | Part 3 |
| SRCNN | 31.04 dB | 0.8761 | 0.2301 | Part 1 |
| **BasicVSR++** | **34.97 dB** | **0.9330** | **0.1141** | Part 2 |

> **Note on Real-ESRGAN:** PSNR below Bicubic is expected — GAN-based methods trade pixel-level fidelity for perceptual realism. Its LPIPS 0.1730 is the best among non-BasicVSR++ methods, confirming high perceptual quality (perception-distortion tradeoff, Blau & Michaeli, CVPR 2018).

---

## Project Structure

```
vsr_project/
├── src/
│   ├── data_utils.py              # Data loading utilities
│   ├── metrics.py                 # PSNR, SSIM, LPIPS, T-LPIPS
│   ├── interpolation.py           # Bicubic and Lanczos upscaling
│   ├── temporal_fusion.py         # Temporal averaging baseline
│   ├── srcnn.py                   # SRCNN model definition
│   ├── train_srcnn.py             # SRCNN training
│   ├── realesrgan_inference.py    # Real-ESRGAN inference wrapper
│   ├── basicvsrpp/
│   │   ├── arch.py                # BasicVSR++ model loader
│   │   ├── inference.py           # BasicVSR++ clip inference
│   │   ├── finetune.py            # BasicVSR++ finetuning (needs septuplet data)
│   │   └── fix_checkpoint.py      # OpenMMLab → basicsr key remapping
│   └── flow_matching/
│       ├── model.py               # CFM U-Net (~58M params)
│       ├── train.py               # Training: AMP + grad clipping + early stopping
│       └── inference.py           # Euler ODE + batched patch assembly
├── configs/
│   ├── basicvsrpp_hpc.yml         # BasicVSR++ finetune config (HPC)
│   ├── basicvsrpp_local.yml       # BasicVSR++ quick test (local)
│   ├── flow_matching_hpc.yml      # CFM full training config (HPC)
│   └── flow_matching_local.yml    # CFM quick test (local)
├── checkpoints/                   # Model weights — NOT in git (see below)
├── outputs/
│   ├── results.csv                # Part 1 results
│   └── results_all.csv            # All 7 methods
├── evaluate.py                    # Part 1 evaluation
├── evaluate_part2.py              # Part 2 evaluation
├── evaluate_part3.py              # Part 3 evaluation
├── setup_env.sh                   # One-shot conda env setup
├── requirements.txt               # Part 1 dependencies
└── requirements_part23.txt        # Part 2/3 dependencies
```

---

## Environment Setup

```bash
# Creates conda env named 'vsr', auto-detects CUDA version
bash setup_env.sh

# Custom env name:
bash setup_env.sh myenv
```

Handles `basicsr==1.4.2` and `gfpgan` broken `tb-nightly` dependency automatically.

---

## Part 1 — Hand-crafted Baselines

### Train SRCNN

```bash
python src/train_srcnn.py \
  --data_root data/vimeo_super_resolution_test \
  --epochs 50 \
  --max_clips 500
# Output: checkpoints/srcnn_best.pth
```

### Evaluate

```bash
python evaluate.py \
  --data_root data/vimeo_super_resolution_test \
  --max_clips 100
# Output: outputs/results.csv
```

---

## Part 2 — AI-Driven Methods

### BasicVSR++ — Checkpoint Preparation

The official OpenMMLab checkpoint uses a different key format than basicsr 1.4.2.  
Run `fix_checkpoint.py` once before any training or evaluation:

```bash
# Download pretrained weights
wget -O checkpoints/basicvsrpp_pretrained.pth \
  "https://download.openmmlab.com/mmediting/restorers/basicvsr_plusplus/basicvsr_plusplus_c64n7_8x1_600k_reds4_20210217-db622b2f.pth"

# Remap keys (OpenMMLab format → basicsr 1.4.2 format)
python src/basicvsrpp/fix_checkpoint.py \
  --src checkpoints/basicvsrpp_pretrained.pth \
  --dst checkpoints/basicvsrpp_pretrained_fixed.pth
```

Key differences fixed by the script:
- Strips `generator.` prefix (GAN training wrapper)
- Remaps SpyNet inner layer indices: `basic_module.Y.conv.weight` → `basic_module.(Y*2).weight`
- Renames upsample layers: `upsample1.upsample_conv.` → `upconv1.`

### Evaluate Part 2

```bash
python evaluate_part2.py \
  --basicvsrpp_ckpt checkpoints/basicvsrpp_pretrained_fixed.pth \
  --max_clips 100
# Output: outputs/results_all.csv

# Skip BasicVSR++ or LPIPS:
python evaluate_part2.py --no_basicvsrpp --max_clips 100
python evaluate_part2.py --no_lpips --max_clips 100
```

---

## Part 3 — Conditional Flow Matching (Self-designed)

### Architecture: CFMUNet

4-level U-Net predicting the velocity field for Conditional Flow Matching:

- **Input:** `concat(x_t, c)` — 6 channels (noisy image + bicubic-upscaled LR condition)
- **Time conditioning:** FiLM (Feature-wise Linear Modulation) at every ResBlock
- **Bottleneck:** ResBlock + Self-Attention
- **Output:** velocity field `v_θ(x_t, t, c)`

Training objective:
```
x_0 ~ N(0,I),  x_1 = HR patch,  t ~ U(0,1)
x_t = (1-t)·x_0 + t·x_1
L = ||v_θ(x_t, t, c) - (x_1 - x_0)||²
```

Inference: Euler ODE from noise (t=0) to HR (t=1), 50 steps, sliding-window patch assembly with Gaussian blending.

### Train CFM

```bash
python src/flow_matching/train.py --config configs/flow_matching_hpc.yml
# Output: checkpoints/cfm_best.pth  (best val loss)
#         checkpoints/cfm_final.pth (last epoch)
```

Config highlights (`configs/flow_matching_hpc.yml`):

| Parameter | Value | Note |
|-----------|-------|------|
| `lr` | 2e-4 | Adam |
| `grad_clip` | 1.0 | Required — prevents fp16 overflow |
| `use_amp` | true | Mixed precision |
| `early_stopping_patience` | 8 | Stops ~epoch 20–30 in practice |
| `batch_size` | 32 | |

### Evaluate Part 3

```bash
python evaluate_part3.py \
  --cfm_ckpt checkpoints/cfm_best.pth \
  --steps 50 \
  --max_clips 100
# Output: outputs/results_all.csv

# Faster (fewer ODE steps):
python evaluate_part3.py --steps 20 --no_lpips --max_clips 100
```

---

## Checkpoints (Distributed Separately — Not in Git)

| File | Description |
|------|-------------|
| `checkpoints/srcnn_best.pth` | Trained SRCNN (Part 1) |
| `checkpoints/cfm_best.pth` | Trained CFM U-Net (Part 3) |
| `checkpoints/basicvsrpp_pretrained_fixed.pth` | BasicVSR++ pretrained (key-remapped) |

---

## Dataset

Vimeo-90K SR test set → `data/vimeo_super_resolution_test/`:

```
low_resolution/{seq}/{clip}/im{1..7}.png   # LR (64×112)
target/{seq}/{clip}/im4.png                 # HR center frame (256×448)
sep_testlist.txt
```

---

## Implementation Notes

| Issue | Solution |
|-------|----------|
| `basicsr` tb-nightly | Pre-install `tensorboard`, use `--no-deps` |
| `gfpgan` 0.2.x build failure | Install facexlib first; pin `gfpgan>=1.3.5 --no-deps` |
| BasicVSR++ checkpoint key mismatch | `fix_checkpoint.py` strips `generator.` prefix and remaps SpyNet indices |
| CFM NaN loss at epoch 8 | `clip_grad_norm_(max=1.0)` + `scaler.unscale_()` before clipping |
| CFM slow inference (43s/clip) | Batch all patches together in `euler_ode`; 45× speedup |
