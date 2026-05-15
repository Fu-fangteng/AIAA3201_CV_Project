# Checkpoints

The active reproducibility checkpoints are:

| File | Role |
| --- | --- |
| `basicvsrpp_vimeo90k_bi_fixed.pth` | BasicVSR++ Vimeo90K-BI backbone, converted with `src/basicvsrpp/fix_checkpoint.py`. |
| `focusvsr_risk_lap_realesrgan_best.pth` | Trained risk-aware Laplacian fusion head. |
| `external/realesrgan/RealESRGAN_x4plus.pth` | Explicit Real-ESRGAN candidate checkpoint. |

These files are large and are ignored by `.gitignore` to avoid accidental commits. If a submission system allows large artifacts, include this directory with the code bundle. Otherwise, keep the files on the experiment machine and follow `REPRODUCE.md` to download or regenerate them.
