# FocusVSR Project Overview

FocusVSR is a risk-aware selective refinement pipeline for 4x video super-resolution. The final system keeps BasicVSR++ as the structural video SR backbone and uses candidate detail sources only as local residual providers.

## Final Method

- Backbone `B`: BasicVSR++ with the OpenMMLab Vimeo90K-BI checkpoint converted to the local BasicSR format.
- Candidate `G`: Real-ESRGAN for the main detail source, CFM-clean as an ablation candidate.
- Fusion: Laplacian/Y-channel high-frequency residual transfer.
- Risk head: a small CNN predicts whether local candidate detail is likely to improve fidelity, then outputs an alpha map for conservative residual fusion.

The final output is not a full-frame generative SR result:

```text
B = BasicVSR++(LR sequence)
G = candidate_SR(LR frame or sequence)
alpha = risk_head(B, G, local texture and residual features)
O = B + alpha * highpass_Y(G - B)
```

Ground truth is used only for evaluation, oracle upper-bound analysis, and risk-head label generation. It is never used during final inference.

## Controlled Evaluation

All paired Vimeo experiments use the unified split files under `extensions/focusvsr/splits/`:

| Split | Clips |
| --- | ---: |
| train | 900 |
| val | 50 |
| test | 50 |
| smoke | 8 |

Final aggregate tables are stored in `extensions/focusvsr/runs/tables/`. The main table is `vimeo_test50_multimetric.csv`.

## Final Result Snapshot

From `extensions/focusvsr/runs/tables/vimeo_test50_multimetric.csv`:

| method | clips | PSNR-Y full | SSIM-Y full | LPIPS-Alex | FID-50 internal |
| --- | ---: | ---: | ---: | ---: | ---: |
| BasicVSR++ | 50 | 36.698 | 0.953 | 0.086 | 48.627 |
| Real-ESRGAN | 50 | 28.025 | 0.829 | 0.164 | 129.593 |
| CFM-clean | 50 | 30.224 | 0.848 | 0.218 | 149.916 |
| FocusVSR risk-lap heuristic | 50 | 35.998 | 0.948 | 0.085 | 49.942 |
| FocusVSR risk-lap trained | 50 | 36.633 | 0.951 | 0.085 | 48.961 |

The correct claim is controlled and narrow: BasicVSR++ remains the fidelity anchor; naive generative SR and standalone CFM are unsafe as full-frame outputs; FocusVSR studies conservative local detail transfer from candidate models while preserving the BasicVSR++ structure.

FID values here are small-sample internal diagnostics and should not be compared against large-scale generative FID numbers.
