# FocusVSR Extension

FocusVSR is an isolated extension for the AIAA3201 video super-resolution project. It keeps all new code, configs, scripts, result tables, visual tooling, and the static project page under `extensions/focusvsr/`.

For the final submission workflow, start from the workspace-root `REPRODUCE.md` and `SUBMISSION_MANIFEST.md`.

The repository benchmark split convention is synchronized to the Vimeo 4x SR test-set list:

| Split | Slice |
|---|---|
| Train | `sep_testlist.txt[0:900]` |
| Val | `sep_testlist.txt[900:950]` |
| Test | `sep_testlist.txt[950:1000]` |
| Smoke | `sep_testlist.txt[950:958]` |

The current main path is FocusVSR-F: BasicVSR++ remains the stable structural backbone, Real-ESRGAN is used as a candidate detail source, and a trained risk-aware Laplacian/Y-channel residual head selectively transfers local high-frequency detail. CFM-clean is kept as an ablation candidate rather than the final model.

## Quick Start

```bash
PYTHONPATH=$PWD/extensions/focusvsr:$PWD:$PWD/src \
python extensions/focusvsr/scripts/eval_all.py \
  --split smoke \
  --methods basicvsrpp,focusvsr_risk_lap_realesrgan \
  --max_clips 8
```

Canonical scripts:

- `scripts/run_cache_backbone.py`: cache BasicVSR++ outputs.
- `scripts/run_cache_candidates.py`: cache Real-ESRGAN, CFM-clean, or external candidate outputs.
- `scripts/run_oracle_upper_bound.py`: compute oracle upper-bound analysis.
- `scripts/train_risk_head.py`: train the risk-aware Laplacian fusion head.
- `scripts/run_focusvsr_fidelity.py`: run FocusVSR-F inference.
- `evaluation/eval_vimeo_multimetric.py`: final Vimeo multimetric evaluator.
- `scripts/render_wild35_page_assets.py`: regenerate 35fps wild page videos.
- `scripts/render_sample_demo_results.py`: render REDS-sample/Vimeo-LR mandatory demo videos and `navigation results.zip`.
