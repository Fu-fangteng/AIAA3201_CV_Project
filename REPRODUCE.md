# Reproduce FocusVSR Experiments

This file is the canonical reproduction guide for the final FocusVSR submission.

## 1. Active Project Layout

```text
src/                              shared baseline utilities and model wrappers
extensions/focusvsr/focusvsr/     active FocusVSR package
extensions/focusvsr/scripts/      runnable experiment scripts
extensions/focusvsr/evaluation/   final Vimeo evaluator entry point
extensions/focusvsr/configs/      active configs
extensions/focusvsr/splits/       fixed 900/50/50 Vimeo split files
extensions/focusvsr/runs/tables/  final CSV results
extensions/focusvsr/runs/sample_demo/navigation results.zip
extensions/focusvsr/project_page/ final static project page mirror
```

Legacy H/L/MS code, stale page builders, old wrappers, and historical caches were moved to `archive/unused_submission_20260515/`. They are preserved for traceability but are not part of the final reproduction path.

## 2. Environment

The experiments were run in the remote `vsr` environment on `DL_HPC2`. A fresh environment should install the packages in `requirements.txt`.

```bash
conda create -n vsr python=3.10 -y
conda activate vsr
pip install -r requirements.txt
export PYTHONPATH="$PWD/extensions/focusvsr:$PWD:$PWD/src:${PYTHONPATH:-}"
```

For video rendering, `ffmpeg` must be available on `PATH`.

## 3. Required Data

Full datasets are too large for normal code submission. Put them at these paths before a full rerun:

```text
data/vimeo_super_resolution_test/
data/REDS-sample/
data/vimeo-RL/
data/Wild/_videos/show1.mov
data/Wild/_videos/show2.mov
data/Wild/_videos/IMG_0115.mov
data/Wild/_videos/IMG_0117.mov
```

The controlled Vimeo split files are already included:

```text
extensions/focusvsr/splits/vimeo_train_900.txt
extensions/focusvsr/splits/vimeo_val_50.txt
extensions/focusvsr/splits/vimeo_test_50.txt
extensions/focusvsr/splits/vimeo_smoke_8.txt
```

## 4. Required Checkpoints

The current local workspace contains the active checkpoints. They are ignored by `.gitignore` to avoid accidental commits.

```text
checkpoints/basicvsrpp_vimeo90k_bi_fixed.pth
checkpoints/focusvsr_risk_lap_realesrgan_best.pth
checkpoints/external/realesrgan/RealESRGAN_x4plus.pth
extensions/focusvsr/runs/checkpoints/cfm_clean/cfm_best.pth
```

If the BasicVSR++ fixed checkpoint must be regenerated:

```bash
mkdir -p checkpoints
curl -L -o checkpoints/basicvsrpp_vimeo90k_bi.pth \
  https://download.openmmlab.com/mmediting/restorers/basicvsr_plusplus/basicvsr_plusplus_c64n7_8x1_300k_vimeo90k_bi_20210305-4ef437e2.pth
python src/basicvsrpp/fix_checkpoint.py \
  --src checkpoints/basicvsrpp_vimeo90k_bi.pth \
  --dst checkpoints/basicvsrpp_vimeo90k_bi_fixed.pth
```

Real-ESRGAN must also be a local file:

```bash
mkdir -p checkpoints/external/realesrgan
curl -L -o checkpoints/external/realesrgan/RealESRGAN_x4plus.pth \
  https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
```

## 5. Smoke Check

Use this to verify code wiring and the final evaluator entry point:

```bash
python -m compileall -q src extensions/focusvsr/focusvsr extensions/focusvsr/scripts extensions/focusvsr/evaluation

python extensions/focusvsr/scripts/eval_all.py \
  --split smoke \
  --methods basicvsrpp,focusvsr_risk_lap_realesrgan \
  --max_clips 8 \
  --bootstrap 1000
```

Expected output:

```text
extensions/focusvsr/runs/tables/vimeo_smoke8_multimetric.csv
extensions/focusvsr/runs/tables/vimeo_smoke8_per_clip_metrics.csv
```

## 6. Full Vimeo Test50 Pipeline

Cache BasicVSR++ backbone outputs:

```bash
python extensions/focusvsr/scripts/run_cache_backbone.py \
  --split test \
  --checkpoint checkpoints/basicvsrpp_vimeo90k_bi_fixed.pth \
  --max_clips 50 \
  --skip-existing
```

Cache candidate outputs:

```bash
python extensions/focusvsr/scripts/run_cache_candidates.py \
  --split test \
  --candidate realesrgan \
  --checkpoint checkpoints/external/realesrgan/RealESRGAN_x4plus.pth \
  --max_clips 50 \
  --skip-existing

python extensions/focusvsr/scripts/run_cache_candidates.py \
  --split test \
  --candidate cfm_clean \
  --checkpoint extensions/focusvsr/runs/checkpoints/cfm_clean/cfm_best.pth \
  --max_clips 50 \
  --skip-existing
```

Run FocusVSR-F:

```bash
python extensions/focusvsr/scripts/run_focusvsr_fidelity.py \
  --split test \
  --candidate realesrgan \
  --max_clips 50

python extensions/focusvsr/scripts/run_focusvsr_fidelity.py \
  --split test \
  --candidate realesrgan \
  --risk-checkpoint checkpoints/focusvsr_risk_lap_realesrgan_best.pth \
  --method-suffix _trained \
  --max_clips 50
```

Run oracle upper bound:

```bash
python extensions/focusvsr/scripts/run_oracle_upper_bound.py \
  --split test \
  --candidate realesrgan \
  --max_clips 50 \
  --out-csv extensions/focusvsr/runs/tables/oracle_upper_bound_test50.csv
```

Run final multimetric evaluation:

```bash
python extensions/focusvsr/evaluation/eval_vimeo_multimetric.py \
  --split test \
  --methods basicvsrpp,realesrgan,cfm_clean,focusvsr_risk_lap_realesrgan,focusvsr_risk_lap_realesrgan_trained \
  --max_clips 50 \
  --bootstrap 10000 \
  --crop_border 8 \
  --out-summary extensions/focusvsr/runs/tables/vimeo_test50_multimetric.csv \
  --out-per-clip extensions/focusvsr/runs/tables/vimeo_test50_per_clip_metrics.csv
```

Expected final files:

```text
extensions/focusvsr/runs/tables/vimeo_test50_multimetric.csv
extensions/focusvsr/runs/tables/vimeo_test50_per_clip_metrics.csv
extensions/focusvsr/runs/tables/oracle_upper_bound_test50.csv
```

## 7. Risk Head Training

Before training, cache train/val BasicVSR++ and Real-ESRGAN outputs:

```bash
python extensions/focusvsr/scripts/run_cache_backbone.py --split train --checkpoint checkpoints/basicvsrpp_vimeo90k_bi_fixed.pth --max_clips 900 --skip-existing
python extensions/focusvsr/scripts/run_cache_backbone.py --split val --checkpoint checkpoints/basicvsrpp_vimeo90k_bi_fixed.pth --max_clips 50 --skip-existing
python extensions/focusvsr/scripts/run_cache_candidates.py --split train --candidate realesrgan --checkpoint checkpoints/external/realesrgan/RealESRGAN_x4plus.pth --max_clips 900 --skip-existing
python extensions/focusvsr/scripts/run_cache_candidates.py --split val --candidate realesrgan --checkpoint checkpoints/external/realesrgan/RealESRGAN_x4plus.pth --max_clips 50 --skip-existing
```

Train the risk head:

```bash
python extensions/focusvsr/scripts/train_risk_head.py \
  --candidate realesrgan \
  --epochs 30 \
  --batch-size 8 \
  --patch-size 64 \
  --lr 1e-4 \
  --build-labels \
  --skip-existing-labels \
  --checkpoint-out checkpoints/focusvsr_risk_lap_realesrgan_best.pth
```

## 8. Mandatory Demo and Page Assets

Render the mandatory REDS-sample and Vimeo-LR demo bundle:

```bash
python extensions/focusvsr/scripts/render_sample_demo_results.py \
  --reds-root data/REDS-sample \
  --vimeo-root data/vimeo-RL \
  --basic-checkpoint checkpoints/basicvsrpp_vimeo90k_bi_fixed.pth \
  --risk-checkpoint checkpoints/focusvsr_risk_lap_realesrgan_best.pth
```

Expected file:

```text
extensions/focusvsr/runs/sample_demo/navigation results.zip
```

Render wild 35fps page videos:

```bash
python extensions/focusvsr/scripts/render_wild35_page_assets.py \
  --only show1,show2,img0115,img0117 \
  --basic-checkpoint checkpoints/basicvsrpp_vimeo90k_bi_fixed.pth \
  --risk-checkpoint checkpoints/focusvsr_risk_lap_realesrgan_best.pth
```

Export Vimeo cherry picks:

```bash
python extensions/focusvsr/scripts/export_vimeo_cherrypicks.py --limit 4
```

The final static page is already mirrored at:

```text
extensions/focusvsr/project_page/index.html
```

Publish the contents of `extensions/focusvsr/project_page/` to the GitHub Pages branch to reproduce the live page.

## 9. Current Final Result Files

These are the authoritative outputs in this workspace:

```text
extensions/focusvsr/runs/tables/vimeo_test50_multimetric.csv
extensions/focusvsr/runs/tables/vimeo_test50_per_clip_metrics.csv
extensions/focusvsr/runs/tables/oracle_upper_bound_test50.csv
extensions/focusvsr/runs/tables/vimeo_smoke8_multimetric.csv
extensions/focusvsr/runs/tables/vimeo_smoke8_per_clip_metrics.csv
extensions/focusvsr/runs/sample_demo/navigation results.zip
extensions/focusvsr/runs/sample_demo/manifest.csv
extensions/focusvsr/project_page/index.html
```

## 10. Notes

- Do not claim global SOTA.
- FID is reported as internal FID-50 only.
- OFTSR and FluxSR remain blocked or optional external candidates, not final output models.
- `archive/` is preserved for traceability, but final reproduction should use only the active paths listed above.
