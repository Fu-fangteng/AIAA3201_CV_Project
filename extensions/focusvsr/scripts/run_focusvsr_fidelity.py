from __future__ import annotations

from pathlib import Path
import sys
_FOCUSVSR_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _FOCUSVSR_ROOT.parents[1]
for _p in (str(_FOCUSVSR_ROOT), str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


import argparse
from pathlib import Path
from tqdm import tqdm

from focusvsr.data.splits import read_split, resolve_split
from focusvsr.fusion.laplacian_residual import heuristic_alpha, laplacian_y_residual_fusion, residual_heatmap
from focusvsr.fusion.risk_features import build_risk_features_numpy, to_tensor_chw
from focusvsr.fusion.risk_head import RiskHead
from focusvsr.utils.cache import cached_indices, read_cached_frame, write_cached_frame
from focusvsr.utils.image_io import write_rgb

import torch


def load_risk_head(path: str | None, max_alpha: float):
    if not path:
        return None, None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(path, map_location=device)
    state = payload.get("model", payload) if isinstance(payload, dict) else payload
    model = RiskHead(in_channels=15, max_alpha=float(payload.get("max_alpha", max_alpha)) if isinstance(payload, dict) else max_alpha)
    model.load_state_dict(state)
    model.to(device).eval()
    return model, device


def predict_alpha(model, device, base, cand, max_alpha: float):
    if model is None:
        return heuristic_alpha(base, cand, max_alpha=max_alpha)
    feats = to_tensor_chw(build_risk_features_numpy(base, cand, max_alpha=max_alpha)).unsqueeze(0).to(device)
    with torch.no_grad():
        alpha, _, _ = model(feats)
    return alpha.squeeze(0).squeeze(0).detach().cpu().numpy().astype("float32")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--candidate", default="realesrgan")
    ap.add_argument("--base-root", default=None)
    ap.add_argument("--candidate-root", default=None)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--alpha-root", default=None)
    ap.add_argument("--max_clips", "--max-clips", type=int, default=None)
    ap.add_argument("--start-index", type=int, default=0)
    ap.add_argument("--detail-sigma", type=float, default=1.1)
    ap.add_argument("--tau-y", type=float, default=10/255)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--max-alpha", type=float, default=0.5)
    ap.add_argument("--chroma-weight", type=float, default=0.0)
    ap.add_argument("--risk-checkpoint", default=None)
    ap.add_argument("--method-suffix", default="")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()
    split_path = resolve_split(args.split)
    split_name = args.split if args.split in {"train", "val", "test", "smoke"} else split_path.stem
    clips = read_split(split_path, args.max_clips, start_index=args.start_index)
    base_root = Path(args.base_root or f"extensions/focusvsr/runs/cache/{split_name}/basicvsrpp")
    cand_root = Path(args.candidate_root or f"extensions/focusvsr/runs/cache/{split_name}/{args.candidate}")
    method = f"focusvsr_risk_lap_{args.candidate}{args.method_suffix}"
    out_root = Path(args.out_root or f"extensions/focusvsr/runs/cache/{split_name}/{method}")
    alpha_root = Path(args.alpha_root or f"extensions/focusvsr/runs/figures/{split_name}/{method}_alpha")
    risk_head, risk_device = load_risk_head(args.risk_checkpoint, args.max_alpha)
    for clip in tqdm(clips, desc=method):
        indices = sorted(set(cached_indices(base_root, clip)).intersection(cached_indices(cand_root, clip))) or [4]
        for idx in indices:
            out_path = out_root / clip / f"im{idx}.png"
            if args.skip_existing and out_path.exists():
                continue
            b = read_cached_frame(base_root, clip, idx)
            g = read_cached_frame(cand_root, clip, idx)
            alpha = predict_alpha(risk_head, risk_device, b, g, args.max_alpha)
            pred = laplacian_y_residual_fusion(b, g, alpha=alpha, detail_sigma=args.detail_sigma, tau_y=args.tau_y, beta=args.beta, max_alpha=args.max_alpha, chroma_weight=args.chroma_weight)
            write_cached_frame(out_root, clip, idx, pred)
            if idx == 4:
                write_rgb(alpha_root / clip / "im4.png", residual_heatmap(b, pred))
    print(f"Saved: {out_root}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
