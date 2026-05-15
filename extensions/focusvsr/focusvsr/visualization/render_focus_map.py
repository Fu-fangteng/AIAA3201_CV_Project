from __future__ import annotations

import argparse
from focusvsr.fusion.laplacian_residual import residual_heatmap
from focusvsr.utils.image_io import read_rgb, write_rgb


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument("--base", required=True); ap.add_argument("--fused", required=True); ap.add_argument("--out", required=True)
    args=ap.parse_args(); write_rgb(args.out, residual_heatmap(read_rgb(args.base), read_rgb(args.fused))); return 0

if __name__ == "__main__": raise SystemExit(main())
