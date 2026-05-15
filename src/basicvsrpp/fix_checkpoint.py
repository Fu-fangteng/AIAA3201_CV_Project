"""
fix_checkpoint.py -- Convert OpenMMLab BasicVSR++ checkpoint to basicsr 1.4.2 format.

The OpenMMLab checkpoint has two structural differences vs basicsr 1.4.2:
  1. All weights wrapped under 'generator.' prefix (GAN training format)
  2. SpyNet inner layers: checkpoint uses dense indices (0,1,2,3,4) with a .conv.
     wrapper, but basicsr's Sequential skips activation indices → (0,2,4,6,8)
     and stores weights directly without .conv.

Usage (run on HPC in vsr_project/ directory):
    python src/basicvsrpp/fix_checkpoint.py \
        --src checkpoints/basicvsrpp_vimeo90k_bi.pth \
        --dst checkpoints/basicvsrpp_vimeo90k_bi_fixed.pth
"""
import argparse
import re
import sys
import torch


def remap_key(key: str) -> str | None:
    # Drop non-model entries
    if key == "step_counter":
        return None

    # 1. Strip 'generator.' prefix
    if key.startswith("generator."):
        key = key[len("generator."):]

    # 2. SpyNet inner layers:
    #    checkpoint: spynet.basic_module.X.basic_module.Y.conv.(weight|bias)
    #    model:      spynet.basic_module.X.basic_module.(Y*2).(weight|bias)
    #    (Y*2 maps dense conv indices 0-4 to Sequential slots 0,2,4,6,8)
    def _spynet_reindex(m: re.Match) -> str:
        outer = m.group(1)
        inner = int(m.group(2)) * 2   # dense → sparse (skip activation slots)
        param = m.group(3)
        return f"spynet.basic_module.{outer}.basic_module.{inner}.{param}"

    key = re.sub(
        r"spynet\.basic_module\.(\d+)\.basic_module\.(\d+)\.conv\.(weight|bias)",
        _spynet_reindex,
        key,
    )

    # 3. Upsample layers renamed in basicsr 1.4.2
    key = key.replace("upsample1.upsample_conv.", "upconv1.")
    key = key.replace("upsample2.upsample_conv.", "upconv2.")

    return key


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help="Source checkpoint path")
    parser.add_argument("--dst", required=True, help="Output checkpoint path")
    args = parser.parse_args()

    print(f"Loading: {args.src}")
    raw = torch.load(args.src, map_location="cpu")

    # Unwrap common checkpoint containers
    if isinstance(raw, dict) and "state_dict" in raw:
        src_sd = raw["state_dict"]
    elif isinstance(raw, dict) and "params" in raw:
        src_sd = raw["params"]
    else:
        src_sd = raw

    dst_sd = {}
    skipped = []
    for k, v in src_sd.items():
        new_k = remap_key(k)
        if new_k is None:
            skipped.append(k)
            continue
        dst_sd[new_k] = v

    print(f"Keys remapped : {len(dst_sd)}")
    print(f"Keys skipped  : {skipped}")
    print(f"Sample keys   : {list(dst_sd.keys())[:5]}")

    torch.save(dst_sd, args.dst)
    print(f"Saved: {args.dst}")


if __name__ == "__main__":
    main()
