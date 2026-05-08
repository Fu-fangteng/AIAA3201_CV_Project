"""Load BasicVSR++ from basicsr and optionally from a local checkpoint."""
import torch
from pathlib import Path


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_basicvsrpp(ckpt_path: str = None, device: torch.device = None) -> torch.nn.Module:
    """
    Build BasicVSR++ model.

    Args:
        ckpt_path: path to .pth weights file. If None, downloads pretrained
                   BasicVSR++_Vimeo90K_BIx4 weights from BasicSR model zoo.
        device:    target device (auto-detected if None)

    Returns:
        model in eval mode on device
    """
    from basicsr.archs.basicvsrpp_arch import BasicVSRPlusPlus

    if device is None:
        device = get_device()

    model = BasicVSRPlusPlus(
        mid_channels=64,
        num_blocks=7,
        is_low_res_input=True,
        spynet_path=None,
    )

    if ckpt_path is None:
        url = (
            "https://download.openmmlab.com/mmediting/restorers/basicvsr_plusplus/"
            "basicvsr_plusplus_c64n7_8x1_600k_reds4_20210217-db622b2f.pth"
        )
        cache = Path("checkpoints/basicvsrpp_pretrained.pth")
        if not cache.exists():
            import urllib.request
            cache.parent.mkdir(exist_ok=True)
            print(f"Downloading BasicVSR++ weights → {cache}")
            urllib.request.urlretrieve(url, cache)
        ckpt_path = str(cache)

    state = torch.load(ckpt_path, map_location=device)
    if "params_ema" in state:
        state = state["params_ema"]
    elif "params" in state:
        state = state["params"]
    model.load_state_dict(state, strict=True)
    model.eval()
    return model.to(device)
