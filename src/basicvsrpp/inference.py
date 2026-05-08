"""BasicVSR++ inference on a 7-frame LR clip → 7 HR frames."""
import numpy as np
import torch


def infer_clip(lr_frames: list, model: torch.nn.Module,
               device: torch.device) -> list:
    """
    Run BasicVSR++ on one clip.

    Args:
        lr_frames: list of 7 uint8 RGB numpy arrays, shape (H, W, 3)
        model:     BasicVSR++ model in eval mode
        device:    torch device

    Returns:
        list of 7 uint8 RGB numpy arrays, shape (4H, 4W, 3)
    """
    frames_np = np.stack(lr_frames, axis=0).astype(np.float32) / 255.0
    t = torch.from_numpy(frames_np).permute(0, 3, 1, 2)  # (T, C, H, W)
    t = t.unsqueeze(0).to(device)                         # (1, T, C, H, W)

    with torch.no_grad():
        output = model(t)  # (1, T, C, 4H, 4W)

    output = output.squeeze(0).permute(0, 2, 3, 1).cpu().numpy()  # (T, 4H, 4W, C)
    output = np.clip(output * 255.0, 0, 255).astype(np.uint8)
    return [output[i] for i in range(output.shape[0])]
