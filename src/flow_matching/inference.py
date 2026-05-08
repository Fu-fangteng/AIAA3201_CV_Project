"""
CFM inference: Euler ODE + sliding-window patch assembly for full-image SR.

Usage:
    from flow_matching.inference import cfm_upscale
    hr_image = cfm_upscale(lr_frame_rgb, model, device, steps=50)
"""
import numpy as np
import torch


def euler_ode(model: torch.nn.Module, x0: torch.Tensor, c: torch.Tensor,
              steps: int = 50) -> torch.Tensor:
    """
    Euler integration from t=0 to t=1.

    Args:
        x0: (B, 3, H, W) initial noise
        c:  (B, 3, H, W) condition (LR bicubic upscaled)
    Returns:
        x1: (B, 3, H, W) estimated HR
    """
    x = x0.clone()
    dt = 1.0 / steps
    t_vals = torch.linspace(0.0, 1.0 - dt, steps, device=x0.device)

    for t_val in t_vals:
        t = torch.full((x.shape[0],), t_val.item(), device=x.device)
        with torch.no_grad():
            v = model(x, t, c)
        x = x + v * dt

    return x


def _gaussian_weights(patch_size: int, sigma: float,
                      device: torch.device) -> torch.Tensor:
    """2-D Gaussian weight mask for blending overlapping patches."""
    ax = torch.arange(patch_size, dtype=torch.float32, device=device)
    cx = patch_size / 2.0 - 0.5
    g1 = torch.exp(-((ax - cx) ** 2) / (2 * sigma ** 2))
    return torch.outer(g1, g1)  # (P, P)


def cfm_upscale(lr_frame_rgb: np.ndarray, model: torch.nn.Module,
                device: torch.device, scale: int = 4,
                patch_size: int = 64, stride: int = 32,
                steps: int = 50, batch_size: int = 64) -> np.ndarray:
    """
    Upscale one LR frame via CFM with sliding-window patch inference.

    All patches are processed in batches through a single euler_ode call,
    which is ~N_patches times faster than the single-patch loop.

    Args:
        lr_frame_rgb: uint8 RGB (H, W, 3)
        model:        CFMUNet in eval mode
        device:       torch device
        scale:        upscale factor
        patch_size:   HR patch size
        stride:       sliding window stride in HR coords
        steps:        Euler ODE steps
        batch_size:   number of patches per forward-pass batch (tune for VRAM)

    Returns:
        HR frame: uint8 RGB (scale*H, scale*W, 3)
    """
    import cv2
    model.eval()
    H, W = lr_frame_rgb.shape[:2]
    HR_H, HR_W = H * scale, W * scale

    cond_np = lr_frame_rgb.astype(np.float32) / 255.0
    cond_hr = cv2.resize(cond_np, (HR_W, HR_H), interpolation=cv2.INTER_CUBIC)
    cond_t = torch.from_numpy(cond_hr).permute(2, 0, 1).to(device)  # (3, HR_H, HR_W)

    weights_map = torch.zeros(3, HR_H, HR_W, device=device)
    output_map  = torch.zeros(3, HR_H, HR_W, device=device)
    sigma  = patch_size / 4.0
    patch_w  = _gaussian_weights(patch_size, sigma, device)
    patch_w3 = patch_w.unsqueeze(0).expand(3, -1, -1)  # (3, P, P)

    tops  = sorted(set(list(range(0, HR_H - patch_size + 1, stride)) + [HR_H - patch_size]))
    lefts = sorted(set(list(range(0, HR_W - patch_size + 1, stride)) + [HR_W - patch_size]))
    positions = [(t, l) for t in tops for l in lefts]

    # Collect all condition patches, then process in batches
    for batch_start in range(0, len(positions), batch_size):
        batch_pos = positions[batch_start: batch_start + batch_size]
        B = len(batch_pos)

        c_batch = torch.stack(
            [cond_t[:, t:t+patch_size, l:l+patch_size] for t, l in batch_pos]
        )  # (B, 3, P, P)
        x0 = torch.randn(B, 3, patch_size, patch_size, device=device)

        x1 = euler_ode(model, x0, c_batch, steps=steps)  # (B, 3, P, P)
        x1 = torch.clamp(x1, 0, 1)

        for i, (top, left) in enumerate(batch_pos):
            output_map[:, top:top+patch_size, left:left+patch_size] += x1[i] * patch_w3
            weights_map[:, top:top+patch_size, left:left+patch_size] += patch_w3

    hr_t = (output_map / weights_map.clamp(min=1e-6)).clamp(0, 1)
    return (hr_t.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
