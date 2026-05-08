"""
Conditional Flow Matching U-Net.

Input:  concat([x_t, c], dim=1)  ->  6 channels  (x_t = noisy image, c = LR bicubic upscaled)
Output: velocity field v_theta(x_t, t, c), shape (B, 3, H, W)

Architecture: 4-level U-Net, FiLM time conditioning at every ResBlock,
self-attention only at bottleneck. ~15M parameters.
"""
import math
import torch
import torch.nn as nn


class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim: int = 256):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device) / (half - 1)
        )
        args = t[:, None] * freqs[None]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class TimeEmbedding(nn.Module):
    def __init__(self, model_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            SinusoidalEmbedding(256),
            nn.Linear(256, model_dim),
            nn.SiLU(),
            nn.Linear(model_dim, model_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.net(t)  # (B, model_dim)


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_dim: int = 512):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.film_scale = nn.Linear(time_dim, out_ch)
        self.film_shift = nn.Linear(time_dim, out_ch)
        self.act = nn.SiLU()
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(x))
        h = self.conv1(h)
        scale = self.film_scale(t_emb)[:, :, None, None]
        shift = self.film_shift(t_emb)[:, :, None, None]
        h = self.act(self.norm2(h)) * (1 + scale) + shift
        h = self.conv2(h)
        return h + self.skip(x)


class SelfAttention(nn.Module):
    def __init__(self, ch: int, heads: int = 8):
        super().__init__()
        self.norm = nn.LayerNorm(ch)
        self.attn = nn.MultiheadAttention(ch, heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        flat = x.permute(0, 2, 3, 1).reshape(B, H * W, C)
        flat = self.norm(flat)
        out, _ = self.attn(flat, flat, flat)
        return x + out.reshape(B, H, W, C).permute(0, 3, 1, 2)


class CFMUNet(nn.Module):
    """Conditional Flow Matching U-Net (~15M params)."""

    def __init__(self, time_dim: int = 512):
        super().__init__()
        self.time_emb = TimeEmbedding(time_dim)

        # Encoder
        self.enc0 = nn.Conv2d(6, 64, 3, padding=1)       # 6 = concat(x_t, c)
        self.enc1a = ResBlock(64, 64, time_dim)
        self.enc1b = ResBlock(64, 64, time_dim)
        self.down1 = nn.Conv2d(64, 128, 4, stride=2, padding=1)

        self.enc2a = ResBlock(128, 128, time_dim)
        self.enc2b = ResBlock(128, 128, time_dim)
        self.down2 = nn.Conv2d(128, 256, 4, stride=2, padding=1)

        self.enc3a = ResBlock(256, 256, time_dim)
        self.enc3b = ResBlock(256, 256, time_dim)
        self.down3 = nn.Conv2d(256, 512, 4, stride=2, padding=1)

        self.enc4a = ResBlock(512, 512, time_dim)
        self.enc4b = ResBlock(512, 512, time_dim)
        self.down4 = nn.Conv2d(512, 512, 4, stride=2, padding=1)

        # Bottleneck
        self.bot1 = ResBlock(512, 512, time_dim)
        self.bot_attn = SelfAttention(512, heads=8)
        self.bot2 = ResBlock(512, 512, time_dim)

        # Decoder
        self.up4 = nn.ConvTranspose2d(512, 512, 4, stride=2, padding=1)
        self.dec4a = ResBlock(1024, 512, time_dim)
        self.dec4b = ResBlock(512, 512, time_dim)

        self.up3 = nn.ConvTranspose2d(512, 256, 4, stride=2, padding=1)
        self.dec3a = ResBlock(512, 256, time_dim)
        self.dec3b = ResBlock(256, 256, time_dim)

        self.up2 = nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1)
        self.dec2a = ResBlock(256, 128, time_dim)
        self.dec2b = ResBlock(128, 128, time_dim)

        self.up1 = nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1)
        self.dec1a = ResBlock(128, 64, time_dim)
        self.dec1b = ResBlock(64, 64, time_dim)

        self.out_conv = nn.Conv2d(64, 3, 1)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor,
                c: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_t: (B, 3, H, W) noisy image at time t
            t:   (B,) float in [0, 1]
            c:   (B, 3, H, W) LR bicubic-upscaled condition
        Returns:
            velocity: (B, 3, H, W)
        """
        t_emb = self.time_emb(t)
        inp = torch.cat([x_t, c], dim=1)                  # (B, 6, H, W)

        f0 = self.enc0(inp)
        f1 = self.enc1b(self.enc1a(f0, t_emb), t_emb)
        f2 = self.enc2b(self.enc2a(self.down1(f1), t_emb), t_emb)
        f3 = self.enc3b(self.enc3a(self.down2(f2), t_emb), t_emb)
        f4 = self.enc4b(self.enc4a(self.down3(f3), t_emb), t_emb)
        bot = self.down4(f4)

        bot = self.bot2(self.bot_attn(self.bot1(bot, t_emb)), t_emb)

        d4 = self.up4(bot)
        d4 = self.dec4b(self.dec4a(torch.cat([d4, f4], 1), t_emb), t_emb)

        d3 = self.up3(d4)
        d3 = self.dec3b(self.dec3a(torch.cat([d3, f3], 1), t_emb), t_emb)

        d2 = self.up2(d3)
        d2 = self.dec2b(self.dec2a(torch.cat([d2, f2], 1), t_emb), t_emb)

        d1 = self.up1(d2)
        d1 = self.dec1b(self.dec1a(torch.cat([d1, f1], 1), t_emb), t_emb)

        return self.out_conv(d1)
