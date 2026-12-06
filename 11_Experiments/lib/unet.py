"""Compact U-Net for illumination correction (Wenpeng Xu).

Variants (proposal + ablations):
  gain_b_s   gain field bounded to [1,4], TV-regularised and Gaussian-smoothed   <- main method
  gain_ub_s  unbounded gain (softplus), smoothed                                   (ablation: bound)
  gain_b_ns  bounded gain, no TV / no smoothing                                     (ablation: smoothing)
  direct     same backbone predicts the corrected image directly at full res        (ablation: gain vs direct)
Gain variants: the network sees the page at 512 px long side and predicts a low-res gain
field that is upsampled and multiplied with the FULL-RESOLUTION input, so stroke geometry
is never resampled by the network.
"""
from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT = os.path.join(EXP, "runs", "unet")
NET_LONG = 512
GAIN_MAX = 4.0
SMOOTH_SIGMA = 2.0  # px at network resolution


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, ch=(16, 32, 64, 128)):
        super().__init__()
        self.enc = nn.ModuleList([block(1, ch[0])] + [block(ch[i], ch[i + 1]) for i in range(len(ch) - 1)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(len(ch) - 1))])
        self.dec = nn.ModuleList([block(2 * ch[i], ch[i]) for i in reversed(range(len(ch) - 1))])
        self.head = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for up, dec in zip(self.up, self.dec):
            x = up(x)
            s = skips.pop()
            x = dec(torch.cat([x[..., :s.shape[-2], :s.shape[-1]], s], 1))
        return self.head(x)


def gauss_kernel(sigma, device):
    r = int(3 * sigma)
    t = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-t ** 2 / (2 * sigma ** 2))
    return k / k.sum()


def smooth(g, sigma=SMOOTH_SIGMA):
    k = gauss_kernel(sigma, g.device)
    r = len(k) // 2
    g = F.conv2d(F.pad(g, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(g, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))


def pad16(x):
    h, w = x.shape[-2:]
    H, W = (h + 15) // 16 * 16, (w + 15) // 16 * 16
    return F.pad(x, (0, W - w, 0, H - h), mode="replicate"), (h, w)


def gain_from(net, variant, y_full):
    """y_full: (B,1,H,W) in [0,1]. Returns gain at full res (B,1,H,W)."""
    H, W = y_full.shape[-2:]
    s = NET_LONG / max(H, W)
    # area downsampling is not implemented on MPS for non-integer factors -> do it on CPU (small tensor)
    y_small = F.interpolate(y_full.cpu(), size=(max(16, round(H * s)), max(16, round(W * s))), mode="area").to(y_full.device)
    xp, (h, w) = pad16(y_small)
    o = net(xp)[..., :h, :w]
    if variant == "gain_ub_s":
        g = F.softplus(o) + 1e-3
    else:
        g = 1.0 + (GAIN_MAX - 1.0) * torch.sigmoid(o)
    if variant != "gain_b_ns":
        g = smooth(g)
    return F.interpolate(g, size=(H, W), mode="bilinear", align_corners=False), g


def forward_variant(net, variant, y):
    if variant == "direct":
        xp, (h, w) = pad16(y)
        return torch.sigmoid(net(xp)[..., :h, :w]), None
    g_full, g_low = gain_from(net, variant, y)
    return torch.clamp(g_full * y, 0, 1), g_low


_CACHE = {}


def load(ckpt, device="mps"):
    if ckpt not in _CACHE:
        d = torch.load(os.path.join(CKPT, ckpt, "best.pth"), map_location="cpu")
        net = UNet()
        net.load_state_dict(d["state_dict"])
        _CACHE.clear()
        _CACHE[ckpt] = (net.to(device).eval(), d["variant"])
    return _CACHE[ckpt]


@torch.no_grad()
def apply(y: np.ndarray, ckpt: str, device="mps") -> np.ndarray:
    net, variant = load(ckpt, device)
    t = torch.from_numpy(y)[None, None].to(device)
    out, _ = forward_variant(net, variant, t)
    return out[0, 0].float().cpu().numpy()
