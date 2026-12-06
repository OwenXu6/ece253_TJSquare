"""Synthetic degradations for the ECE 253 document-restoration project.

All operations run in *linear* light (sRGB decoded), because a shadow multiplies
irradiance and motion blur averages irradiance over the exposure.

  Y_illum    = X * S                    (S: spatially varying shading map)
  Y_motion   = X (*) k                  (k: motion kernel, sums to 1)
  Y_combined = (X * S) (*) k            (shadow first, then blur - per proposal)

Every function returns the image plus a JSON-serialisable parameter dict so the
exact degradation can be reproduced / analysed later.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

LONG_SIDE = 1600  # proposal: unify to long side 1600 px *before* degrading
MOTION_LENGTHS = (5, 11, 21)  # px, at LONG_SIDE resolution
MOTION_ANGLES = (0, 45, 90)  # degrees, counter-clockwise from +x


# ----------------------------------------------------------------- utilities
def srgb_to_linear(u8: np.ndarray) -> np.ndarray:
    x = u8.astype(np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    x = np.clip(lin, 0.0, 1.0)
    y = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    return np.clip(np.round(y * 255.0), 0, 255).astype(np.uint8)


def resize_long_side(img: np.ndarray, long_side: int = LONG_SIDE) -> np.ndarray:
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    if abs(s - 1) < 1e-6:
        return img
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=interp)


# ------------------------------------------------------- illumination (shadow)
def shading_map(h: int, w: int, rng: np.random.Generator, level: str = "mild"):
    """Random occluder shadow + smooth light fall-off.

    level: 'mild' or 'strong' (controls darkness / coverage), so the two
    illumination versions of a page differ in both position and degree.
    """
    strength = rng.uniform(0.5, 0.7) if level == "mild" else rng.uniform(0.75, 0.9)  # linear light
    softness = rng.uniform(0.01, 0.04) * max(h, w)  # gaussian sigma, px
    shape = rng.choice(["ellipse", "polygon", "band"])
    mask = np.zeros((h, w), np.float32)
    cx, cy = rng.uniform(0.15, 0.85) * w, rng.uniform(0.15, 0.85) * h
    scale = (0.25 if level == "mild" else 0.4) * min(h, w)
    if shape == "ellipse":
        ax = (int(scale * rng.uniform(0.6, 1.4)), int(scale * rng.uniform(0.4, 1.0)))
        ang = float(rng.uniform(0, 180))
        cv2.ellipse(mask, (int(cx), int(cy)), ax, ang, 0, 360, 1.0, -1)
        geo = {"center": [cx, cy], "axes": list(ax), "angle_deg": ang}
    elif shape == "polygon":  # irregular occluder (hand / phone / object)
        n = int(rng.integers(5, 9))
        th = np.sort(rng.uniform(0, 2 * np.pi, n))
        r = scale * rng.uniform(0.5, 1.3, n)
        pts = np.stack([cx + r * np.cos(th), cy + r * np.sin(th)], 1).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1.0)
        geo = {"vertices": pts.tolist()}
    else:  # straight-edged shadow band entering from one side (e.g. phone edge)
        ang = rng.uniform(0, np.pi)
        nx, ny = math.cos(ang), math.sin(ang)
        off = rng.uniform(-0.3, 0.3) * min(h, w)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        d = (xx - w / 2) * nx + (yy - h / 2) * ny - off
        mask = (d > 0).astype(np.float32)
        geo = {"normal_angle_rad": float(ang), "offset_px": float(off)}
    mask = cv2.GaussianBlur(mask, (0, 0), softness)

    # smooth global fall-off (lamp not centred over the page)
    g_amp = rng.uniform(0.05, 0.2) if level == "mild" else rng.uniform(0.15, 0.35)
    g_ang = rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = ((xx / w - 0.5) * math.cos(g_ang) + (yy / h - 0.5) * math.sin(g_ang)) + 0.5
    falloff = 1.0 - g_amp * np.clip(t, 0, 1)

    # shadows are usually slightly bluish (sky/ambient fill) -> per-channel tint (BGR)
    tint = np.array([1.0, 1.0 - rng.uniform(0, 0.04), 1.0 - rng.uniform(0, 0.08)], np.float32)
    S = falloff[..., None] * (1.0 - strength * mask[..., None] * (2 - tint))
    S = np.clip(S, 0.05, 1.0).astype(np.float32)
    params = {
        "type": "illumination", "level": level, "shape": str(shape), "geometry": geo,
        "strength": float(strength), "softness_sigma_px": float(softness),
        "falloff_amp": float(g_amp), "falloff_angle_rad": float(g_ang),
        "tint_bgr": tint.tolist(),
    }
    return S, params


# --------------------------------------------------------------- motion blur
def linear_motion_kernel(length: int, angle_deg: float) -> np.ndarray:
    """Anti-aliased straight-line PSF of the given length (px) and angle."""
    size = length if length % 2 == 1 else length + 1
    k = np.zeros((size, size), np.float32)
    c = (size - 1) / 2
    a = math.radians(angle_deg)
    n = max(4 * length, 8)
    for t in np.linspace(-(length - 1) / 2, (length - 1) / 2, n):
        x, y = c + t * math.cos(a), c - t * math.sin(a)  # image y axis points down
        x0, y0 = int(math.floor(x)), int(math.floor(y))
        fx, fy = x - x0, y - y0
        for dx, dy, wgt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                            (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            if 0 <= x0 + dx < size and 0 <= y0 + dy < size:
                k[y0 + dy, x0 + dx] += wgt
    return k / k.sum()


def trajectory_motion_kernel(rng: np.random.Generator, size: int = 25,
                             anxiety: float | None = None, n_steps: int = 2000,
                             max_len: float | None = None, exposure: float = 1.0):
    """Random camera-shake PSF (Boracchi & Foi, IEEE TIP 2012 trajectory model).

    Optional extension beyond the proposal's straight-line kernels; used to test
    whether a method only works for linear blur.
    """
    anxiety = rng.uniform(0, 1) * 0.005 if anxiety is None else anxiety
    # path length comparable to the proposal's linear kernels (5-21 px)
    max_len = float(rng.uniform(8, 24)) if max_len is None else max_len
    centripetal, prob_big, gauss = 0.7 * rng.uniform(0, 1), 0.2 * rng.uniform(0, 1), 10 * rng.uniform(0, 1)
    v = np.exp(1j * rng.uniform(0, 2 * np.pi))
    v = v * max_len / (n_steps - 1)
    x = np.zeros(n_steps, complex)
    for t in range(n_steps - 1):
        shake = 2 * v * (rng.uniform() < prob_big * anxiety)
        dv = (-centripetal * x[t] + gauss * (rng.normal() + 1j * rng.normal())
              - shake) * anxiety * max_len / (n_steps - 1)
        v = v + dv
        v = v / abs(v) * max_len / (n_steps - 1)
        x[t + 1] = x[t] + v
    x = x[: max(2, int(n_steps * exposure))]
    x = x - x.mean()
    ext = max(np.abs(x.real).max(), np.abs(x.imag).max()) * 2 + 1
    if ext > size - 2:
        x = x * (size - 2) / ext
    k = np.zeros((size, size), np.float32)
    c = (size - 1) / 2
    for p in x:
        px, py = c + p.real, c + p.imag
        x0, y0 = int(math.floor(px)), int(math.floor(py))
        fx, fy = px - x0, py - y0
        for dx, dy, wgt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                            (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            if 0 <= x0 + dx < size and 0 <= y0 + dy < size:
                k[y0 + dy, x0 + dx] += wgt
    k /= k.sum()
    params = {"type": "motion_trajectory", "anxiety": float(anxiety), "max_len_px": max_len,
              "exposure": exposure, "kernel_size": size}
    return k, params


def convolve(lin: np.ndarray, k: np.ndarray) -> np.ndarray:
    # cv2.filter2D computes correlation -> flip kernel for true convolution
    return cv2.filter2D(lin, -1, cv2.flip(k, -1), borderType=cv2.BORDER_REPLICATE)


# ------------------------------------------------------------- public API
def apply_illumination(clean_u8, rng, level="mild"):
    lin = srgb_to_linear(clean_u8)
    S, p = shading_map(*lin.shape[:2], rng, level)
    return linear_to_srgb(lin * S), p, S


def apply_motion(clean_u8, length, angle_deg):
    k = linear_motion_kernel(length, angle_deg)
    out = linear_to_srgb(convolve(srgb_to_linear(clean_u8), k))
    return out, {"type": "motion_linear", "length_px": length, "angle_deg": angle_deg,
                 "kernel": k.round(6).tolist()}


def apply_combined(clean_u8, S, illum_params, length, angle_deg):
    k = linear_motion_kernel(length, angle_deg)
    out = linear_to_srgb(convolve(srgb_to_linear(clean_u8) * S, k))
    return out, {"type": "combined", "order": "illumination_then_motion",
                 "illumination": illum_params,
                 "motion": {"length_px": length, "angle_deg": angle_deg,
                            "kernel": k.round(6).tolist()}}
