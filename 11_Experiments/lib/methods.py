"""Restoration methods (all take / return grayscale float32 [0,1], sRGB-encoded).

Illumination (Wenpeng Xu):  illum_morph  (classical)        U-Net: see unet.py
Motion blur  (Da Zhou):     wiener + psf_search (classical) mprnet (learned)
"""
from __future__ import annotations

import math
import os

import cv2
import numpy as np

from common import DATA, delin, lin
import degrade as _dg

# ============================================================== illumination
def illum_morph(y, close=61, sigma=7.0, c=0.98, eps=0.05):
    """Morphological background normalisation (proposal eq. 2):
       B = Gauss(Closing(Y, close x close)),  I_C = clip(c * Y / max(B, eps), 0, 1)."""
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (close, close))
    b = cv2.morphologyEx(y, cv2.MORPH_CLOSE, k)
    b = cv2.GaussianBlur(b, (0, 0), sigma)
    return np.clip(c * y / np.maximum(b, eps), 0, 1).astype(np.float32)


# ================================================================ motion blur
def line_psf(length, angle):
    if length <= 1:
        return np.ones((1, 1), np.float32)
    return _dg.linear_motion_kernel(int(length), float(angle))


def _psf2otf(psf, shape):
    pad = np.zeros(shape, np.float32)
    kh, kw = psf.shape
    pad[:kh, :kw] = psf
    pad = np.roll(pad, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    return np.fft.rfft2(pad)


def _edgetaper(x, psf):
    """MATLAB-style edgetaper: blend image borders with a blurred (circular) copy so the
    periodic FFT assumption does not create ringing at page borders."""
    h, w = x.shape
    H = _psf2otf(psf, (h, w))
    blurred = np.fft.irfft2(np.fft.rfft2(x) * H, s=(h, w)).astype(np.float32)
    def win(n, r):  # Hann ramp of width r (≈ 2x PSF extent) at both ends
        a = np.ones(n, np.float32)
        r = max(1, min(r, n // 2))
        ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(r) + 0.5) / r)
        a[:r], a[n - r:] = ramp, ramp[::-1]
        return a
    wy = win(h, 2 * psf.shape[0])
    wx = win(w, 2 * psf.shape[1])
    alpha = np.outer(wy, wx)
    return alpha * x + (1 - alpha) * blurred


def wiener(y, psf, lam=1e-2, boundary="reflect", pad=None):
    """Regularised Wiener deconvolution in linear light (proposal eq. 3).
    boundary: 'none' (plain circular FFT), 'reflect' (reflection padding), 'taper' (reflect + edgetaper)."""
    x = lin(y)
    p = pad if pad is not None else max(32, 2 * max(psf.shape))
    if boundary in ("reflect", "taper"):
        x = cv2.copyMakeBorder(x, p, p, p, p, cv2.BORDER_REFLECT)
        if boundary == "taper":
            x = _edgetaper(x, psf)
    h, w = x.shape
    H = _psf2otf(psf, (h, w))
    X = np.conj(H) / (np.abs(H) ** 2 + lam) * np.fft.rfft2(x)
    out = np.fft.irfft2(X, s=(h, w)).astype(np.float32)
    if boundary in ("reflect", "taper"):
        out = out[p:-p, p:-p]
    return delin(out)


PSF_LENGTHS = (5, 9, 15, 21, 31)  # proposal grid. Identity is NOT a candidate: Tesseract gives blurred,
#   hallucinated text higher confidence than deconvolved text (observed on validation), so the
#   "do not deblur" option would always win.
PSF_ANGLES = (0, 30, 60, 90, 120, 150)  # line PSFs are symmetric -> 0..150 covers all directions


def text_crop_box(shape, frac_w=0.6, frac_h=0.35):
    """Predefined text crop: centred, 60 % width x 35 % height of the page."""
    h, w = shape
    cw, ch = int(w * frac_w), int(h * frac_h)
    return (w - cw) // 2, (h - ch) // 2, cw, ch


def ocr_confidence(x01, lang="eng"):
    """Expected number of correct words: sum of word confidences (len>=2, alphabetic) / 100.
    Empty recognition -> 0 (lowest score)."""
    import pytesseract
    from common import to_u8
    d = pytesseract.image_to_data(to_u8(x01), lang=lang, config="--oem 1 --psm 6",
                                  output_type=pytesseract.Output.DICT)
    s = 0.0
    for t, c in zip(d["text"], d["conf"]):
        t = t.strip()
        try:
            c = float(c)
        except ValueError:
            continue
        if c > 0 and len(t) >= 2 and sum(ch.isalpha() for ch in t) >= 0.6 * len(t):
            s += c / 100.0
    return s


def psf_search(y, lam=1e-2, boundary="reflect", lang="eng", lengths=PSF_LENGTHS, angles=PSF_ANGLES):
    """Blind line-PSF selection by OCR confidence on the predefined crop (no clean target,
    no true-kernel metadata). Returns (best_length, best_angle, scores)."""
    x0, y0, cw, ch = text_crop_box(y.shape)
    m = 40  # context margin so deconvolution borders do not touch the scored crop
    xa, ya = max(0, x0 - m), max(0, y0 - m)
    crop = y[ya:y0 + ch + m, xa:x0 + cw + m]
    scores = {}
    for L in lengths:
        for A in (angles if L > 1 else (0,)):
            r = crop if L <= 1 else wiener(crop, line_psf(L, A), lam, boundary)
            r = r[y0 - ya:y0 - ya + ch, x0 - xa:x0 - xa + cw]
            scores[(L, A)] = ocr_confidence(r, lang)
    best = max(scores, key=lambda k: (scores[k], -k[0]))  # ties -> shorter kernel
    return best[0], best[1], scores


def wiener_blind(y, lam=1e-2, boundary="reflect", lang="eng"):
    L, A, _ = psf_search(y, lam, boundary, lang)
    return (y if L <= 1 else wiener(y, line_psf(L, A), lam, boundary)), {"psf_len": L, "psf_angle": A}


# ===================================================================== MPRNet
_MPR = {}


def load_mprnet(weights=None, device="mps"):
    import sys
    import torch
    key = (weights, device)
    if key not in _MPR:
        sys.path.insert(0, os.path.join(DATA, "third_party/MPRNet"))
        from MPRNet import MPRNet
        m = MPRNet()
        ck = torch.load(weights or os.path.join(DATA, "raw/mprnet_weights/model_deblurring.pth"), map_location="cpu")
        sd = ck.get("state_dict", ck)
        m.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()})
        _MPR.clear()
        _MPR[key] = m.to(device).eval()
    return _MPR[key]


def mprnet(y, weights=None, tile=512, overlap=64, device="mps"):
    """Tiled MPRNet inference with linear blending (full pages do not fit in 16 GB).
    Gray input replicated to 3 channels, output averaged back to gray (proposal)."""
    import torch
    m = load_mprnet(weights, device)
    h, w = y.shape
    stride = tile - overlap
    ph, pw = max(h, tile), max(w, tile)
    yp = cv2.copyMakeBorder(y, 0, ph - h, 0, pw - w, cv2.BORDER_REFLECT)
    out = np.zeros((ph, pw), np.float32)
    wsum = np.zeros((ph, pw), np.float32)
    ramp = np.minimum(np.arange(tile) + 1, overlap) / overlap
    win1 = np.minimum(ramp, ramp[::-1])
    win = np.outer(win1, win1).astype(np.float32)
    ys = list(range(0, ph - tile + 1, stride)) or [0]
    xs = list(range(0, pw - tile + 1, stride)) or [0]
    if ys[-1] != ph - tile:
        ys.append(ph - tile)
    if xs[-1] != pw - tile:
        xs.append(pw - tile)
    with torch.no_grad():
        for yy in ys:
            for xx in xs:
                t = yp[yy:yy + tile, xx:xx + tile]
                x = torch.from_numpy(np.repeat(t[None, None], 3, 1)).to(device)
                r = m(x)[0].clamp(0, 1).mean(1)[0].float().cpu().numpy()
                out[yy:yy + tile, xx:xx + tile] += r * win
                wsum[yy:yy + tile, xx:xx + tile] += win
    return (out / np.maximum(wsum, 1e-6))[:h, :w]
