"""Train the illumination U-Net variants (Wenpeng Xu) on SD7K + synthetic training pages.

Proposal settings: 512-px long-edge input, Adam 1e-3, batch 4, <= 30 epochs with
validation-based stopping, L1 reconstruction + total-variation penalty on the gain.
Training data: SD7K train (1,000 pairs, document-level re-split) + synthetic illumination
of the 24 training pages. Validation: SD7K val (176) + synthetic val illumination (16).

    python3 train_unet.py cache
    python3 train_unet.py train --variant gain_b_s
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))
from common import shadow_items, synth_items  # noqa: E402
from unet import CKPT, UNet, forward_variant  # noqa: E402

H, W = 1600, 1200  # portrait cache size
CACHE = os.path.join(CKPT, "cache")
TV_W = {"gain_b_s": 0.05, "gain_ub_s": 0.05, "gain_b_ns": 0.0, "direct": 0.0}


def pairs(split):
    p = [(it["path"], it["clean"]) for it in shadow_items("sd7k", split)]
    p += [(it["path"], it["clean"]) for it in synth_items(split, ["illumination"])]
    return p


def load_portrait(path):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if g.shape[1] > g.shape[0]:
        g = cv2.rotate(g, cv2.ROTATE_90_CLOCKWISE)
    return cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA)


def build_cache():
    os.makedirs(CACHE, exist_ok=True)
    for split in ("train", "val"):
        pr = pairs(split)
        X = np.lib.format.open_memmap(os.path.join(CACHE, f"{split}_X.npy"), "w+", np.uint8, (len(pr), H, W))
        Y = np.lib.format.open_memmap(os.path.join(CACHE, f"{split}_Y.npy"), "w+", np.uint8, (len(pr), H, W))
        for i, (x, y) in enumerate(pr):
            X[i], Y[i] = load_portrait(x), load_portrait(y)
        X.flush()
        Y.flush()
        print(split, len(pr), "pairs cached")


def batches(X, Y, idx, bs, variant, rng, train=True, crop=256, scale=0.5):
    for b in range(0, len(idx), bs):
        j = idx[b:b + bs]
        if variant == "direct" and train:  # random full-resolution crops
            xs, ys = [], []
            for k in j:
                r, c = rng.integers(0, H - crop), rng.integers(0, W - crop)
                xs.append(X[k, r:r + crop, c:c + crop])
                ys.append(Y[k, r:r + crop, c:c + crop])
            x, y = np.stack(xs), np.stack(ys)
        else:  # gain models see the whole page; loss at half resolution for speed
            x = np.stack([cv2.resize(X[k], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for k in j])
            y = np.stack([cv2.resize(Y[k], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for k in j])
        if train and rng.random() < 0.5:  # horizontal flip augmentation
            x, y = x[..., ::-1].copy(), y[..., ::-1].copy()
        yield (torch.from_numpy(x).float()[:, None] / 255, torch.from_numpy(y).float()[:, None] / 255)


def tv(g):
    return (g[..., 1:, :] - g[..., :-1, :]).abs().mean() + (g[..., :, 1:] - g[..., :, :-1]).abs().mean()


def train(variant, epochs=30, bs=4, lr=1e-3, patience=5, device="mps"):
    torch.manual_seed(253)
    rng = np.random.default_rng(253)
    Xt = np.load(os.path.join(CACHE, "train_X.npy"), mmap_mode="r")
    Yt = np.load(os.path.join(CACHE, "train_Y.npy"), mmap_mode="r")
    Xv = np.load(os.path.join(CACHE, "val_X.npy"), mmap_mode="r")
    Yv = np.load(os.path.join(CACHE, "val_Y.npy"), mmap_mode="r")
    net = UNet().to(device)
    opt = torch.optim.Adam(net.parameters(), lr)
    out = os.path.join(CKPT, variant)
    os.makedirs(out, exist_ok=True)
    log, best, bad = [], float("inf"), 0
    for ep in range(1, epochs + 1):
        net.train()
        t0, tl, n = time.time(), 0.0, 0
        for x, y in batches(Xt, Yt, rng.permutation(len(Xt)), bs, variant, rng):
            x, y = x.to(device), y.to(device)
            pred, g = forward_variant(net, variant, x)
            loss = F.l1_loss(pred, y) + (TV_W[variant] * tv(g) if g is not None else 0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl += loss.item() * len(x)
            n += len(x)
        net.eval()
        vl, vn = 0.0, 0
        with torch.no_grad():  # validation always on whole pages (half res), L1 only
            for x, y in batches(Xv, Yv, np.arange(len(Xv)), bs, variant, rng, train=False):
                pred, _ = forward_variant(net, variant, x.to(device))
                vl += F.l1_loss(pred, y.to(device), reduction="sum").item() / pred[0].numel()
                vn += len(x)
        vl /= vn
        log.append({"epoch": ep, "train_loss": tl / n, "val_l1": vl, "sec": round(time.time() - t0, 1)})
        print(json.dumps(log[-1]), flush=True)
        if vl < best - 1e-5:
            best, bad = vl, 0
            torch.save({"state_dict": net.state_dict(), "variant": variant, "epoch": ep, "val_l1": vl},
                       os.path.join(out, "best.pth"))
        else:
            bad += 1
            if bad >= patience:
                break
    json.dump({"variant": variant, "best_val_l1": best, "log": log, "tv_weight": TV_W[variant], "lr": lr,
               "batch": bs, "max_epochs": epochs, "patience": patience}, open(os.path.join(out, "train_log.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cache", "train"])
    ap.add_argument("--variant", default="gain_b_s")
    ap.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args()
    build_cache() if a.cmd == "cache" else train(a.variant, a.epochs)
