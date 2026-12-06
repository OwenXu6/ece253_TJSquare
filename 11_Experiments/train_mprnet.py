"""Document fine-tuning of pretrained MPRNet (Da Zhou's learned method, proposal eq. 5):
    L = sum_stages ||D(Y) - X||_1 + eta * ||grad D(Y) - grad X||_1

Training pairs are synthesised ON THE FLY from shadow-free TRAINING documents only
(SD7K train targets + the 24 synthetic training pages, via the U-Net cache; 50/50 sampling,
nearly blank crops re-drawn):
random line PSFs (length 3-25 px, any angle; 60 %) or Boracchi-Foi camera-shake PSFs (40 %),
convolved in linear light, plus mild Gaussian noise. The evaluation grid (5/11/21 px x
0/45/90 deg on val/test pages) is therefore never seen as such during training.

Settings (proposal): 256x256 crops, lr 1e-5, <= 5 epochs, eta in {0, 0.1}, validation picks the
checkpoint. Batch size 1 (16 GB unified memory; batch 2 swaps). 1 epoch = 600 crops.

    python3 train_mprnet.py --eta 0.1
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
from common import DATA, delin, lin, load_gray, synth_items  # noqa: E402
import degrade as dg  # noqa: E402
import methods as M  # noqa: E402

CROP = 256


def random_psf(rng):
    if rng.random() < 0.6:
        return M.line_psf(int(rng.integers(3, 26)), float(rng.uniform(0, 180)))
    k, _ = dg.trajectory_motion_kernel(rng, size=25, max_len=float(rng.uniform(6, 24)))
    return k


def make_pair(src, rng):
    """src: uint8 page (portrait 1600x1200). Returns blurred, sharp crops in [0,1]."""
    k = random_psf(rng)
    m = max(k.shape)
    H, W = src.shape
    r, c = rng.integers(m, H - CROP - m), rng.integers(m, W - CROP - m)
    big = src[r - m:r + CROP + m, c - m:c + CROP + m].astype(np.float32) / 255
    blurred = delin(cv2.filter2D(lin(big), -1, cv2.flip(k, -1), borderType=cv2.BORDER_REFLECT))
    blurred = np.clip(blurred + rng.normal(0, 0.01, blurred.shape).astype(np.float32), 0, 1)
    return blurred[m:-m, m:-m], big[m:-m, m:-m]


def to3(x):
    return torch.from_numpy(x)[None, None].repeat(1, 3, 1, 1)


def grad(x):
    return x[..., 1:, :] - x[..., :-1, :], x[..., :, 1:] - x[..., :, :-1]


def val_set(n_per_page=6, seed=7):
    """Fixed validation crops: real synthetic val motion images (L 5/11 px) vs clean."""
    rng = np.random.default_rng(seed)
    out = []
    for it in synth_items("val", ["motion"]):
        if it["length"] not in ("5", "11"):
            continue
        y, x = load_gray(it["path"]), load_gray(it["clean"])
        for _ in range(1):
            r, c = rng.integers(100, y.shape[0] - CROP - 100), rng.integers(80, y.shape[1] - CROP - 80)
            out.append((y[r:r + CROP, c:c + CROP], x[r:r + CROP, c:c + CROP]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eta", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=1e-5)
    a = ap.parse_args()
    dev = "mps"
    torch.manual_seed(253)
    rng = np.random.default_rng(253)
    src = np.load(os.path.join(HERE, "runs/unet/cache/train_Y.npy"), mmap_mode="r")  # training docs only
    m = M.load_mprnet(device=dev).train()
    opt = torch.optim.Adam(m.parameters(), a.lr)
    vs = val_set()
    out = os.path.join(HERE, f"runs/mprnet_ft_eta{a.eta:g}")
    os.makedirs(out, exist_ok=True)

    def validate():
        m.eval()
        tot = 0.0
        with torch.no_grad():
            for y, x in vs:
                r = m(to3(y).to(dev))[0].clamp(0, 1).mean(1)
                tot += F.l1_loss(r[0], torch.from_numpy(x).to(dev)).item()
        m.train()
        return tot / len(vs)

    v0 = validate()
    log = [{"epoch": 0, "val_l1": v0}]
    print(json.dumps(log[-1]), flush=True)
    best = v0
    torch.save({"state_dict": m.state_dict(), "epoch": 0, "val_l1": v0}, os.path.join(out, "best.pth"))
    for ep in range(1, a.epochs + 1):
        t0, tl = time.time(), 0.0
        for _ in range(a.steps):
            # 50 % English text pages (24 synthetic training pages = last 48 cache rows), 50 % SD7K docs;
            # re-draw nearly blank crops
            for _try in range(5):
                k = int(rng.integers(len(src) - 48, len(src))) if rng.random() < 0.5 else int(rng.integers(len(src) - 48))
                y, x = make_pair(src[k], rng)
                if x.std() > 0.08:
                    break
            if rng.random() < 0.5:
                y, x = y[:, ::-1].copy(), x[:, ::-1].copy()
            yt, xt = to3(y).to(dev), to3(x).to(dev)
            outs = m(yt)
            loss = sum(F.l1_loss(o, xt) for o in outs)
            if a.eta > 0:
                gx = grad(xt)
                loss = loss + a.eta * sum(F.l1_loss(go, g) for o in outs for go, g in zip(grad(o), gx))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl += loss.item()
        v = validate()
        log.append({"epoch": ep, "train_loss": tl / a.steps, "val_l1": v, "sec": round(time.time() - t0)})
        print(json.dumps(log[-1]), flush=True)
        if v < best:
            best = v
            torch.save({"state_dict": m.state_dict(), "epoch": ep, "val_l1": v}, os.path.join(out, "best.pth"))
    json.dump({"eta": a.eta, "lr": a.lr, "epochs": a.epochs, "steps_per_epoch": a.steps, "crop": CROP, "batch": 1,
               "best_val_l1": best, "log": log}, open(os.path.join(out, "train_log.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
