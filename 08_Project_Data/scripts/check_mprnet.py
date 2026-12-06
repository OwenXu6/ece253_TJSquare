"""Sanity check: pretrained MPRNet (GoPro) runs correctly on this machine.

Runs the official model definition + weights on GoPro sample pairs (and optionally
Hradiš text crops) and reports PSNR before/after. If inference is correct, PSNR on
GoPro must increase clearly (the paper reports 32.66 dB on the full GoPro test set).

  python3 check_mprnet.py [--n 2] [--hradis 0]
"""
import argparse
import glob
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "third_party/MPRNet"))
from MPRNet import MPRNet  # noqa: E402


def load():
    m = MPRNet()
    ck = torch.load(os.path.join(ROOT, "raw/mprnet_weights/model_deblurring.pth"), map_location="cpu")
    sd = {k.replace("module.", ""): v for k, v in ck["state_dict"].items()}
    m.load_state_dict(sd)
    return m.eval()


@torch.no_grad()
def deblur(m, bgr):
    x = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float()[None] / 255
    h, w = x.shape[2:]
    H, W = (h + 7) // 8 * 8, (w + 7) // 8 * 8
    x = F.pad(x, (0, W - w, 0, H - h), "reflect")
    y = m(x)[0].clamp(0, 1)[0, :, :h, :w]
    return cv2.cvtColor((y.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 10 * np.log10(255 ** 2 / mse)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--hradis", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count())
    m = load()
    print(f"MPRNet loaded: {sum(p.numel() for p in m.parameters()) / 1e6:.2f} M params")
    out = os.path.join(ROOT, "results/mprnet_check")
    os.makedirs(out, exist_ok=True)
    for p in sorted(glob.glob(os.path.join(ROOT, "raw/gopro_sample/input/*.png")))[: a.n]:
        blur, sharp = cv2.imread(p), cv2.imread(p.replace("/input/", "/target/"))
        t = time.time()
        y = deblur(m, blur)
        cv2.imwrite(os.path.join(out, "gopro_" + os.path.basename(p)), y)
        print(f"GoPro {os.path.basename(p)}: PSNR blurred {psnr(blur, sharp):.2f} -> MPRNet {psnr(y, sharp):.2f} dB "
              f"({time.time() - t:.0f}s CPU)")
    if a.hradis:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import ocr_eval as oe
        ids = sorted(os.listdir(os.path.join(ROOT, "processed/hradis/orig")))[: a.hradis]
        for f in ids:
            o = cv2.imread(os.path.join(ROOT, "processed/hradis/orig", f))
            b = cv2.imread(os.path.join(ROOT, "processed/hradis/n_00", f))
            y = deblur(m, b)
            ref = open(os.path.join(ROOT, "processed/hradis/pseudo_transcript", f.replace(".png", ".txt"))).read()
            up = lambda im: cv2.resize(im, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            print(f"Hradis {f}: PSNR {psnr(b, o):.2f}->{psnr(y, o):.2f} dB | "
                  f"CER {oe.cer(ref, oe.ocr(up(b))):.3f}->{oe.cer(ref, oe.ocr(up(y))):.3f}")
