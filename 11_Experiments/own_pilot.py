"""Apply the FROZEN methods (config/frozen.json) to the team's own iPhone pilot photos.

No transcripts exist for these photos, so the only quantitative signal is an OCR proxy:
  valid_words = number of Tesseract tokens (letters only, length >= 3, lower-cased) that appear
                in the system English word list (/usr/share/dict/words).
It rewards readable text and does not prove characters are correct. Outputs stay local
(photos contain personal information); nothing is uploaded.

    python3 own_pilot.py            # all methods (GPU methods sequential)
    python3 own_pilot.py --cpu-only
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))
from common import ROOT, load_gray, ocr_text, save_gray  # noqa: E402
from run import GPU_METHODS, apply_step, parse_method, tag  # noqa: E402

PILOT = os.path.join(ROOT, "10_Own_Capture_Pilot")
OUT = os.path.join(HERE, "outputs_own")
F = "mprnet:weights=runs/mprnet_ft_eta0/best.pth"
I, U, D = "morph:close=15", "unet:ckpt=gain_ub_s", "wiener:lam=0.01,boundary=reflect"
METHODS = ["input", I, U, D, "mprnet", F, f"{F}>{I}", f"{I}>{F}", f"{U}>{F}", f"{I}>{D}"]
LONG = 1600
WORDS = None


def words():
    global WORDS
    if WORDS is None:
        WORDS = {w.strip().lower() for w in open("/usr/share/dict/words") if len(w.strip()) >= 3}
    return WORDS


def valid_words(text):
    toks = [re.sub(r"[^A-Za-z]", "", t).lower() for t in text.split()]
    toks = [t for t in toks if len(t) >= 3]
    return sum(t in words() for t in toks), len(toks)


def load_page(cid):
    import cv2
    y = load_gray(os.path.join(PILOT, "processed", f"{cid}_page.png"))
    s = LONG / max(y.shape)  # shared evaluation resolution (photos are 960-1280 px: upsampled)
    return cv2.resize(y, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-only", action="store_true")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(os.path.join(PILOT, "manifest.csv"))))
    res = []
    for spec in METHODS:
        if a.cpu_only and any(n in GPU_METHODS for n, _ in parse_method(spec)):
            continue
        for r in rows:
            cid = r["capture_id"]
            dst = os.path.join(OUT, tag(spec), cid + ".png")
            if os.path.exists(dst):
                x = load_gray(dst)
            else:
                x = load_page(cid)
                # reuse cached prefix of a chain
                parts = spec.split(">")
                start = 0
                for i in range(len(parts) - 1, 0, -1):
                    p = os.path.join(OUT, tag(">".join(parts[:i])), cid + ".png")
                    if os.path.exists(p):
                        x, start = load_gray(p), i
                        break
                for name, kw in parse_method(spec)[start:]:
                    x, _ = apply_step(name, kw, x, {"lang": "eng"})
                save_gray(dst, x)
            v, n = valid_words(ocr_text(x, "eng"))
            res.append({"capture_id": cid, "condition": r["condition_visual_label"], "method": spec,
                        "valid_words": v, "tokens": n})
            print(cid, spec, v, n, flush=True)
    path = os.path.join(HERE, "scores", "own_pilot_proxy" + ("_cpu" if a.cpu_only else "") + ".csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0]))
        w.writeheader()
        w.writerows(res)


if __name__ == "__main__":
    main()
