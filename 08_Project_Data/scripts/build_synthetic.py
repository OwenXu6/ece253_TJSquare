"""Build the synthetic degradation set (proposal section 4).

Clean sources (40 pages total, all with exact transcripts):
  * 30 SmartDoc-QA originals (D01-D30; PDF/TIF/JPG + manually keyed GT)
  * 10 rendered pages R01-R10 (render_pages.py)
Optional (--sd7k N): N SD7K shadow-free images as extra clean sources
  (train split only, no transcript -> PSNR/SSIM only).

Per page, at long side 1600 px (sizes unified *before* degrading):
   2 illumination (mild, strong)
   9 motion       (L in 5/11/21 px  x  angle 0/45/90 deg)
  18 combined     (2 illumination x 9 motion; shadow first, then blur)
 = 29 degraded samples  -> 40 pages x 29 = 1,160 samples.
Optional --trajectory K adds K random camera-shake kernels per page (extension).

Output: processed/synthetic/<split>/<page_id>/{clean.png, transcript.txt,
        <variant>.png, <variant>.json}  + meta/synthetic_index.csv

Usage: python3 build_synthetic.py prepare      # originals -> clean_sources/sdqa
       python3 build_synthetic.py generate [--pages D01,R01] [--trajectory 0]
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import zlib

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import degrade as dg  # noqa: E402

PARTIAL = os.path.join(ROOT, "raw/sdqa_partial/Dataset SmartDoc-QA")
CLEAN = os.path.join(ROOT, "processed/clean_sources")
OUT = os.path.join(ROOT, "processed/synthetic")


def sdqa_split():
    s = json.load(open(os.path.join(ROOT, "meta/splits_sdqa.json")))
    return {d: k for k in ("train", "val", "test") for d in s[k]}


def crop_to_content(gray, pad_frac=0.04):
    """Crop to the main document content, ignoring scanner-border artefacts."""
    h, w = gray.shape
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bw, 8)
    keep = np.zeros_like(bw)
    for i in range(1, n):
        x, y, cw, ch, area = st[i]
        touches = x <= 2 or y <= 2 or x + cw >= w - 2 or y + ch >= h - 2
        if not touches and area >= 4 and max(cw, ch) < 0.5 * max(h, w):
            keep[lab == i] = 255
    k = max(h, w) // 40
    blob = cv2.dilate(keep, np.ones((k, k), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(blob, 8)
    big = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 6 * k * k]  # drop isolated specks
    x0 = min(st[i, 0] for i in big); y0 = min(st[i, 1] for i in big)
    x1 = max(st[i, 0] + st[i, 2] for i in big); y1 = max(st[i, 1] + st[i, 3] for i in big)
    x, y, cw, ch = x0, y0, x1 - x0, y1 - y0
    p = int(pad_frac * max(cw, ch))
    return gray[max(0, y - p): min(h, y + ch + p), max(0, x - p): min(w, x + cw + p)]


def prepare():
    split = sdqa_split()
    for d in range(1, 31):
        pid = f"D{d:02d}"
        src = glob.glob(os.path.join(PARTIAL, f"Original_documents/page_{d}.*"))[0]
        od = os.path.join(CLEAN, "sdqa", pid)
        os.makedirs(od, exist_ok=True)
        if src.endswith(".pdf"):
            base = os.path.join(od, "_pdf")
            subprocess.run(["pdftoppm", "-r", "200", "-gray", "-png", "-singlefile", src, base], check=True)
            img = cv2.imread(base + ".png", cv2.IMREAD_GRAYSCALE)
            os.remove(base + ".png")
        else:  # TIF (bilevel G4, 300 dpi) or JPG receipts
            from PIL import Image
            img = np.array(Image.open(src).convert("L"))
        if d > 20:  # receipts: A4 scan with the receipt in one corner -> crop to it
            img = crop_to_content(img)
        img = dg.resize_long_side(img)  # INTER_AREA -> anti-aliased gray from bilevel
        cv2.imwrite(os.path.join(od, "clean.png"), cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
        gt = open(os.path.join(PARTIAL, f"Ground_truth/page_{d}.txt"), encoding="utf-8-sig").read()
        open(os.path.join(od, "transcript.txt"), "w", encoding="utf-8").write(gt.replace("\r\n", "\n"))
        cat = "contemporary" if d <= 10 else "admin_letter" if d <= 20 else "receipt"
        json.dump({"page_id": pid, "source": "SmartDoc-QA", "category": cat,
                   "lang": "fra" if d > 20 else "eng", "split": split[pid],
                   "size_wh": [img.shape[1], img.shape[0]]}, open(os.path.join(od, "meta.json"), "w"), indent=1)
        print(pid, split[pid], img.shape)


def clean_pages():
    pages = []
    for m in sorted(glob.glob(os.path.join(CLEAN, "sdqa/*/meta.json"))):
        j = json.load(open(m))
        pages.append((j["page_id"], os.path.dirname(m), j["split"], j["lang"], j["category"]))
    for m in sorted(glob.glob(os.path.join(CLEAN, "rendered/*/regions.json"))):
        j = json.load(open(m))
        pages.append((j["page_id"], os.path.dirname(m), j["split"], "eng", j["kind"]))
    for m in sorted(glob.glob(os.path.join(CLEAN, "sd7k/*/meta.json"))):
        j = json.load(open(m))
        pages.append((j["page_id"], os.path.dirname(m), j["split"], "", "sd7k"))
    return pages


def save(path_noext, img, params):
    cv2.imwrite(path_noext + ".png", img)
    json.dump(params, open(path_noext + ".json", "w"))


def generate(only: set[str] | None, n_traj: int):
    rows = []
    for pid, pdir, split, lang, cat in clean_pages():
        if only and pid not in only:
            continue
        od = os.path.join(OUT, split, pid)
        os.makedirs(od, exist_ok=True)
        X = dg.resize_long_side(cv2.imread(os.path.join(pdir, "clean.png")))
        cv2.imwrite(os.path.join(od, "clean.png"), X)
        for f in ("transcript.txt", "regions.json"):
            if os.path.exists(os.path.join(pdir, f)):
                open(os.path.join(od, f), "wb").write(open(os.path.join(pdir, f), "rb").read())
        rng = np.random.default_rng(zlib.crc32(pid.encode()))  # deterministic per page
        base = {"page_id": pid, "split": split, "lang": lang, "category": cat}
        shading = []
        for i, level in enumerate(("mild", "strong"), 1):
            Y, p, S = dg.apply_illumination(X, rng, level)
            name = f"illum_{i:02d}"
            save(os.path.join(od, name), Y, {**base, **p})
            np.savez_compressed(os.path.join(od, name + "_shading.npz"),
                                S=cv2.resize(S, (S.shape[1] // 4, S.shape[0] // 4)).astype(np.float16))
            shading.append((S, p))
            rows.append({**base, "variant": name, "type": "illumination", "level": level, "length": "", "angle": ""})
        for L in dg.MOTION_LENGTHS:
            for A in dg.MOTION_ANGLES:
                name = f"motion_L{L:02d}_A{A:03d}"
                Y, p = dg.apply_motion(X, L, A)
                save(os.path.join(od, name), Y, {**base, **p})
                rows.append({**base, "variant": name, "type": "motion", "level": "", "length": L, "angle": A})
                for i, (S, ip) in enumerate(shading, 1):
                    name_c = f"combined_i{i}_L{L:02d}_A{A:03d}"
                    Yc, pc = dg.apply_combined(X, S, ip, L, A)
                    save(os.path.join(od, name_c), Yc, {**base, **pc})
                    rows.append({**base, "variant": name_c, "type": "combined", "level": ip["level"],
                                 "length": L, "angle": A})
        for t in range(n_traj):
            k, kp = dg.trajectory_motion_kernel(rng)
            Y = dg.linear_to_srgb(dg.convolve(dg.srgb_to_linear(X), k))
            name = f"trajectory_{t + 1:02d}"
            save(os.path.join(od, name), Y, {**base, **kp, "kernel": k.round(6).tolist()})
            rows.append({**base, "variant": name, "type": "motion_trajectory", "level": "", "length": "", "angle": ""})
        print(pid, split, X.shape, "done")
    idx = os.path.join(ROOT, "meta/synthetic_index.csv")
    old = []
    if only and os.path.exists(idx):
        old = [r for r in csv.DictReader(open(idx)) if r["page_id"] not in only]
    with open(idx, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(old + rows)
    print(len(rows), "new samples; index ->", idx)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "generate"])
    ap.add_argument("--pages")
    ap.add_argument("--trajectory", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare()
    else:
        generate(set(a.pages.split(",")) if a.pages else None, a.trajectory)
