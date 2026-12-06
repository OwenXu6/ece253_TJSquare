"""Prepare paired shadow datasets: SD7K (train/eval) and Kligler / Jung (test only).

Expected layout after unzipping (the SD7K repo's loader uses the same):
  <root>/{train,test}/{input,target[,mask]}/<same file names>
The script also searches one or two levels down for such a layout.

What it does
  1. pair input/target(/mask) by file stem
  2. group pairs that show the SAME document (several shadow shots of one page)
     via a 64-bit dHash of the shadow-free target (Hamming <= 6 -> same group);
     group ids are used so a document never crosses train/val/test
  3. SD7K: pick ~1,000 train pairs (dev subset) + hold out ~15 % of those groups
     as validation; pick test pairs from the official test split, dropping any
     whose group also appears in train
  4. write 1600-px copies + manifest CSV; OCR the shadow-free target to create a
     PSEUDO transcript (marked as such) for CER on these sets

Usage:
  python3 prepare_shadow.py sd7k    raw/sd7k     [--n-train 1000 --n-test 300]
  python3 prepare_shadow.py kligler raw/kligler
  python3 prepare_shadow.py jung    raw/jung
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import hashlib
import random
import re
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import degrade as dg  # noqa: E402

EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def find_split_dirs(root):
    for dp, dns, _ in os.walk(root):
        if dp[len(root):].count(os.sep) > 3:
            continue
        if {"input", "target"} <= set(dns):
            yield dp


def pairs_in(split_dir):
    def stems(d):
        p = os.path.join(split_dir, d)
        return {os.path.splitext(f)[0]: os.path.join(p, f) for f in os.listdir(p) if f.lower().endswith(EXT)} \
            if os.path.isdir(p) else {}
    inp, tar, msk = stems("input"), stems("target"), stems("mask")
    common = sorted(set(inp) & set(tar))
    if len(common) < max(len(inp), len(tar)):
        print(f"  warning: {split_dir}: {len(inp)} inputs, {len(tar)} targets, {len(common)} paired")
    return [{"stem": s, "input": inp[s], "target": tar[s], "mask": msk.get(s, "")} for s in common]


def fingerprint(path):
    """(md5 of file bytes, normalised 48x64 thumbnail) of a shadow-free target."""
    raw = open(path, "rb").read()
    g = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    g = cv2.resize(g, (48, 64), interpolation=cv2.INTER_AREA).astype(np.float64)
    g = (g - g.mean()) / (g.std() + 1e-6)
    return hashlib.md5(raw).hexdigest(), g.ravel() / np.sqrt(g.size)


def group_documents(recs, ncc_thr=0.95):
    """Same document <=> identical target file OR thumbnail NCC > ncc_thr (union-find).
    SD7K reuses one shadow-free photo for all shadow variants of a page."""
    parent = list(range(len(recs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    first = {}
    for i, r in enumerate(recs):
        j = first.setdefault(r["md5"], i)
        parent[find(i)] = find(j)
    reps = sorted({find(i) for i in range(len(recs))})
    X = np.stack([recs[i]["thumb"] for i in reps])
    S = np.einsum("ik,jk->ij", X, X)
    for a_, b_ in zip(*np.nonzero(np.triu(S, 1) > ncc_thr)):
        parent[find(reps[a_])] = find(reps[b_])
    roots = {}
    return [roots.setdefault(find(i), len(roots)) for i in range(len(recs))]


def export(recs, name, pseudo_ocr):
    out = os.path.join(ROOT, "processed/shadow", name)
    rows = []
    for r in recs:
        d = os.path.join(out, r["split"])
        for k in ("input", "target", "mask"):
            if r[k]:
                os.makedirs(os.path.join(d, k), exist_ok=True)
                img = cv2.imread(r[k])
                # downscale to 1600 px long side if larger; never upscale (keeps native pixels for PSNR/SSIM)
                tgt = min(dg.LONG_SIDE, max(img.shape[:2]))
                cv2.imwrite(os.path.join(d, k, r["stem"] + ".png"),
                            dg.resize_long_side(img, tgt) if k != "mask" else
                            cv2.resize(img, dg.resize_long_side(img, tgt).shape[1::-1], interpolation=cv2.INTER_NEAREST))
        row = {"dataset": name, "split": r["split"], "stem": r["stem"], "group": f"{name}_g{r['group']:04d}", "official_split": r.get("official", ""),
               "src_input": os.path.relpath(r["input"], ROOT), "src_target": os.path.relpath(r["target"], ROOT),
               "has_mask": bool(r["mask"]), "pseudo_transcript": "",
               "pseudo_words": "", "ocr_usable": ""}
        if pseudo_ocr and r["split"] in ("test", "val"):
            from ocr_eval import ocr
            os.makedirs(os.path.join(d, "pseudo_transcript"), exist_ok=True)
            tim = cv2.imread(os.path.join(d, "target", r["stem"] + ".png"))
            if max(tim.shape[:2]) < 1200:  # tiny images: upscale only for OCR
                tim = cv2.resize(tim, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            t = ocr(tim, "eng")
            p = os.path.join(d, "pseudo_transcript", r["stem"] + ".txt")
            open(p, "w", encoding="utf-8").write(t)
            row["pseudo_transcript"] = os.path.relpath(p, ROOT)
            toks = t.split()
            good = sum(bool(re.fullmatch(r"[A-Za-z][a-z]+[.,;:]?", w)) for w in toks)
            row["pseudo_words"] = len(toks)
            # printed-text pages only; handwriting / drawings -> use PSNR/SSIM, not CER
            row["ocr_usable"] = len(toks) >= 50 and good / len(toks) >= 0.6
        rows.append(row)
    os.makedirs(os.path.join(ROOT, "meta"), exist_ok=True)
    with open(os.path.join(ROOT, f"meta/shadow_{name}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    print(name, dict(Counter(r["split"] for r in rows)), "groups:", len({r["group"] for r in rows}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=["sd7k", "kligler", "jung"])
    ap.add_argument("root")
    ap.add_argument("--n-train", type=int, default=1000)
    ap.add_argument("--n-test", type=int, default=300)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--no-ocr", action="store_true")
    a = ap.parse_args()
    recs = []
    for sd in find_split_dirs(a.root):
        off = "test" if "test" in os.path.basename(sd).lower() else "train"
        for p in pairs_in(sd):
            p["official"] = off
            p["stem"] = f"{off}_{p['stem']}"  # official train/test reuse file names
            recs.append(p)
    if not recs:
        sys.exit(f"no <split>/input + <split>/target folders found under {a.root}")
    print(f"{len(recs)} pairs found")
    for r in recs:
        r["md5"], r["thumb"] = fingerprint(r["target"])
    for r, g in zip(recs, group_documents(recs)):
        r["group"] = g
    rng = random.Random(253)
    if a.name == "sd7k":
        # The official SD7K test split re-uses training documents (722/760 test targets are
        # byte-identical to training targets), so we re-split ALL pairs by document group.
        off_test_g = {r["group"] for r in recs if r["official"] == "test"}
        off_train_g = {r["group"] for r in recs if r["official"] == "train"}
        print(f"documents: {len(off_train_g | off_test_g)} total; official test documents also in "
              f"official train: {len(off_test_g & off_train_g)}/{len(off_test_g)}")
        groups = sorted({r["group"] for r in recs})
        rng.shuffle(groups)
        n = len(groups)
        test_g, val_g = set(groups[: int(0.15 * n)]), set(groups[int(0.15 * n): int(0.30 * n)])
        by = {"train": [], "val": [], "test": []}
        for r in recs:
            by["test" if r["group"] in test_g else "val" if r["group"] in val_g else "train"].append(r)
        for k in by:
            rng.shuffle(by[k])
        n_val = max(1, round(a.n_train * a.val_frac / (1 - a.val_frac)))
        sel = []
        for k, m in (("train", a.n_train), ("val", n_val), ("test", a.n_test)):
            for r in by[k][:m]:
                r["split"] = k
                sel.append(r)
        print({k: f"{len(v)} pairs available / {len({r['group'] for r in v})} docs" for k, v in by.items()})
    else:  # Kligler / Jung: cross-dataset TEST ONLY, never used for training
        sel = recs
        for r in sel:
            r["split"] = "test"
    export(sel, a.name, not a.no_ocr)


if __name__ == "__main__":
    main()
