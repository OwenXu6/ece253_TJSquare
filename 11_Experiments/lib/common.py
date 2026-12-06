"""Shared I/O, datasets and metrics for all experiments.

Conventions (proposal "shared pipeline"):
  * every method works on the same rectified page, converted to GRAYSCALE, float32 in [0,1] (sRGB-encoded)
  * evaluation resolution: long side 1600 px (all synthetic pages and rectified SmartDoc-QA pages already are)
  * fixed Tesseract 5 LSTM (--oem 1 --psm 3), language per document; identical text normalisation
"""
from __future__ import annotations

import csv
import json
import os
import sys

import cv2
import numpy as np

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(EXP)
DATA = os.path.join(ROOT, "08_Project_Data")
sys.path.insert(0, os.path.join(DATA, "scripts"))
import ocr_eval as _oe  # noqa: E402  (normalize, cer/wer, ocr)
import degrade as _dg  # noqa: E402

srgb_to_linear = _dg.srgb_to_linear
linear_to_srgb = _dg.linear_to_srgb


# ------------------------------------------------------------------- image io
def load_gray(path) -> np.ndarray:
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise FileNotFoundError(path)
    return g.astype(np.float32) / 255.0


def to_u8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x * 255.0), 0, 255).astype(np.uint8)


def save_gray(path, x):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, to_u8(x))


def lin(x01):  # sRGB-encoded [0,1] float -> linear light
    return np.where(x01 <= 0.04045, x01 / 12.92, ((x01 + 0.055) / 1.055) ** 2.4).astype(np.float32)


def delin(l01):
    l01 = np.clip(l01, 0, 1)
    return np.where(l01 <= 0.0031308, 12.92 * l01, 1.055 * np.power(l01, 1 / 2.4) - 0.055).astype(np.float32)


# -------------------------------------------------------------------- metrics
def ocr_text(x01, lang="eng"):
    return _oe.ocr(cv2.cvtColor(to_u8(x01), cv2.COLOR_GRAY2BGR), lang)


def text_scores(ref: str, hyp: str) -> dict:
    """CER/WER plus raw edit counts so results can be character-weighted (micro-averaged)."""
    import jiwer
    r, h = _oe.normalize(ref), _oe.normalize(hyp)
    if not r:
        return {"cer": float("nan"), "wer": float("nan"), "char_edits": 0, "ref_chars": 0, "word_edits": 0, "ref_words": 0}
    co = jiwer.process_characters(r, h)
    wo = jiwer.process_words(r, h)
    ce = co.substitutions + co.deletions + co.insertions
    we = wo.substitutions + wo.deletions + wo.insertions
    return {"cer": ce / len(r), "wer": we / max(1, len(r.split())), "char_edits": ce, "ref_chars": len(r),
            "word_edits": we, "ref_words": len(r.split())}


def ocr_scores(x01, ref, lang="eng") -> dict:
    return text_scores(ref, ocr_text(x01, lang))


def psnr_ssim(x01, clean01) -> dict:
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    if x01.shape != clean01.shape:
        x01 = cv2.resize(x01, clean01.shape[::-1], interpolation=cv2.INTER_AREA)
    return {"psnr": float(peak_signal_noise_ratio(clean01, np.clip(x01, 0, 1), data_range=1.0)),
            "ssim": float(structural_similarity(clean01, np.clip(x01, 0, 1), data_range=1.0))}


# ------------------------------------------------------------------- datasets
def synth_items(split, types=None, pages=None):
    """Synthetic paired samples. type in {illumination, motion, combined, motion_trajectory}."""
    out = []
    for r in csv.DictReader(open(os.path.join(DATA, "meta/synthetic_index.csv"))):
        if r["split"] != split or (types and r["type"] not in types) or (pages and r["page_id"] not in pages):
            continue
        d = os.path.join(DATA, "processed/synthetic", split, r["page_id"])
        out.append({"set": "synthetic", "id": f"{r['page_id']}/{r['variant']}", "page": r["page_id"],
                    "split": split, "type": r["type"], "level": r["level"], "length": r["length"],
                    "angle": r["angle"], "lang": r["lang"] or "eng", "path": os.path.join(d, r["variant"] + ".png"),
                    "clean": os.path.join(d, "clean.png"), "params": os.path.join(d, r["variant"] + ".json"),
                    "transcript": os.path.join(d, "transcript.txt")})
    return out


ROLE_TYPE = {"reference": "clean", "illumination_01": "illumination", "illumination_02": "illumination",
             "motion_01": "motion", "motion_02": "motion", "combined_01": "combined", "combined_02": "combined"}


def sdqa_items(split, types=None, langs=("eng",), phones=("samsung", "nokia")):
    """Rectified SmartDoc-QA core captures with registration ok."""
    out = []
    sp = json.load(open(os.path.join(DATA, "meta/splits_sdqa.json")))
    for doc in sp[split]:
        d = os.path.join(DATA, "processed/sdqa", split, doc)
        meta = json.load(open(os.path.join(d, "capture_params.json")))
        if meta["lang"] not in langs:
            continue
        for c in meta["captures"]:
            if c["role"] not in ROLE_TYPE or c["phone"] not in phones:
                continue
            t = ROLE_TYPE[c["role"]]
            if types and t not in types:
                continue
            if not c.get("registration", {}).get("ok"):
                continue
            out.append({"set": "sdqa", "id": f"{doc}/{c['phone']}/{c['role']}", "page": doc, "split": split,
                        "type": t, "phone": c["phone"], "role": c["role"], "lang": meta["lang"],
                        "path": os.path.join(d, "rectified", c["phone"], c["role"] + ".png"),
                        "clean": None, "transcript": os.path.join(d, "transcript.txt")})
    return out


def shadow_items(name, split=None):
    out = []
    for r in csv.DictReader(open(os.path.join(DATA, f"meta/shadow_{name}.csv"))):
        if split and r["split"] != split:
            continue
        d = os.path.join(DATA, "processed/shadow", name, r["split"])
        out.append({"set": name, "id": r["stem"], "page": r["group"], "split": r["split"], "type": "illumination",
                    "lang": "eng", "path": os.path.join(d, "input", r["stem"] + ".png"),
                    "clean": os.path.join(d, "target", r["stem"] + ".png"),
                    "transcript": os.path.join(DATA, r["pseudo_transcript"]) if r.get("ocr_usable") == "True" else None,
                    "pseudo": True})
    return out


def read_text(p):
    return open(p, encoding="utf-8").read() if p else None


# ------------------------------------------------------------------ summaries
PSNR_CAP = 60.0


def summarize(rows, keys=("method",), extra=("type",)):
    """Character-weighted CER/WER (sum edits / sum ref chars) and mean PSNR/SSIM per group."""
    from collections import defaultdict
    g = defaultdict(list)
    for r in rows:
        g[tuple(r.get(k, "") for k in keys + extra)].append(r)
    out = []
    for k, rs in sorted(g.items()):
        o = dict(zip(keys + extra, k))
        o["n"] = len(rs)
        ch = [r for r in rs if r.get("ref_chars")]
        if ch:
            o["cer_w"] = sum(r["char_edits"] for r in ch) / sum(r["ref_chars"] for r in ch)
            o["wer_w"] = sum(r["word_edits"] for r in ch) / sum(r["ref_words"] for r in ch)
        for m in ("psnr", "ssim"):
            v = [r[m] for r in rs if r.get(m) is not None]
            if v:
                # identical images give PSNR = inf -> cap at 60 dB so the mean stays finite
                o[m] = float(np.mean(np.minimum(v, PSNR_CAP))) if m == "psnr" else float(np.mean(v))
                if m == "psnr" and any(np.isinf(v)):
                    o["psnr_inf"] = int(np.isinf(v).sum())
        out.append(o)
    return out


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
