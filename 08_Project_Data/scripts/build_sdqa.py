"""Organise SmartDoc-QA into the proposal's per-page structure.

Replaces the self-captured "40 pages x 7 photos" set.

SmartDoc-QA (Nayef et al., CBDAR 2015; Zenodo 5293201, CC-BY-4.0):
  30 documents x 2 phones x 71 captures = 4,260 images.
  D1-D10 contemporary (EN), D11-D20 old admin letters / Tobacco (EN),
  D21-D30 shop receipts (FR).
  Light: L1 daylight, L2 daylight+ceiling neon, L3 night+table lamp,
         L4 table lamp + object casting a shadow on part of the page,
         L5 table lamp + object casting a grid shadow.
  Blur:  Mb1 horizontal motion, Mb2 2-D motion, Ob* out-of-focus.

Core 7-photo set per document *and per phone* (all at parallel pose a0 b0):
  reference        S  L2  no blur
  illumination_01  S  L4  no blur   (object shadow)
  illumination_02  S  L5  no blur   (grid shadow)
  motion_01        S  L2  Mb1       (horizontal = milder)
  motion_02        S  L2  Mb2       (2-D motion = stronger)
  combined_01      M  L4  Mb2       (object shadow + 2-D motion)
  combined_02      M  L3  Mb2       (uneven lamp light + 2-D motion)
Samsung = primary set, Nokia = replicate set -> 30 x 7 x 2 = 420 core images.
Everything else (4,260 total) = extended set for degradation-vs-CER curves.

Split is by DOCUMENT, stratified by category: 6/2/2 per category -> 18/6/6.

Usage:
  python3 -I build_sdqa.py index   # listing -> meta/sdqa_index.csv + meta/splits_sdqa.json
  python3 -I build_sdqa.py organize [--docs 1,11,21] [--remote] [--extended]
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import random
import re
import shutil
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

URL = "https://zenodo.org/api/records/5293201/files/Dataset%20SmartDoc-QA.zip/content"
LOCAL_ZIP = os.path.join(ROOT, "raw/smartdoc_qa/SmartDoc-QA.zip")
PARTIAL = os.path.join(ROOT, "raw/sdqa_partial/Dataset SmartDoc-QA")
PREFIX = "Dataset SmartDoc-QA/"
PAT = re.compile(r"([SM])_Img_(Android|WP)_D(\d+)_L(\d)_r(\d+)_a(-?\d+)_b(-?\d+)(?:_(Mb|Ob)(\d+))?\.jpg$")
PHONE = {"Android": "samsung", "WP": "nokia"}
SEED = 253

CORE = {  # role: (S/M, light, blur)
    "reference": ("S", "2", ""),
    "illumination_01": ("S", "4", ""),
    "illumination_02": ("S", "5", ""),
    "motion_01": ("S", "2", "Mb1"),
    "motion_02": ("S", "2", "Mb2"),
    "combined_01": ("M", "4", "Mb2"),
    "combined_02": ("M", "3", "Mb2"),
}


def category(doc: int) -> tuple[str, str]:
    if doc <= 10:
        return "contemporary", "eng"
    if doc <= 20:
        return "admin_letter", "eng"
    return "receipt", "fra"


def make_index():
    rows = []
    for line in open(os.path.join(ROOT, "meta/sdqa_listing.tsv"), encoding="utf-8"):
        name, size, _ = line.rstrip("\n").split("\t")
        if "/Images/" not in name or not name.endswith(".jpg"):
            continue
        m = PAT.search(name)
        s_m, ph, d, L, r, a, b, bt, bl = m.groups()
        d = int(d)
        cat, lang = category(d)
        rows.append({
            "member": name, "file": os.path.basename(name), "bytes": size,
            "phone": PHONE[ph], "distortion": "single" if s_m == "S" else "multiple",
            "doc": d, "category": cat, "lang": lang, "light": int(L), "dist_cm": int(r),
            "angle_a": int(a), "angle_b": int(b),
            "blur": {"Mb": "motion", "Ob": "defocus"}.get(bt, "none"), "blur_param": bl or "",
        })
    # document-level split, stratified by category (6/2/2 each)
    rnd = random.Random(SEED)
    split = {}
    for lo in (1, 11, 21):
        docs = list(range(lo, lo + 10))
        rnd.shuffle(docs)
        for i, d in enumerate(docs):
            split[d] = "train" if i < 6 else ("val" if i < 8 else "test")
    for r in rows:
        r["split"] = split[r["doc"]]
        r["core_role"] = ""
        for role, (sm, L, blur) in CORE.items():
            bt = blur[:2]
            if (r["distortion"][0].upper() == sm and str(r["light"]) == L and r["angle_a"] == 0
                    and r["angle_b"] == 0 and (r["blur"] == "none" if not blur else
                                               (bt == "Mb" and r["blur"] == "motion" and r["blur_param"] == blur[2:]))):
                r["core_role"] = role
    out = os.path.join(ROOT, "meta/sdqa_index.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["doc"], r["phone"], r["file"])))
    sp = {s: sorted(d for d, v in split.items() if v == s) for s in ("train", "val", "test")}
    json.dump({"dataset": "SmartDoc-QA", "unit": "document", "seed": SEED,
               "stratified_by": "category (6/2/2 each)", **{k: [f"D{d:02d}" for d in v] for k, v in sp.items()}},
              open(os.path.join(ROOT, "meta/splits_sdqa.json"), "w"), indent=2)
    # sanity: every doc x phone has all 7 core roles exactly once
    from collections import Counter
    c = Counter((r["doc"], r["phone"], r["core_role"]) for r in rows if r["core_role"])
    missing = [(d, p, role) for d in range(1, 31) for p in PHONE.values() for role in CORE if c[(d, p, role)] != 1]
    print(f"{len(rows)} images indexed; core images = {sum(c.values())}; missing/dup core = {missing}")
    print(json.dumps(sp))


def open_zip(remote: bool):
    if not remote and os.path.exists(LOCAL_ZIP) and not os.path.exists(LOCAL_ZIP + ".aria2"):
        return zipfile.ZipFile(LOCAL_ZIP)
    from remote_zip import HTTPRangeFile
    print("using remote zip (range requests)")
    return zipfile.ZipFile(io.BufferedReader(HTTPRangeFile(URL), buffer_size=1 << 16))


def organize(docs: list[int] | None, remote: bool, extended: bool):
    rows = list(csv.DictReader(open(os.path.join(ROOT, "meta/sdqa_index.csv"))))
    if docs:
        rows = [r for r in rows if int(r["doc"]) in docs]
    zf = None
    out_root = os.path.join(ROOT, "processed/sdqa")
    for d in sorted({int(r["doc"]) for r in rows}):
        drows = [r for r in rows if int(r["doc"]) == d]
        r0 = drows[0]
        ddir = os.path.join(out_root, r0["split"], f"D{d:02d}")
        os.makedirs(ddir, exist_ok=True)
        # transcript (manually keyed GT): strip BOM, normalise newlines, keep text exactly
        gt = open(os.path.join(PARTIAL, f"Ground_truth/page_{d}.txt"), encoding="utf-8-sig").read()
        open(os.path.join(ddir, "transcript.txt"), "w", encoding="utf-8").write(gt.replace("\r\n", "\n"))
        src = [f for f in os.listdir(os.path.join(PARTIAL, "Original_documents")) if f.startswith(f"page_{d}.")][0]
        shutil.copy2(os.path.join(PARTIAL, "Original_documents", src), os.path.join(ddir, "source" + os.path.splitext(src)[1]))
        meta = {"doc_id": f"D{d:02d}", "category": r0["category"], "lang": r0["lang"], "split": r0["split"],
                "source_file": src, "captures": []}
        for r in drows:
            role = r["core_role"]
            if not role and not extended:
                continue
            sub = ddir if role and r["phone"] == "samsung" else os.path.join(ddir, r["phone"] if role else "extended")
            dst = os.path.join(sub, f"{role}.jpg" if role else r["file"])
            meta["captures"].append({**{k: r[k] for k in ("file", "phone", "distortion", "light", "angle_a",
                                                         "angle_b", "blur", "blur_param")},
                                     "role": role or "extended", "path": os.path.relpath(dst, ddir)})
            if os.path.exists(dst) and os.path.getsize(dst) == int(r["bytes"]):
                continue
            os.makedirs(sub, exist_ok=True)
            zf = zf or open_zip(remote)
            with zf.open(r["member"]) as s, open(dst, "wb") as o:
                o.write(s.read())
            print("  ", d, r["phone"], role or "extended", r["file"])
        json.dump(meta, open(os.path.join(ddir, "capture_params.json"), "w"), indent=1)
        print(f"D{d:02d} -> {ddir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["index", "organize"])
    ap.add_argument("--docs")
    ap.add_argument("--remote", action="store_true")
    ap.add_argument("--extended", action="store_true")
    a = ap.parse_args()
    if a.cmd == "index":
        make_index()
    else:
        organize([int(x) for x in a.docs.split(",")] if a.docs else None, a.remote, a.extended)
