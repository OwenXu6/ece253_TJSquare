"""Experiment runner: restore (cached) -> score (parallel OCR) -> summarize.

Method spec:  name[:k=v,...]  and chains with '>' applied left to right, e.g.
    input | morph:close=31 | wiener:lam=0.01,boundary=reflect | wiener_oracle:lam=0.01
    mprnet | mprnet:weights=runs/mprnet_ft_eta0.1/best.pth | unet:ckpt=gain_bounded
    morph:close=31>wiener:lam=0.01          (= D(I(Y)), illumination first)
Set spec:  synth:<split>[:type1+type2]  sdqa:<split>[:types]  sd7k:<split>  kligler  jung  hradis[:n00]
Examples:
    python3 run.py restore -m morph:close=31 -s synth:val:illumination -s sdqa:val:illumination
    python3 run.py score   -m morph:close=31 -s synth:val:illumination
    python3 run.py summary scores/*.csv
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys
from multiprocessing import Pool

os.environ.setdefault("OMP_THREAD_LIMIT", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))
import numpy as np  # noqa: E402

from common import (DATA, load_gray, ocr_scores, psnr_ssim, read_text, save_gray, sdqa_items,  # noqa: E402
                    shadow_items, summarize, synth_items, write_csv)

OUT = os.path.join(HERE, "outputs")
SCORES = os.path.join(HERE, "scores")
GPU_METHODS = {"mprnet", "unet"}


# ----------------------------------------------------------------- parsing
def parse_method(spec):
    steps = []
    for part in spec.split(">"):
        name, _, args = part.partition(":")
        kw = {}
        for a in filter(None, args.split(",")):
            k, v = a.split("=")
            for cast in (int, float):
                try:
                    v = cast(v)
                    break
                except ValueError:
                    pass
            kw[k] = v
        steps.append((name, kw))
    return steps


def tag(spec):
    return re.sub(r"[^A-Za-z0-9=._+-]+", "_", spec.replace(">", "__then__"))


def items_for(setspec):
    p = setspec.split(":")
    if p[0] == "synth":
        return synth_items(p[1], p[2].split("+") if len(p) > 2 else None)
    if p[0] == "sdqa":
        langs = ("fra",) if "fra" in p else ("eng",)
        types = [t for t in (p[2].split("+") if len(p) > 2 else []) if t != "fra"] or None
        return sdqa_items(p[1], types, langs)
    if p[0] in ("sd7k", "kligler", "jung"):
        return shadow_items(p[0], p[1] if len(p) > 1 else None)
    if p[0] == "hradis":
        lvl = p[1] if len(p) > 1 else "n_00"
        d = os.path.join(DATA, "processed/hradis")
        rows = list(csv.DictReader(open(os.path.join(DATA, "meta/hradis_index.csv"))))
        return [{"set": "hradis", "id": f"{lvl}/{r['id']}", "page": r["id"], "split": "test", "type": "motion",
                 "lang": "eng", "path": os.path.join(d, lvl, r["id"] + ".png"),
                 "clean": os.path.join(d, "orig", r["id"] + ".png"),
                 "transcript": os.path.join(d, "pseudo_transcript", r["id"] + ".txt") if r["ocr_usable"] == "True" else None,
                 "psf": os.path.join(d, "psf", r["id"] + ".png"), "pseudo": True} for r in rows]
    raise ValueError(setspec)


# ------------------------------------------------------------------ methods
def apply_step(name, kw, y, item):
    import methods as M
    if name == "input":
        return y, {}
    if name == "morph":
        return M.illum_morph(y, **kw), {}
    if name == "wiener_oracle":  # DIAGNOSTIC: uses the true kernel (synthetic / Hradis only)
        if item.get("psf"):
            import cv2
            k = cv2.imread(item["psf"], cv2.IMREAD_GRAYSCALE).astype(np.float32)
            k /= k.sum()
        else:
            p = json.load(open(item["params"]))
            k = np.array((p.get("motion") or p)["kernel"], np.float32)
        return M.wiener(y, k, kw.get("lam", 1e-2), kw.get("boundary", "reflect")), {}
    if name == "wiener":
        return M.wiener_blind(y, kw.get("lam", 1e-2), kw.get("boundary", "reflect"), item.get("lang", "eng"))
    if name == "mprnet":
        w = kw.get("weights")
        return M.mprnet(y, os.path.join(HERE, w) if w else None), {}
    if name == "unet":
        import unet as U
        return U.apply(y, kw["ckpt"]), {}
    raise ValueError(name)


def out_path(spec, item):
    return os.path.join(OUT, tag(spec), item["set"], item["id"].replace("/", "__") + ".png")


def restore_one(args):
    spec, item = args
    steps = parse_method(spec)
    dst = out_path(spec, item)
    if os.path.exists(dst):
        return dst, None
    # reuse the longest cached prefix of the chain
    y, start, info = None, 0, {}
    for i in range(len(steps) - 1, 0, -1):
        pp = out_path(">".join(spec.split(">")[:i]), item)
        if os.path.exists(pp):
            y, start = load_gray(pp), i
            break
    if y is None:
        y = load_gray(item["path"])
    for name, kw in steps[start:]:
        y, inf = apply_step(name, kw, y, item)
        info.update(inf)
    save_gray(dst, y)
    if info:
        json.dump(info, open(dst.replace(".png", ".json"), "w"))
    return dst, info


def score_one(args):
    spec, item = args
    p = out_path(spec, item)
    x = load_gray(p)
    r = {"method": spec, "set": item["set"], "split": item["split"], "id": item["id"], "page": item["page"],
         "type": item["type"], "lang": item.get("lang", "eng")}
    for k in ("phone", "role", "level", "length", "angle"):
        if item.get(k) not in (None, ""):
            r[k] = item[k]
    if item.get("pseudo"):
        r["pseudo_ref"] = True
    j = p.replace(".png", ".json")
    if os.path.exists(j):
        r.update(json.load(open(j)))
    if item.get("transcript"):
        r.update(ocr_scores(x, read_text(item["transcript"]), item.get("lang", "eng")))
    if item.get("clean"):
        r.update(psnr_ssim(x, load_gray(item["clean"])))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["restore", "score", "run", "summary"])
    ap.add_argument("-m", "--method", action="append", default=[])
    ap.add_argument("-s", "--set", action="append", default=[])
    ap.add_argument("-j", "--jobs", type=int, default=8)
    ap.add_argument("--name", help="score file name (default: derived)")
    ap.add_argument("files", nargs="*")
    a = ap.parse_args()
    if a.cmd == "summary":
        rows = []
        for f in a.files:
            for r in csv.DictReader(open(f)):
                for k in ("char_edits", "ref_chars", "word_edits", "ref_words"):
                    if r.get(k) not in (None, ""):
                        r[k] = int(float(r[k]))
                for k in ("psnr", "ssim"):
                    r[k] = float(r[k]) if r.get(k) not in (None, "") else None  # 'inf' -> capped in summarize
                rows.append(r)
        for o in summarize(rows, keys=("set", "split", "method"), extra=("type",)):
            print("  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in o.items()))
        return
    jobs = [(m, it) for m in a.method for s in a.set for it in items_for(s)]
    if a.cmd in ("restore", "run"):
        # chains are split after their last GPU step: that prefix runs sequentially in this
        # process (one model in memory), everything after it runs in the CPU pool.
        def last_gpu(spec):
            idx = [i for i, (n, _) in enumerate(parse_method(spec)) if n in GPU_METHODS]
            return idx[-1] if idx else -1
        def first_gpu(spec):
            return next(i for i, (n, _) in enumerate(parse_method(spec)) if n in GPU_METHODS)
        # CPU steps that come BEFORE the first GPU step (e.g. wiener>unet) -> pool first
        pre_cpu = []
        for m, it in jobs:
            if last_gpu(m) >= 0 and first_gpu(m) > 0:
                p = ">".join(m.split(">")[:first_gpu(m)])
                if (p, it) not in pre_cpu:
                    pre_cpu.append((p, it))
        if pre_cpu:
            with Pool(a.jobs) as pool:
                for i, _ in enumerate(pool.imap_unordered(restore_one, pre_cpu), 1):
                    if i % 20 == 0 or i == len(pre_cpu):
                        print(f"restore cpu-prefix {i}/{len(pre_cpu)}", flush=True)
        gpu = []
        for m, it in jobs:
            k = last_gpu(m)
            if k >= 0:
                pre = ">".join(m.split(">")[:k + 1])
                if (pre, it) not in gpu:
                    gpu.append((pre, it))
        for i, j in enumerate(gpu, 1):  # GPU: sequential in this process
            restore_one(j)
            if i % 10 == 0 or i == len(gpu):
                print(f"restore gpu {i}/{len(gpu)}", flush=True)
        cpu = [j for j in jobs if j not in gpu]
        if cpu:
            with Pool(a.jobs) as pool:
                for i, _ in enumerate(pool.imap_unordered(restore_one, cpu), 1):
                    if i % 20 == 0 or i == len(cpu):
                        print(f"restore cpu {i}/{len(cpu)}", flush=True)
    if a.cmd in ("score", "run"):
        with Pool(a.jobs) as pool:
            rows = []
            for i, r in enumerate(pool.imap_unordered(score_one, jobs), 1):
                rows.append(r)
                if i % 40 == 0 or i == len(jobs):
                    print(f"score {i}/{len(jobs)}", flush=True)
        name = a.name or (tag("+".join(a.method))[:80] + "__" + tag("+".join(a.set))[:60])
        write_csv(os.path.join(SCORES, name + ".csv"), rows)
        for o in summarize(rows, keys=("set", "split", "method"), extra=("type",)):
            print("  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in o.items()))


if __name__ == "__main__":
    main()
