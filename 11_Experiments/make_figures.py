"""Qualitative figures for the report (public test data only; no own photos with personal info).
Examples are NOT hand-picked: for each figure the test item whose CER under the selected method is
closest to that set's median per-item CER is shown, cropped to a fixed central window.

    python3 make_figures.py
"""
from __future__ import annotations

import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))
from common import load_gray  # noqa: E402
from run import items_for, out_path  # noqa: E402

FIG = os.path.join(os.path.dirname(HERE), "12_Final_Report", "figs")
F = "mprnet:weights=runs/mprnet_ft_eta0/best.pth"
I, U, D = "morph:close=15", "unet:ckpt=gain_ub_s", "wiener:lam=0.01,boundary=reflect"


def per_item(score_glob, setname, method, typ):
    import glob
    out = {}
    for f in glob.glob(os.path.join(HERE, "scores", score_glob)):
        for r in csv.DictReader(open(f)):
            if r["set"] == setname and r["method"] == method and r["type"] == typ and r.get("cer") not in (None, "", "nan"):
                out[r["id"]] = float(r["cer"])
    return out


def median_item(score_glob, setspec, method, typ):
    items = {it["id"]: it for it in items_for(setspec)}
    c = per_item(score_glob, items[next(iter(items))]["set"], method, typ)
    c = {k: v for k, v in c.items() if k in items}
    med = float(np.median(list(c.values())))
    k = min(c, key=lambda k: (abs(c[k] - med), k))
    return items[k], c


def crop(x, cy=0.42, h=0.16, w=0.55):
    H, W = x.shape
    y0, x0 = int(H * cy - H * h / 2), int(W * (0.5 - w / 2))
    return x[y0:y0 + int(H * h), x0:x0 + int(W * w)]


def panel(item, cols, name, title, cy=0.42):
    imgs = []
    for lab, m in cols:
        p = item["clean"] if m == "clean" else (item["path"] if m == "input" else out_path(m, item))
        imgs.append((lab, crop(load_gray(p), cy)))
    fig, ax = plt.subplots(1, len(imgs), figsize=(2.2 * len(imgs), 1.25), dpi=200)
    for a, (lab, im) in zip(np.atleast_1d(ax), imgs):
        a.imshow(im, cmap="gray", vmin=0, vmax=1, interpolation="lanczos")
        a.set_title(lab, fontsize=7, pad=2)
        a.axis("off")
    fig.suptitle(title, fontsize=7, y=1.04)
    plt.subplots_adjust(wspace=0.03, left=0.005, right=0.995, top=0.88, bottom=0.01)
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", name, item["id"])


def cer_label(c, it):
    return f" ({100 * c[it['id']]:.0f}%)" if it["id"] in c else ""


def main():
    # illumination: SD7K test (paired target) and SmartDoc-QA real shadow
    it, _ = median_item("test_illum_unet.csv", "sd7k:test", U, "illumination")
    panel(it, [("Input", "input"), ("Morphology", I), ("U-Net", U), ("Target", "clean")], "fig_illum_sd7k.png",
          "SD7K re-split test example")
    it, _ = median_item("test_illum_unet.csv", "sdqa:test:illumination", U, "illumination")
    panel(it, [("Input", "input"), ("Morphology", I), ("U-Net", U)], "fig_illum_sdqa.png", f"SmartDoc-QA test {it['id']}")
    # motion: SmartDoc-QA real hand shake and synthetic 11 px
    if os.path.exists(os.path.join(HERE, "scores", "test_motion_mprnet.csv")):
        it, _ = median_item("test_motion_mprnet.csv", "sdqa:test:motion", F, "motion")
        panel(it, [("Input", "input"), ("Blind Wiener", D), ("MPRNet", "mprnet"), ("MPRNet-ft", F)],
              "fig_motion_sdqa.png", f"SmartDoc-QA test {it['id']}")
        synth = [x for x in items_for("synth:test:motion") if x["length"] == "11" and x["lang"] == "eng"]
        c = per_item("test_motion_mprnet.csv", "synthetic", F, "motion")
        med = float(np.median([c[x["id"]] for x in synth if x["id"] in c]))
        it = min((x for x in synth if x["id"] in c), key=lambda x: (abs(c[x["id"]] - med), x["id"]))
        panel(it, [("Input", "input"), ("Blind Wiener", D), ("MPRNet", "mprnet"), ("MPRNet-ft", F), ("Clean", "clean")],
              "fig_motion_synth.png", f"Synthetic test {it['id']} (11 px)")
    if os.path.exists(os.path.join(HERE, "scores", "test_joint_learned.csv")):
        it, _ = median_item("test_joint_learned.csv", "sdqa:test:combined", f"{F}>{I}", "combined")
        panel(it, [("Input", "input"), (r"$D_{wiener}(I_{morph})$ (classical)", f"{I}>{D}"),
                   (r"$D_{mpr}$ only", F), (r"$I_{morph}(D_{mpr})$ (final)", f"{F}>{I}"), (r"$D_{mpr}(I_{unet})$", f"{U}>{F}")],
              "fig_joint_sdqa.png", f"SmartDoc-QA test {it['id']}")


if __name__ == "__main__":
    main()
