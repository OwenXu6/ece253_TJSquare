"""Additional report figures (final report, Handout 7):
  fig_artifacts.png    synthetic degradation model (X, L, k, Y) and the four real SmartDoc-QA capture types
  fig_blur_sweep.png   synthetic motion test CER by kernel length and by kernel angle (from scores/*.csv)
  fig_overview.png     test CER of every method on the three headline real-photo settings (values of Tables 2-4)
  fig_own.png          own pilot photos, page P01 only (generic form instructions, no personal information)

    python3 make_report_figs_extra.py
"""
from __future__ import annotations

import json
import os
from collections import defaultdict

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from report_tables import load  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PROC = os.path.join(ROOT, "08_Project_Data", "processed")
OWN = os.path.join(HERE, "outputs_own")
FIGS = os.path.join(ROOT, "12_Final_Report", "figs")
FINAL = "mprnet_weights=runs_mprnet_ft_eta0_best.pth__then__morph_close=15"
WIENER = "wiener_lam=0.01_boundary=reflect"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
COL = {"input": "#8C98A4", "classical": "#C9822B", "learned": "#0F7C80", "ft": "#15263B", "oracle": "#B23A30"}


def gray(p):
    g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise FileNotFoundError(p)
    return g


def crop_rel(im, box):
    H, W = im.shape[:2]
    return im[int(box[1] * H):int(box[3] * H), int(box[0] * W):int(box[2] * W)]


def fig_artifacts():
    doc = os.path.join(PROC, "synthetic", "test", "D15")
    meta = json.load(open(os.path.join(doc, "combined_i2_L11_A045.json")))
    X = gray(os.path.join(doc, "clean.png"))
    sh = np.load(os.path.join(doc, "illum_02_shading.npz"))
    L = sh[sh.files[0]].astype(np.float32)
    L = L.mean(-1) if L.ndim == 3 else L
    k = np.array(meta["motion"]["kernel"], np.float32)
    Y = gray(os.path.join(doc, "combined_i2_L11_A045.png"))
    box = (0.16, 0.20, 0.60, 0.44)
    real = os.path.join(PROC, "sdqa", "test", "D15", "rectified", "samsung")
    roles = [("reference", "sharp reference"), ("illumination_01", "object shadow"),
             ("motion_02", "2-D hand shake"), ("combined_01", "shadow + shake")]
    fig, ax = plt.subplots(2, 4, figsize=(7.0, 3.55), gridspec_kw={"hspace": 0.28, "wspace": 0.06})
    ax[0, 0].imshow(crop_rel(X, box), cmap="gray", vmin=0, vmax=255); ax[0, 0].set_title("clean $X$")
    ax[0, 1].imshow(L, cmap="magma", vmin=0, vmax=max(1.0, float(L.max()))); ax[0, 1].set_title("illumination $L$ (page)")
    ax[0, 2].imshow(k, cmap="gray_r", interpolation="nearest"); ax[0, 2].set_title("PSF $k$: 11 px, 45$^\\circ$")
    ax[0, 3].imshow(crop_rel(Y, box), cmap="gray", vmin=0, vmax=255); ax[0, 3].set_title("observed $Y$")
    rb = (0.16, 0.20, 0.60, 0.44)
    for j, (r, t) in enumerate(roles):
        ax[1, j].imshow(crop_rel(gray(os.path.join(real, f"{r}.png")), rb), cmap="gray", vmin=0, vmax=255)
        ax[1, j].set_title(t)
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
    fig.text(0.005, 0.73, "synthetic", rotation=90, va="center", fontsize=8, weight="bold")
    fig.text(0.005, 0.28, "real (SmartDoc-QA)", rotation=90, va="center", fontsize=8, weight="bold")
    fig.savefig(os.path.join(FIGS, "fig_artifacts.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def wcer(rows):
    e = sum(r["char_edits"] for r in rows if r["ref_chars"])
    n = sum(r["ref_chars"] for r in rows if r["ref_chars"])
    return 100.0 * e / n if n else np.nan


def fig_blur_sweep():
    rows = load([os.path.join(HERE, "scores", f) for f in ("test_motion_classical_synth.csv", "test_motion_mprnet.csv")])
    rows = [r for r in rows if r["set"] == "synthetic" and r["type"] == "motion"]
    methods = [("input", "input", COL["input"], "o"),
               ("wiener:lam=0.01,boundary=reflect", "blind Wiener", COL["classical"], "s"),
               ("mprnet", "MPRNet (pretrained)", COL["learned"], "^"),
               ("mprnet:weights=runs/mprnet_ft_eta0/best.pth", "MPRNet-ft", COL["ft"], "D"),
               ("wiener_oracle:lam=0.001,boundary=reflect", "Wiener, true PSF", COL["oracle"], "x")]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.2), gridspec_kw={"wspace": 0.25})
    for key, xs, a in (("length", [5, 11, 21], ax[0]), ("angle", [0, 45, 90], ax[1])):
        for m, lab, c, mk in methods:
            g = defaultdict(list)
            for r in rows:
                if r["method"] == m:
                    g[int(float(r[key]))].append(r)
            a.plot(xs, [wcer(g[x]) for x in xs], marker=mk, color=c, label=lab, lw=1.4, ms=4)
        a.set_xticks(xs); a.set_ylabel("CER (%)"); a.set_ylim(0, 105); a.grid(axis="y", lw=0.3, alpha=0.5)
    ax[0].set_xlabel("PSF length (px), pooled over angles")
    ax[1].set_xlabel("PSF angle (deg), pooled over lengths")
    ax[1].legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.savefig(os.path.join(FIGS, "fig_blur_sweep.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig_overview():
    # held-out test CER (%), copied from tables/illum.tex, tables/motion.tex and tables/joint.tex
    groups = [("Shadows\n(SD7K re-split)", [("input", 66.8, "input"), ("morph.", 13.1, "classical"), ("U-Net", 11.3, "learned")]),
              ("Hand shake\n(SmartDoc-QA)", [("input", 42.9, "input"), ("blind Wiener", 42.8, "classical"),
                                             ("MPRNet", 30.3, "learned"), ("MPRNet-ft", 6.9, "ft")]),
              ("Shadow + shake\n(SmartDoc-QA)", [("input", 83.8, "input"), ("best classical", 54.1, "classical"),
                                                 ("MPRNet-ft", 59.0, "learned"), ("final", 24.2, "ft")])]
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    x, ticks, labels = 0.0, [], []
    for name, bars in groups:
        start = x
        for lab, v, c in bars:
            ax.bar(x, v, 0.8, color=COL[c])
            ax.text(x, v + 1.5, f"{v:.1f}", ha="center", fontsize=6)
            ax.text(x, -3, lab, ha="right", va="top", rotation=50, fontsize=6)
            x += 1
        ticks.append((start + x - 1) / 2); labels.append(name)
        x += 0.8
    ax.set_xticks(ticks); ax.set_xticklabels(labels, fontsize=7)
    ax.tick_params(axis="x", length=0, pad=40)
    ax.set_ylabel("test CER (%)"); ax.set_ylim(0, 95); ax.grid(axis="y", lw=0.3, alpha=0.5)
    fig.savefig(os.path.join(FIGS, "fig_overview.png"), dpi=250, bbox_inches="tight")
    plt.close(fig)


def fig_own():
    c04 = [gray(os.path.join(OWN, t, "C04.png")) for t in ("input", FINAL)]
    box = (0.04, 0.47, 0.50, 0.60)
    c01 = [crop_rel(gray(os.path.join(OWN, t, "C01.png")), box) for t in ("input", WIENER, FINAL)]
    fig = plt.figure(figsize=(7.0, 3.3))
    gs = fig.add_gridspec(3, 3, width_ratios=[1, 1, 2.1], wspace=0.04, hspace=0.3)
    for j, (im, t) in enumerate(zip(c04, ("C04 input\n546 words", "C04 final pipeline\n971 words"))):
        a = fig.add_subplot(gs[:, j]); a.imshow(im, cmap="gray", vmin=0, vmax=255); a.set_title(t, fontsize=7)
        a.set_xticks([]); a.set_yticks([])
    for i, (im, t) in enumerate(zip(c01, ("C01 (hand shake) input: 0 words", "C01 blind Wiener: 61 words", "C01 final pipeline: 12 words"))):
        a = fig.add_subplot(gs[i, 2]); a.imshow(im, cmap="gray", vmin=0, vmax=255)
        a.set_title(t, fontsize=7, pad=2); a.set_xticks([]); a.set_yticks([])
    for a in fig.axes:
        for sp in a.spines.values():
            sp.set_visible(False)
    fig.savefig(os.path.join(FIGS, "fig_own.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    for f in (fig_artifacts, fig_blur_sweep, fig_overview, fig_own):
        f()
        print("wrote", f.__name__)
