"""Write LaTeX tables for 12_Final_Report/tables/ from scores/*.csv.
Missing score files/methods are shown as '--' so the script can be re-run as results arrive.

    python3 make_report_tables.py
"""
from __future__ import annotations

import glob
import os

from report_tables import load, table

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "12_Final_Report", "tables")
F = "mprnet:weights=runs/mprnet_ft_eta0/best.pth"
I, U, D = "morph:close=15", "unet:ckpt=gain_ub_s", "wiener:lam=0.01,boundary=reflect"
D_OR = "wiener_oracle:lam=0.001,boundary=reflect"


def results(pattern):
    files = sorted(glob.glob(os.path.join(HERE, "scores", pattern)))
    return {(o["set"], o["type"], o["method"]): o for o in table(load(files))} if files else {}


def cell(R, s, t, m, key="cer", ci=False):
    o = R.get((s, t, m))
    if not o or o.get(key) is None:
        return "--"
    v = o[key]
    txt = f"{100 * v:.1f}" if key in ("cer", "wer") else (f"{v:.2f}" if key == "psnr" else f"{v:.3f}")
    if ci and "d_lo" in o and o["d_hi"] < 0:
        txt = r"\textbf{" + txt + "}"  # CER reduction vs input significant (doc bootstrap)
    return txt


def write(name, body):
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, name), "w").write(body)
    print("wrote", name)


def illum():
    R = results("test_illum_*.csv")
    rows = [("SD7K (re-split)", "sd7k", "illumination", True), ("Kligler$^\\dagger$", "kligler", "illumination", True),
            ("Jung$^\\dagger$", "jung", "illumination", True), ("SmartDoc-QA shadows", "sdqa", "illumination", False),
            ("Synthetic shading", "synthetic", "illumination", True), ("SmartDoc-QA sharp ref.", "sdqa", "clean", False)]
    ms = [("input", "Input"), (I, "Morph."), (U, "U-Net"), ("unet:ckpt=gain_b_s", "U-Net$_{b}$")]
    L = [r"\begin{table*}[t]\centering\small\setlength{\tabcolsep}{6pt}",
         r"\caption{Illumination, held-out test. CER (\%, character-weighted) and PSNR (dB) where paired targets exist. "
         r"Bold: CER reduction vs.\ input whose 95\% document-bootstrap CI excludes 0. U-Net = selected (unbounded gain); "
         r"U-Net$_b$ = bounded proposal variant. $^\dagger$pseudo-transcripts, test only.}\label{tab:illum}",
         r"\begin{tabular}{@{}l" + "c" * len(ms) + "|" + "c" * (len(ms) - 1) + r"@{}}\toprule",
         " & \\multicolumn{%d}{c|}{CER $\\downarrow$} & \\multicolumn{%d}{c}{PSNR $\\uparrow$}\\\\" % (len(ms), len(ms) - 1),
         "Dataset & " + " & ".join(n for _, n in ms) + " & " + " & ".join(n for _, n in ms[1:]) + r"\\\midrule"]
    for lab, s, t, has_psnr in rows:
        c = [cell(R, s, t, m, ci=True) for m, _ in ms]
        p = [cell(R, s, t, m, "psnr") if has_psnr else "--" for m, _ in ms[1:]]
        L.append(lab + " & " + " & ".join(c) + " & " + " & ".join(p) + r"\\")
    L += [r"\bottomrule\end{tabular}\end{table*}"]
    write("illum.tex", "\n".join(L) + "\n")


def motion():
    R = results("test_motion_*.csv")
    rows = [("Synthetic line PSFs", "synthetic", "motion"), ("SmartDoc-QA hand shake", "sdqa", "motion"),
            ("Hradi\\v{s} text crops$^\\dagger$", "hradis", "motion")]
    ms = [("input", "Input"), (D, "Wiener"), ("mprnet", "MPRNet"), (F, "MPRNet-ft"), (D_OR, "Wiener$^\\ast$")]
    L = [r"\begin{table*}[t]\centering\small\setlength{\tabcolsep}{6pt}",
         r"\caption{Motion blur, held-out test, CER (\%). Wiener = blind PSF search; MPRNet = pretrained; MPRNet-ft = fine-tuned "
         r"on synthetic training documents ($\eta=0$, selected on validation). $^\ast$Known-kernel diagnostic, not a deployable method. "
         r"Bold as in Table~\ref{tab:illum}.}\label{tab:motion}",
         r"\begin{tabular}{@{}l" + "c" * len(ms) + r"@{}}\toprule",
         "Dataset & " + " & ".join(n for _, n in ms) + r"\\\midrule"]
    for lab, s, t in rows:
        L.append(lab + " & " + " & ".join(cell(R, s, t, m, ci=True) for m, _ in ms) + r"\\")
    L.append(r"\midrule\multicolumn{%d}{@{}l}{\emph{PSNR (dB), synthetic}}\\" % (len(ms) + 1))
    L.append("Synthetic & " + " & ".join(cell(R, "synthetic", "motion", m, "psnr") for m, _ in ms) + r"\\")
    L += [r"\bottomrule\end{tabular}\end{table*}"]
    write("motion.tex", "\n".join(L) + "\n")


def joint():
    R = results("test_joint_*.csv")
    pipes = [("input", "Input"), (I, "$I_{morph}$"), (U, "$I_{unet}$"), (D, "$D_{wiener}$"), (F, "$D_{mpr}$"),
             (f"{I}>{D}", "$D_{wiener}(I_{morph})$"), (f"{D}>{I}", "$I_{morph}(D_{wiener})$"),
             (f"{U}>{D}", "$D_{wiener}(I_{unet})$"), (f"{D}>{U}", "$I_{unet}(D_{wiener})$"),
             (f"{I}>{F}", "$D_{mpr}(I_{morph})$"), (f"{F}>{I}", "$I_{morph}(D_{mpr})^\\star$"),
             (f"{U}>{F}", "$D_{mpr}(I_{unet})$"), (f"{F}>{U}", "$I_{unet}(D_{mpr})$")]
    L = [r"\begin{table}[tb]\centering\small",
         r"\caption{Joint artifacts (shading + motion), held-out test, CER (\%). $D(I(Y))$: illumination first. "
         r"$^\star$Final pipeline, frozen on validation (Table~\ref{tab:joint_val}) before any test result was inspected. "
         r"Bold as in Table~\ref{tab:illum}.}\label{tab:joint}",
         r"\begin{tabular}{@{}lccc@{}}\toprule",
         r"Pipeline & Synthetic & SmartDoc-QA & PSNR (syn.)\\\midrule"]
    for m, lab in pipes:
        L.append(lab + " & " + cell(R, "synthetic", "combined", m, ci=True) + " & " + cell(R, "sdqa", "combined", m, ci=True)
                 + " & " + cell(R, "synthetic", "combined", m, "psnr") + r"\\")
        if m in (F, f"{D}>{U}"):
            L.append(r"\midrule")
    L += [r"\bottomrule\end{tabular}\end{table}"]
    write("joint.tex", "\n".join(L) + "\n")


def joint_val():
    V = results("val_joint_*.csv")
    pairs = [(I, D, "Morph.", "Wiener"), (U, D, "U-Net", "Wiener"), (I, F, "Morph.", "MPRNet-ft"), (U, F, "U-Net", "MPRNet-ft")]
    L = [r"\begin{table}[tb]\centering\small\setlength{\tabcolsep}{3pt}",
         r"\caption{Processing order on VALIDATION joint artifacts, CER (\%), synthetic / SmartDoc-QA. "
         r"Input: " + cell(V, "synthetic", "combined", "input") + " / " + cell(V, "sdqa", "combined", "input") + r".}\label{tab:joint_val}",
         r"\begin{tabular}{@{}llcc@{}}\toprule $I$ & $D$ & $D(I(Y))$ & $I(D(Y))$\\\midrule"]
    for i, d, ln, dn in pairs:
        a = cell(V, "synthetic", "combined", f"{i}>{d}") + " / " + cell(V, "sdqa", "combined", f"{i}>{d}")
        b = cell(V, "synthetic", "combined", f"{d}>{i}") + " / " + cell(V, "sdqa", "combined", f"{d}>{i}")
        L.append(f"{ln} & {dn} & {a} & {b}" + r"\\")
    L += [r"\bottomrule\end{tabular}\end{table}"]
    write("joint_val.tex", "\n".join(L) + "\n")


def ablation():
    V = results("val_*.csv")
    def r(lab, s, t, m, psnr=False):
        return lab + " & " + cell(V, s, t, m) + (" & " + cell(V, s, t, m, "psnr") if psnr else " & --") + r"\\"
    L = [r"\begin{table}[tb]\centering\small\setlength{\tabcolsep}{4pt}",
         r"\caption{Validation ablations used for every frozen choice (CER \%, PSNR dB). Test data were not used.}\label{tab:ablation}",
         r"\begin{tabular}{@{}llcc@{}}\toprule Choice & Setting & CER & PSNR\\\midrule"]
    for c in (15, 31, 61):
        L.append(r(f"Closing $s$ (SD7K) & {c}", "sd7k", "illumination", f"morph:close={c}", True))
    L.append(r"\midrule")
    for ck, lab in (("gain_ub_s", "gain, unbounded"), ("gain_b_s", "gain $[1,4]$, smoothed"),
                    ("gain_b_ns", "gain $[1,4]$, no smoothing/TV"), ("direct", "direct output")):
        L.append(r(f"U-Net (SD7K) & {lab}", "sd7k", "illumination", f"unet:ckpt={ck}", True))
    for ck, lab in (("gain_ub_s", "gain, unbounded"), ("gain_b_s", "gain $[1,4]$, smoothed"),
                    ("gain_b_ns", "no smoothing/TV"), ("direct", "direct output")):
        L.append(r(f"U-Net (SDQA) & {lab}", "sdqa", "illumination", f"unet:ckpt={ck}"))
    L.append(r"\midrule")
    for lam in ("0.001", "0.01", "0.1"):
        L.append(r(f"Wiener $\\lambda$ (real) & {lam}", "sdqa", "motion", f"wiener:lam={lam},boundary=reflect"))
    for b in ("none", "reflect", "taper"):
        L.append(r(f"Boundary (real) & {b}", "sdqa", "motion", f"wiener:lam=0.01,boundary={b}"))
    L.append(r"\midrule")
    for m, lab in (("mprnet", "pretrained"), (F, r"ft, $\eta=0$"), ("mprnet:weights=runs/mprnet_ft_eta0.1/best.pth", r"ft, $\eta=0.1$")):
        L.append(r(f"MPRNet (real) & {lab}", "sdqa", "motion", m))
        L.append(r(f"MPRNet (synthetic) & {lab}", "synthetic", "motion", m, True))
    L += [r"\bottomrule\end{tabular}\end{table}"]
    write("ablation.tex", "\n".join(L) + "\n")


if __name__ == "__main__":
    illum(); motion(); joint(); joint_val(); ablation()
