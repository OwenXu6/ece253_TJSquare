"""Result tables for the report: character-weighted CER/WER, mean PSNR/SSIM, and a
document-level paired bootstrap 95 % CI of Delta-CER (method - baseline), resampling
documents (pages / SD7K groups), never correlated crops of the same document.

    python3 report_tables.py scores/test_*.csv              # markdown to stdout
    python3 report_tables.py --latex scores/test_*.csv
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict

import numpy as np

PSNR_CAP = 60.0
B = 2000


def load(files):
    rows, seen = [], set()
    for f in files:
        for r in csv.DictReader(open(f)):
            k = (r["method"], r["set"], r["split"], r["id"])  # the same output scored in two files counts once
            if k in seen:
                continue
            seen.add(k)
            for k in ("char_edits", "ref_chars", "word_edits", "ref_words"):
                r[k] = int(float(r[k])) if r.get(k) not in (None, "") else None
            for k in ("psnr", "ssim"):
                r[k] = min(float(r[k]), PSNR_CAP) if r.get(k) not in (None, "") else None
            # real French receipt PHOTOS are reported separately; synthetic sets stay pooled (as in selection)
            if r["set"] == "sdqa" and r.get("lang") and r["lang"] != "eng":
                r["set"] = f"{r['set']}-{r['lang']}"
            rows.append(r)
    return rows


def doc_sums(rows):
    """per document: [char_edits, ref_chars] for rows with a transcript"""
    d = defaultdict(lambda: np.zeros(2))
    for r in rows:
        if r["ref_chars"]:
            d[r["page"]] += (r["char_edits"], r["ref_chars"])
    return d


def boot_delta(rows_m, rows_b, seed=253):
    """paired bootstrap over documents of CER_w(method) - CER_w(baseline)."""
    a, b = doc_sums(rows_m), doc_sums(rows_b)
    docs = sorted(set(a) & set(b))
    if len(docs) < 2:
        return None
    A = np.array([a[k] for k in docs])
    Bm = np.array([b[k] for k in docs])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(docs), (B, len(docs)))
    sa, sb = A[idx].sum(1), Bm[idx].sum(1)
    d = sa[:, 0] / sa[:, 1] - sb[:, 0] / sb[:, 1]
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), len(docs)


def summarize(rows):
    o = {"n": len(rows)}
    ch = [r for r in rows if r["ref_chars"]]
    if ch:
        o["cer"] = sum(r["char_edits"] for r in ch) / sum(r["ref_chars"] for r in ch)
        o["wer"] = sum(r["word_edits"] for r in ch) / sum(r["ref_words"] for r in ch)
    for m in ("psnr", "ssim"):
        v = [r[m] for r in rows if r[m] is not None]
        if v:
            o[m] = float(np.mean(v))
    return o


def table(rows, baseline="input"):
    g = defaultdict(list)
    for r in rows:
        g[(r["set"], r["split"], r["type"], r["method"])].append(r)
    out = []
    for key in sorted({k[:3] for k in g}):
        methods = [k[3] for k in g if k[:3] == key]
        methods.sort(key=lambda m: (m != baseline, m))
        base = g.get(key + (baseline,))
        for m in methods:
            s = summarize(g[key + (m,)])
            if base is not None and m != baseline:
                ci = boot_delta(g[key + (m,)], base)
                if ci:
                    s["d_lo"], s["d_hi"], s["docs"] = ci
            out.append(dict(zip(("set", "split", "type", "method"), key + (m,)), **s))
    return out


def fmt(o, latex=False):
    def p(v, pct=True, d=1):
        if v is None:
            return "--"
        return f"{100 * v:.{d}f}" if pct else f"{v:.{d}f}"
    ci = f"[{100 * o['d_lo']:+.1f}, {100 * o['d_hi']:+.1f}]" if "d_lo" in o else ""
    cells = [o["set"], o["type"], o["method"], str(o["n"]), p(o.get("cer")), p(o.get("wer")), ci,
             p(o.get("psnr"), False, 2), p(o.get("ssim"), False, 3)]
    if latex:
        cells[2] = cells[2].replace("_", r"\_").replace(">", r"$\to$")
        return " & ".join(cells) + r" \\"
    return "| " + " | ".join(cells) + " |"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--latex", action="store_true")
    ap.add_argument("--baseline", default="input")
    a = ap.parse_args()
    res = table(load(a.files), a.baseline)
    if not a.latex:
        print("| set | type | method | n | CER % | WER % | dCER 95% CI (pp, by doc) | PSNR | SSIM |")
        print("|" + "---|" * 9)
    for o in res:
        print(fmt(o, a.latex))
