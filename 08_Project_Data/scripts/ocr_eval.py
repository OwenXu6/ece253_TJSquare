"""OCR + CER/WER evaluation, and photo->original registration, shared by all sets.

  * register(): SIFT + RANSAC homography from a captured photo to the clean
    original (1600 px long side). The homography is saved so that *restored*
    versions of the same photo can be warped identically before OCR.
  * ocr(): Tesseract 5 (LSTM), language per document (eng / fra).
  * cer()/wer(): Levenshtein on normalised text (NFKC, unified quotes/dashes,
    collapsed whitespace). Reported as edit distance / reference length.

CLI:
  python3 ocr_eval.py register  processed/sdqa            # all core photos -> rectified/*.png + H
  python3 ocr_eval.py baseline  processed/sdqa  [--split train]   # OCR raw + rectified -> CSV
  python3 ocr_eval.py synthetic [--split val] [--limit-pages N]   # OCR clean/degraded synthetic -> CSV
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys
import unicodedata

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)


# ------------------------------------------------------------------ metrics
_TRANS = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-",
                        "—": "-", "−": "-", " ": " ", "ﬁ": "fi", "ﬂ": "fl"})


def normalize(t: str) -> str:
    t = unicodedata.normalize("NFKC", t).translate(_TRANS)
    t = re.sub(r"-\n(?=[a-z])", "", t)  # undo end-of-line hyphenation
    return re.sub(r"\s+", " ", t).strip()


def levenshtein(a, b) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str) -> float:
    r, h = normalize(ref), normalize(hyp)
    try:
        import jiwer
        return jiwer.cer(r, h) if r else float("nan")
    except Exception:  # noqa: BLE001
        return levenshtein(r, h) / max(1, len(r))


def wer(ref: str, hyp: str) -> float:
    r, h = normalize(ref), normalize(hyp)
    try:
        import jiwer
        return jiwer.wer(r, h) if r else float("nan")
    except Exception:  # noqa: BLE001
        return levenshtein(r.split(), h.split()) / max(1, len(r.split()))


def ocr(img_bgr: np.ndarray, lang: str = "eng", psm: int = 3) -> str:
    import pytesseract
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return pytesseract.image_to_string(rgb, lang=lang, config=f"--oem 1 --psm {psm}")


# ------------------------------------------------------------- registration
def register(photo_bgr: np.ndarray, clean_bgr: np.ndarray, work_long=1600):
    """Return (H, n_inliers) mapping photo pixels (at original photo res) -> clean pixels."""
    g1 = cv2.cvtColor(photo_bgr, cv2.COLOR_BGR2GRAY)
    s = work_long / max(g1.shape)
    g1s = cv2.resize(g1, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    g2 = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(2.0, (8, 8))  # makes features robust to shadows
    sift = cv2.SIFT_create(nfeatures=8000)
    k1, d1 = sift.detectAndCompute(clahe.apply(g1s), None)
    k2, d2 = sift.detectAndCompute(clahe.apply(g2), None)
    if d1 is None or d2 is None or len(k1) < 10 or len(k2) < 10:
        return None, 0
    m = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 5}, {"checks": 64}).knnMatch(d1, d2, k=2)
    good = [a for a, b in (p for p in m if len(p) == 2) if a.distance < 0.75 * b.distance]
    if len(good) < 12:
        return None, len(good)
    src = np.float32([k1[g.queryIdx].pt for g in good]) / s
    dst = np.float32([k2[g.trainIdx].pt for g in good])
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 4.0, maxIters=5000)
    return H, int(inl.sum()) if inl is not None else 0


def warp(photo_bgr, H, size_wh):
    return cv2.warpPerspective(photo_bgr, H, tuple(size_wh), flags=cv2.INTER_AREA,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))


# ---------------------------------------------------------------- commands
DOCS = None  # optional filter, set from --docs


def sdqa_docs(root, split=None):
    pat = os.path.join(root, split or "*", "D*")
    return sorted(d for d in glob.glob(pat) if DOCS is None or os.path.basename(d) in DOCS)


def ecc_refine(photo_bgr, H0, clean_bgr, scale=0.5, sigma=3.0):
    """Refine a photo->clean homography with ECC at low resolution (robust to blur).
    Returns (H, ecc_score); H0 is returned unchanged if ECC fails / does not improve."""
    size = (clean_bgr.shape[1], clean_bgr.shape[0])
    warped = cv2.cvtColor(warp(photo_bgr, H0, size), cv2.COLOR_BGR2GRAY)
    tmpl = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2GRAY)
    f = lambda g: cv2.GaussianBlur(cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
                                   (0, 0), sigma).astype(np.float32)
    a, b = f(tmpl), f(warped)
    W = np.eye(3, dtype=np.float32)
    try:
        cc, W = cv2.findTransformECC(a, b, W, cv2.MOTION_HOMOGRAPHY,
                                     (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), None, 5)
    except cv2.error:
        return H0, float("nan")
    S = np.diag([scale, scale, 1.0])
    W_full = np.linalg.inv(S) @ W.astype(np.float64) @ S
    H1 = np.linalg.inv(W_full) @ H0
    # guard against divergence: ECC should only nudge the alignment
    h, w = clean_bgr.shape[:2]
    c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    move = np.abs(cv2.perspectiveTransform(c, W_full.astype(np.float32)) - c).max()
    if not np.isfinite(move) or move > 0.05 * np.hypot(w, h):
        return H0, float("nan")
    return H1, float(cc)


def ncc(photo_bgr, H, clean_bgr, scale=0.5, sigma=3.0):
    size = (clean_bgr.shape[1], clean_bgr.shape[0])
    f = lambda g: cv2.GaussianBlur(cv2.resize(cv2.cvtColor(g, cv2.COLOR_BGR2GRAY), None, fx=scale, fy=scale),
                                   (0, 0), sigma).astype(np.float32).ravel()
    a, b = f(clean_bgr), f(warp(photo_bgr, H, size))
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def paper_mask(photo_bgr, work=800):
    s = work / max(photo_bgr.shape[:2])
    small = cv2.resize(photo_bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.int16)
    f = np.clip((hsv[..., 2] - hsv[..., 1] + 255) // 2, 0, 255).astype(np.uint8)
    _, m = cv2.threshold(cv2.GaussianBlur(f, (0, 0), 2), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return small, m, s


def text_rect(img_bgr, mask=None, work=800):
    """Rotated bounding box of all text strokes (blackhat), optionally inside a paper mask."""
    s = work / max(img_bgr.shape[:2])
    g = cv2.cvtColor(cv2.resize(img_bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, np.ones((15, 15), np.uint8))
    _, t = cv2.threshold(bh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if mask is not None:
        t &= cv2.erode(cv2.resize(mask, (t.shape[1], t.shape[0]), interpolation=cv2.INTER_NEAREST),
                       np.ones((9, 9), np.uint8))
    t = cv2.morphologyEx(t, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(t, np.ones((7, 7), np.uint8)))
    keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 150]
    pts = np.column_stack(np.nonzero(np.isin(lab, keep) & (t > 0)))[:, ::-1].astype(np.float32)
    if len(pts) < 50:
        return None
    box = cv2.boxPoints(cv2.minAreaRect(pts)).astype(np.float32) / s
    ctr = box.mean(0)
    return box[np.argsort(np.arctan2(box[:, 1] - ctr[1], box[:, 0] - ctr[0]))]


def page_quad(photo_bgr, work=800):
    """Page corners in a SmartDoc-QA photo (white/grey paper on a saturated red background).
    Robust to blur and shadows because it uses colour saturation, not texture."""
    s = work / max(photo_bgr.shape[:2])
    small = cv2.resize(photo_bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.int16)
    # paper = bright AND unsaturated; background is saturated red (day) or dark (night lamp)
    f = np.clip((hsv[..., 2] - hsv[..., 1] + 255) // 2, 0, 255).astype(np.uint8)
    f = cv2.GaussianBlur(f, (0, 0), 2)
    _, m = cv2.threshold(f, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < 0.1 * m.size:
        return None
    hull = cv2.convexHull(c)
    q = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True).reshape(-1, 2)
    if len(q) != 4:
        q = cv2.boxPoints(cv2.minAreaRect(hull))
    q = q.astype(np.float32) / s
    ctr = q.mean(0)  # order counter-clockwise starting anywhere (orientation resolved later)
    ang = np.arctan2(q[:, 1] - ctr[1], q[:, 0] - ctr[0])
    return q[np.argsort(ang)]


_CONTENT_CACHE = {}


def content_mask(clean_bgr, scale=0.25):
    """Region of the clean page that is actual document content (text block, slightly
    expanded). Receipt originals carry a white scan margin that is red tablecloth in the
    photos, so the alignment check must ignore it."""
    key = (clean_bgr.shape, int(clean_bgr[::97, ::89].sum()))
    if key not in _CONTENT_CACHE:
        h, w = clean_bgr.shape[:2]
        m = np.zeros((int(h * scale), int(w * scale)), np.uint8)
        q = text_rect(clean_bgr)
        if q is None:
            m[:] = 1
        else:
            c = q.mean(0)
            q = (c + (q - c) * 1.03) * scale
            cv2.fillConvexPoly(m, q.astype(np.int32), 1)
        _CONTENT_CACHE[key] = m.astype(bool)
    return _CONTENT_CACHE[key]


def red_fraction(photo_bgr, H, clean_bgr):
    """Fraction of red-background pixels inside the document content area after warping
    (0 = content fully on paper). Robust to shadows, unlike intensity correlation."""
    w = warp(photo_bgr, H, (clean_bgr.shape[1], clean_bgr.shape[0]))
    m = content_mask(clean_bgr)
    hsv = cv2.cvtColor(cv2.resize(w, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    red = ((hsv[..., 0] < 12) | (hsv[..., 0] > 168)) & (hsv[..., 1] > 110) & (hsv[..., 2] > 40)
    return float(red[m].mean())


def plausible(H, photo_bgr, clean_bgr):
    """Page outline implied by H must be a convex quad covering 2-100 % of the photo
    (receipts are small in the frame)."""
    if H is None or not np.all(np.isfinite(H)):
        return False
    h, w = clean_bgr.shape[:2]
    try:
        q = cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2),
                                     np.linalg.inv(H)).reshape(-1, 2)
    except np.linalg.LinAlgError:
        return False
    area = cv2.contourArea(q.astype(np.float32))
    ph, pw = photo_bgr.shape[:2]
    return cv2.isContourConvex(q.astype(np.float32)) and 0.02 * ph * pw < area < 1.0 * ph * pw


def up_angle(H, clean_bgr):
    """Direction in the photo of the clean page's 'up' vector (centre -> top-centre)."""
    h, w = clean_bgr.shape[:2]
    p = cv2.perspectiveTransform(np.float32([[w / 2, h / 2], [w / 2, 0]]).reshape(-1, 1, 2),
                                 np.linalg.inv(H)).reshape(-1, 2)
    return float(np.arctan2(p[1, 1] - p[0, 1], p[1, 0] - p[0, 0]))


def solve_quad(q_photo, q_clean, photo_bgr, clean_bgr, ref_up=None):
    """Homography mapping photo quad -> clean quad; orientation by ref_up (or NCC)."""
    cands = []
    for k in range(4):
        for qq in (np.roll(q_photo, -k, 0), np.roll(q_photo[::-1], -k, 0)):
            H = cv2.getPerspectiveTransform(qq, q_clean)
            if np.linalg.det(H[:2, :2]) > 0:
                cands.append(H)
    if ref_up is not None:
        d = lambda H: abs((up_angle(H, clean_bgr) - ref_up + np.pi) % (2 * np.pi) - np.pi)
        H = min(cands, key=d)
    else:
        H = max(cands, key=lambda H: ncc(photo_bgr, H, clean_bgr, scale=0.25, sigma=6))
    H2, cc = ecc_refine(photo_bgr, H, clean_bgr)
    return (H2 if np.isfinite(cc) else H), cc


def register_quad(photo_bgr, clean_bgr, ref_up=None):
    """Page outline (paper vs red/dark background) -> clean page corners."""
    q = page_quad(photo_bgr)
    if q is None:
        return None, float("nan")
    h, w = clean_bgr.shape[:2]
    dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    return solve_quad(q, dst, photo_bgr, clean_bgr, ref_up)


def register_textblock(photo_bgr, clean_bgr, ref_up=None):
    """Fallback when the page outline is unreliable (lamp hot-spots): text block -> text block."""
    _, m, _ = paper_mask(photo_bgr)
    qp, qc = text_rect(photo_bgr, m), text_rect(clean_bgr)
    if qp is None or qc is None:
        return None, float("nan")
    return solve_quad(qp, qc, photo_bgr, clean_bgr, ref_up)


def cmd_register(root, split=None, min_inliers=40, max_red=0.02):
    """Sharp captures: SIFT+RANSAC (sub-pixel). Blurred captures or SIFT failures:
    page-quad detection on the red background + orientation search + ECC refinement.
    Quality check: red-background fraction inside the warped page."""
    rows = []
    for ddir in sdqa_docs(root, split):
        pid = os.path.basename(ddir)
        if not os.path.exists(os.path.join(ddir, "capture_params.json")):
            print(pid, "skipped (not fully extracted yet)")
            continue
        clean = cv2.imread(os.path.join(ROOT, "processed/clean_sources/sdqa", pid, "clean.png"))
        meta = json.load(open(os.path.join(ddir, "capture_params.json")))
        ref_angle = {}  # phone -> orientation from a sharp SIFT registration
        caps = sorted(meta["captures"], key=lambda c: c["blur"] != "none")  # sharp first
        for c in caps:
            path = os.path.join(ddir, c["path"])
            if c["role"] == "extended" or not os.path.exists(path):
                continue
            photo = cv2.imread(path)
            H, n, method = None, 0, ""
            if c["blur"] == "none":
                H, n = register(photo, clean)
                method = "sift"
                if not plausible(H, photo, clean):
                    H, n = None, 0
                elif n >= min_inliers and red_fraction(photo, H, clean) <= max_red:
                    ref_angle.setdefault(c["phone"], up_angle(H, clean))
            red = red_fraction(photo, H, clean) if H is not None else 1.0
            if H is None or n < min_inliers or red > max_red:
                cands = [(red, H, method)] if H is not None else []
                Hq, _ = register_quad(photo, clean, ref_angle.get(c["phone"]))
                if plausible(Hq, photo, clean):
                    cands.append((red_fraction(photo, Hq, clean), Hq, "page_quad+ecc"))
                if not cands or min(cands, key=lambda t: t[0])[0] > max_red:
                    Ht, _ = register_textblock(photo, clean, ref_angle.get(c["phone"]))
                    if plausible(Ht, photo, clean):
                        cands.append((red_fraction(photo, Ht, clean), Ht, "text_block+ecc"))
                if cands:
                    red, H, method = min(cands, key=lambda t: t[0])
                if c["phone"] not in ref_angle:
                    method += "(orient=ncc)"
            ok = red <= max_red
            out = os.path.join(ddir, "rectified", c["phone"], c["role"] + ".png")
            os.makedirs(os.path.dirname(out), exist_ok=True)
            if H is not None:
                cv2.imwrite(out, warp(photo, H, (clean.shape[1], clean.shape[0])))
            c["registration"] = {"ok": ok, "method": method, "sift_inliers": n, "red_fraction": round(red, 4),
                                 "H_photo_to_clean": H.tolist() if H is not None else None,
                                 "clean_size_wh": [clean.shape[1], clean.shape[0]]}
            rows.append((pid, c["phone"], c["role"], ok, method, round(red, 4)))
            print(*rows[-1])
        json.dump(meta, open(os.path.join(ddir, "capture_params.json"), "w"), indent=1)
    fails = [r for r in rows if not r[3]]
    print(f"registered {len(rows) - len(fails)}/{len(rows)}; failures: {fails}")


def cmd_baseline(root, split=None):
    out_csv = os.path.join(ROOT, "results", f"baseline_sdqa_{split or 'all'}.csv")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    rows = []
    for ddir in sdqa_docs(root, split):
        pid = os.path.basename(ddir)
        meta = json.load(open(os.path.join(ddir, "capture_params.json")))
        ref = open(os.path.join(ddir, "transcript.txt"), encoding="utf-8").read()
        lang = meta["lang"]
        for c in meta["captures"]:
            if c["role"] == "extended" or not os.path.exists(os.path.join(ddir, c["path"])):
                continue
            reg_ok = c.get("registration", {}).get("ok", False)
            for variant, path in (("raw", os.path.join(ddir, c["path"])),
                                  ("rectified", os.path.join(ddir, "rectified", c["phone"], c["role"] + ".png"))):
                if not os.path.exists(path) or (variant == "rectified" and not reg_ok):
                    continue
                hyp = ocr(cv2.imread(path), lang)
                rows.append({"doc": pid, "split": meta["split"], "category": meta["category"], "lang": lang,
                             "phone": c["phone"], "role": c["role"], "input": variant,
                             "cer": round(cer(ref, hyp), 4), "wer": round(wer(ref, hyp), 4)})
                print(rows[-1])
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("->", out_csv)


def cmd_synthetic(split=None, limit_pages=None):
    idx = list(csv.DictReader(open(os.path.join(ROOT, "meta/synthetic_index.csv"))))
    pages = sorted({(r["split"], r["page_id"], r["lang"]) for r in idx if not split or r["split"] == split})
    if limit_pages:
        pages = pages[:limit_pages]
    out_csv = os.path.join(ROOT, "results", f"baseline_synthetic_{split or 'all'}.csv")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    rows = []
    for sp, pid, lang in pages:
        d = os.path.join(ROOT, "processed/synthetic", sp, pid)
        ref = open(os.path.join(d, "transcript.txt"), encoding="utf-8").read()
        variants = ["clean"] + [r["variant"] for r in idx if r["page_id"] == pid]
        for v in variants:
            hyp = ocr(cv2.imread(os.path.join(d, v + ".png")), lang or "eng")
            rows.append({"page_id": pid, "split": sp, "lang": lang, "variant": v,
                         "cer": round(cer(ref, hyp), 4), "wer": round(wer(ref, hyp), 4)})
        print(pid, "clean CER", rows[-len(variants)]["cer"])
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("->", out_csv)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["register", "baseline", "synthetic"])
    ap.add_argument("root", nargs="?", default=os.path.join(ROOT, "processed/sdqa"))
    ap.add_argument("--split")
    ap.add_argument("--limit-pages", type=int)
    ap.add_argument("--docs", help="comma-separated, e.g. D21,D22")
    a = ap.parse_args()
    if a.docs:
        DOCS = set(a.docs.split(","))
    {"register": lambda: cmd_register(a.root, a.split),
     "baseline": lambda: cmd_baseline(a.root, a.split),
     "synthetic": lambda: cmd_synthetic(a.split, a.limit_pages)}[a.cmd]()
