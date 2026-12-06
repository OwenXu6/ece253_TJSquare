"""Index B-MOD (Brno Mobile OCR Dataset) and build degradation-tagged eval subsets.

B-MOD lines zip: lines/<photo_md5>.jpg_rec_lNNNN.jpg (rectified text-line crops) and
split files {train,valid,test}.{easy,medium,hard} = "<line file> <transcription>".
The official TEST split has no public transcriptions (blind server evaluation),
so our B-MOD evaluation uses the official VALID split; we never train on B-MOD.

Per valid line we compute
  sharpness  = var(Laplacian) of the line resized to 32 px height (lower = blurrier)
  unevenness = coefficient of variation of the estimated paper background along the line
and tag the bottom 20 % sharpness as 'blur', top 20 % unevenness as 'uneven'.

Output: meta/bmod_index.csv (all lines), processed/bmod/valid/<line>.jpg,
        processed/bmod/valid_eval.csv (valid lines + scores + tags + transcript)
"""
import csv
import os
import zipfile

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZIP = os.path.join(ROOT, "raw/bmod/b-mod_lines.zip")


def scores(gray):
    h = 32
    g = cv2.resize(gray, (max(8, int(gray.shape[1] * h / gray.shape[0])), h), interpolation=cv2.INTER_AREA)
    sharp = float(cv2.Laplacian(g.astype(np.float32), cv2.CV_32F).var())
    bg = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((h, h), np.uint8))  # remove dark strokes
    cols = bg.max(0).astype(np.float32)
    k = max(1, len(cols) // 10)  # 10 blocks along the line
    blocks = np.array([cols[i:i + k].mean() for i in range(0, len(cols), k)])
    uneven = float(blocks.std() / (blocks.mean() + 1e-6))
    return sharp, uneven


def main():
    z = zipfile.ZipFile(ZIP)
    rows = []
    for sp in ("train", "valid", "test"):
        for diff in ("easy", "medium", "hard"):
            for line in z.read(f"{sp}.{diff}").decode("utf-8").splitlines():
                if not line.strip():
                    continue
                f, _, text = line.partition(" ")
                rows.append({"file": f, "photo": f.split(".jpg_rec_")[0], "split": sp, "subset": diff,
                             "has_text": bool(text.strip()), "text": text})
    with open(os.path.join(ROOT, "meta/bmod_index.csv"), "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=["file", "photo", "page", "split", "subset", "has_text"])
        w.writeheader()
        for r in rows:  # 'page' = photo id (page ids are not released; photos never cross splits)
            w.writerow({k: r[k] for k in ("file", "photo", "split", "subset", "has_text")} | {"page": r["photo"]})
    out = os.path.join(ROOT, "processed/bmod/valid")
    os.makedirs(out, exist_ok=True)
    val = [r for r in rows if r["split"] == "valid"]
    for r in val:
        p = os.path.join(out, r["file"])
        if not os.path.exists(p):
            open(p, "wb").write(z.read("lines/" + r["file"]))
        r["sharpness"], r["unevenness"] = scores(cv2.imread(p, cv2.IMREAD_GRAYSCALE))
    s_thr = np.percentile([r["sharpness"] for r in val], 20)
    u_thr = np.percentile([r["unevenness"] for r in val], 80)
    for r in val:
        b, u = r["sharpness"] <= s_thr, r["unevenness"] >= u_thr
        r["tag"] = "both" if b and u else "blur" if b else "uneven" if u else "normal"
    with open(os.path.join(ROOT, "processed/bmod/valid_eval.csv"), "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=["file", "photo", "subset", "sharpness", "unevenness", "tag", "text"])
        w.writeheader()
        for r in val:
            w.writerow({k: (round(r[k], 4) if isinstance(r[k], float) else r[k]) for k in w.fieldnames})
    from collections import Counter
    print("lines per split:", Counter(r["split"] for r in rows))
    print("with transcription:", Counter(r["split"] for r in rows if r["has_text"]))
    print("photos per split:", {s: len({r['photo'] for r in rows if r['split'] == s}) for s in ("train", "valid", "test")})
    print("valid tags:", Counter(r["tag"] for r in val), "| official difficulty:", Counter(r["subset"] for r in val))
    print("tag x difficulty:", Counter((r["tag"], r["subset"]) for r in val))


if __name__ == "__main__":
    main()
