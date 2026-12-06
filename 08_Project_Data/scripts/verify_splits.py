"""Check that no document / page / shadow-document group crosses train/val/test,
and print the dataset size summary.  Run after any build step.

  python3 verify_splits.py
"""
import csv
import glob
import json
import os
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ok = True


def check(name, pairs):
    """pairs: iterable of (unit_id, split)"""
    global ok
    seen = defaultdict(set)
    for u, s in pairs:
        seen[u].add(s)
    bad = {u: s for u, s in seen.items() if len(s) > 1}
    print(f"[{'OK ' if not bad else 'BAD'}] {name}: {len(seen)} units, "
          f"{dict(Counter(next(iter(s)) for s in seen.values() if len(s) == 1))}")
    if bad:
        ok = False
        print("      leaking units:", list(bad.items())[:10])


# 1. SmartDoc-QA real photos: split fixed per document
sp = json.load(open(os.path.join(ROOT, "meta/splits_sdqa.json")))
doc_split = {d: k for k in ("train", "val", "test") for d in sp[k]}
idx = list(csv.DictReader(open(os.path.join(ROOT, "meta/sdqa_index.csv"))))
check("SmartDoc-QA index (doc)", ((f"D{int(r['doc']):02d}", r["split"]) for r in idx))
on_disk = [(os.path.basename(p), p.split(os.sep)[-2]) for p in glob.glob(os.path.join(ROOT, "processed/sdqa/*/D*"))]
check("SmartDoc-QA organised folders", on_disk)
for d, s in on_disk:
    if doc_split[d] != s:
        ok = False
        print("  folder split mismatch", d, s)
core = Counter((r["split"], r["phone"]) for r in idx if r["core_role"])
print("      core images:", dict(core), " total", sum(core.values()), "| all images", len(idx))

# 2. synthetic: page split must equal source split (SmartDoc pages share the SmartDoc doc split)
p = os.path.join(ROOT, "meta/synthetic_index.csv")
if os.path.exists(p):
    syn = list(csv.DictReader(open(p)))
    check("synthetic (page)", ((r["page_id"], r["split"]) for r in syn))
    for r in syn:
        if r["page_id"].startswith("D") and doc_split[r["page_id"]] != r["split"]:
            ok = False
            print("  synthetic/real split mismatch", r["page_id"])
            break
    core_syn = [r for r in syn if r["type"] != "motion_trajectory"]
    print("      synthetic core samples:", dict(Counter(r["split"] for r in core_syn)), "total", len(core_syn),
          "| pages", dict(Counter(r["split"] for r in syn if r["variant"] == "illum_01")))

# 3. shadow datasets: document groups must not cross splits
for p in sorted(glob.glob(os.path.join(ROOT, "meta/shadow_*.csv"))):
    rows = list(csv.DictReader(open(p)))
    check(os.path.basename(p) + " (doc group)", ((r["group"], r["split"]) for r in rows))

# 4. B-MOD: official split, unit = source page
p = os.path.join(ROOT, "meta/bmod_index.csv")
if os.path.exists(p):
    rows = list(csv.DictReader(open(p)))
    check("B-MOD (photo)", ((r["page"], r["split"]) for r in rows if r["page"]))
    print("      B-MOD lines per split/subset:", dict(Counter((r["split"], r["subset"]) for r in rows)))

# 5. Hradis: test only
p = os.path.join(ROOT, "meta/hradis_index.csv")
if os.path.exists(p):
    rows = list(csv.DictReader(open(p)))
    check("Hradis (crop)", ((r["id"], r["split"]) for r in rows))
    print("      Hradis OCR-usable crops:", sum(r["ocr_usable"] == "True" for r in rows))

# 6. SmartDoc-QA registration status
reg = Counter()
for m in glob.glob(os.path.join(ROOT, "processed/sdqa/*/D*/capture_params.json")):
    for c in json.load(open(m))["captures"]:
        if "registration" in c:
            reg[c["registration"]["ok"]] += 1
print(f"      SmartDoc-QA core photos registered: {reg[True]}/{reg[True] + reg[False]}")

print("ALL CHECKS PASSED" if ok else "LEAKAGE FOUND")
sys.exit(0 if ok else 1)
