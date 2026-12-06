"""Render 10 clean English pages with *exact* transcripts and line/cell boxes.

Complements the 30 SmartDoc-QA originals so the synthetic set has 40 pages and
covers the proposal's content types that SmartDoc-QA is light on:
  R01-R04 small / dense body text   (thin strokes)
  R05-R07 number / date / punctuation heavy   (1/l/I, 0/O, decimals)
  R08-R10 simple tables + headings + lists
Split: R01,R02,R05,R08,R09,R03 -> train ; R04,R06 -> val ; R07,R10 -> test (6/2/2)

Each page: clean.png (long side 1600), transcript.txt (reading order),
regions.json (line / cell boxes in clean.png pixel coordinates).
Pages are drawn at 2x and downsampled (INTER_AREA) for realistic anti-aliasing.
"""
from __future__ import annotations

import json
import os
import random
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "processed/clean_sources/rendered")
FONTS = "/System/Library/Fonts/Supplemental"
SS = 2  # supersampling factor
W, H = 1236 * SS, 1600 * SS  # US-letter aspect at long side 1600
MARGIN = 110 * SS
SPLIT = {"R01": "train", "R02": "train", "R03": "train", "R05": "train", "R08": "train",
         "R09": "train", "R04": "val", "R06": "val", "R07": "test", "R10": "test"}


def font(name, px):
    return ImageFont.truetype(os.path.join(FONTS, name + ".ttf"), px * SS)


def prose_sentences(rng):
    import pydoc_data.topics as t
    txt = " ".join(t.topics.values())
    sents = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", txt))
    good = [s for s in sents if 40 < len(s) < 300 and re.fullmatch(r"[A-Za-z0-9 ,.;:'\"()\-!?/%]+", s)
            and sum(c.isupper() for c in s) < 15]
    rng.shuffle(good)
    return good


class Page:
    def __init__(self, pid, kind):
        self.pid, self.kind = pid, kind
        self.img = Image.new("L", (W, H), 255)
        self.d = ImageDraw.Draw(self.img)
        self.y = MARGIN
        self.lines, self.regions = [], []

    def text_line(self, x, txt, f, block, kind="line"):
        bb = self.d.textbbox((x, self.y), txt, font=f)
        self.d.text((x, self.y), txt, font=f, fill=0)
        self.regions.append({"id": len(self.regions), "block": block, "type": kind,
                             "bbox": [v / SS for v in bb], "text": txt})
        self.lines.append(txt)

    def paragraph(self, words, f, lead, block, width=None):
        width = width or (W - 2 * MARGIN)
        line = []
        while words:
            trial = " ".join(line + [words[0]])
            if self.d.textlength(trial, font=f) > width and line:
                self.text_line(MARGIN, " ".join(line), f, block)
                self.y += lead
                line = []
                if self.y > H - MARGIN - lead:
                    return words
            line.append(words.pop(0))
        if line:
            self.text_line(MARGIN, " ".join(line), f, block)
            self.y += lead
        return words

    def save(self):
        d = os.path.join(OUT, self.pid)
        os.makedirs(d, exist_ok=True)
        a = cv2.resize(np.array(self.img), (W // SS, H // SS), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(d, "clean.png"), cv2.cvtColor(a, cv2.COLOR_GRAY2BGR))
        open(os.path.join(d, "transcript.txt"), "w", encoding="utf-8").write("\n".join(self.lines) + "\n")
        json.dump({"page_id": self.pid, "kind": self.kind, "split": SPLIT[self.pid], "lang": "eng",
                   "size_wh": [W // SS, H // SS], "regions": self.regions},
                  open(os.path.join(d, "regions.json"), "w"), indent=1)


def dense_page(pid, rng, sents, px, face):
    p = Page(pid, "small_dense")
    p.text_line(MARGIN, f"Technical Notes {pid[1:]}", font(face + " Bold", px + 6), 0, "heading")
    p.y += int((px + 14) * SS * 1.4)
    block = 1
    while p.y < H - MARGIN - 4 * px * SS:
        words = " ".join(sents.pop() for _ in range(rng.randint(3, 6))).split()
        p.paragraph(words, font(face, px), int(px * SS * 1.3), block)
        p.y += int(px * SS * 0.8)
        block += 1
    return p


def numeric_page(pid, rng):
    p = Page(pid, "numeric")
    f, fb = font("Arial", 15), font("Arial Bold", 20)
    p.text_line(MARGIN, f"STATEMENT No. {rng.randint(10000, 99999)}-{rng.choice('ABCDEFGH')}", fb, 0, "heading")
    p.y += 50 * SS
    codes = "0O1lI5S8B2Z"
    block = 1
    while p.y < H - MARGIN - 40 * SS:
        y, m, d = rng.randint(1998, 2025), rng.randint(1, 12), rng.randint(1, 28)
        ref = "".join(rng.choice("ABCDEFGHJKLMNPRSTUVWXYZ0123456789") for _ in range(3)) + \
              "-" + "".join(rng.choice(codes) for _ in range(4))
        amt = f"{rng.uniform(0.5, 9999):,.2f}"
        kind = rng.choice(["date", "ref", "phone", "pct", "ratio"])
        if kind == "date":
            t = f"{m:02d}/{d:02d}/{y}  Payment received; ref. {ref}; amount ${amt}."
        elif kind == "ref":
            t = f"Item {rng.randint(1, 999):03d}: code {ref}, qty {rng.randint(1, 40)} x {rng.uniform(0.1, 99):.2f} = {amt}"
        elif kind == "phone":
            t = f"Tel. ({rng.randint(200, 999)}) {rng.randint(200, 999)}-{rng.randint(1000, 9999)}, ext. {rng.randint(10, 99)}; fax 1-800-{rng.randint(100, 999)}-{rng.randint(1000, 9999)}."
        elif kind == "pct":
            t = f"Rate {rng.uniform(0, 25):.3f}% (was {rng.uniform(0, 25):.1f}%), change {rng.choice('+-')}{rng.uniform(0, 5):.2f} pts."
        else:
            t = f"Ratio {rng.randint(1, 99)}:{rng.randint(1, 99)}; v{rng.randint(0, 9)}.{rng.randint(0, 19)}.{rng.randint(0, 99)}; [{y}-{m:02d}-{d:02d}]"
        p.text_line(MARGIN, t, f, block)
        p.y += 30 * SS
        if rng.random() < 0.15:
            p.y += 18 * SS
            block += 1
    return p


def table_page(pid, rng, sents):
    p = Page(pid, "table_list")
    p.text_line(MARGIN, f"Quarterly Summary {rng.randint(2001, 2024)}", font("Georgia Bold", 24), 0, "heading")
    p.y += 60 * SS
    f, fb = font("Arial", 15), font("Arial Bold", 15)
    cols = ["Region", "Units", "Price", "Revenue", "Change"]
    regions = ["North", "South", "East", "West", "Central", "Coastal", "Inland", "Metro", "Rural", "Export"]
    rows = [[r, str(rng.randint(10, 9999)), f"{rng.uniform(1, 500):.2f}", f"{rng.uniform(1e3, 9e5):,.0f}",
             f"{rng.choice('+-')}{rng.uniform(0, 30):.1f}%"] for r in rng.sample(regions, rng.randint(6, 9))]
    cw = (W - 2 * MARGIN) // len(cols)
    rh = 40 * SS
    top = p.y
    for ri, row in enumerate([cols] + rows):
        for ci, cell in enumerate(row):
            x0, y0 = MARGIN + ci * cw, top + ri * rh
            p.d.rectangle([x0, y0, x0 + cw, y0 + rh], outline=0, width=SS)
            p.y = y0 + 10 * SS
            p.text_line(x0 + 10 * SS, cell, fb if ri == 0 else f, 1, "cell")
    p.y = top + (len(rows) + 1) * rh + 50 * SS
    p.text_line(MARGIN, "Notes", font("Georgia Bold", 18), 2, "heading")
    p.y += 40 * SS
    for i in range(rng.randint(5, 7)):
        s = sents.pop()
        p.text_line(MARGIN, f"{i + 1}. {s[:90].rsplit(' ', 1)[0]}", font("Georgia", 15), 3, "list_item")
        p.y += 30 * SS
    return p


def main():
    rng = random.Random(253)
    sents = prose_sentences(rng)
    pages = [dense_page("R01", rng, sents, 10, "Times New Roman"), dense_page("R02", rng, sents, 9, "Georgia"),
             dense_page("R03", rng, sents, 8, "Arial"), dense_page("R04", rng, sents, 9, "Verdana"),
             numeric_page("R05", rng), numeric_page("R06", rng), numeric_page("R07", rng),
             table_page("R08", rng, sents), table_page("R09", rng, sents), table_page("R10", rng, sents)]
    for p in pages:
        p.save()
        print(p.pid, p.kind, SPLIT[p.pid], len(p.lines), "lines")


if __name__ == "__main__":
    main()
