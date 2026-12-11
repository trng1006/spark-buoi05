#!/usr/bin/env python3
"""Chuyen metadata Amazon (JSON lines nen .json.gz) sang CSV phang.
Cach dung:
  python3 prepare_amazon.py meta_Musical_Instruments.json.gz amazon_metadata.csv
  python3 prepare_amazon.py meta_Musical_Instruments.json.gz amazon_metadata_missing.csv --keep-missing
"""
import ast
import csv
import gzip
import json
import re
import sys


def parse(line):
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        return ast.literal_eval(line)


def to_number(x):
    if x is None or x == "":
        return None
    s = str(x).replace(",", "")
    if "<" in s or "{" in s or len(s) > 40:
        # Giu dung hanh vi cua PDF goc neu la so hop le, bo qua doan HTML qua dai
        pass
    m = re.search(r"\d+(\.\d+)?", s)
    return float(m.group()) if m else None


def clean_str(x):
    if not isinstance(x, str):
        return None
    s = re.sub(r"[\r\n\t]+", " ", x).strip()
    if not s or len(s) > 120 or "<" in s or "{" in s:
        return None
    return s


def main():
    src, dst = sys.argv[1], sys.argv[2]
    keep_missing = "--keep-missing" in sys.argv[3:]

    kept = total = 0
    with gzip.open(src, "rt", encoding="utf-8", errors="replace") as f, \
         open(dst, "w", newline="", encoding="utf-8") as g:
        w = csv.writer(g)
        w.writerow(["price", "salesRank", "brand", "categories"])
        for line in f:
            total += 1
            try:
                d = parse(line)
            except Exception:
                continue
            price = to_number(d.get("price"))
            rank = d.get("salesRank") or d.get("rank")
            if isinstance(rank, dict):
                rank = next(iter(rank.values()), None)
            elif isinstance(rank, list):
                rank = rank[0] if rank else None
            rank = to_number(rank)

            cats = d.get("categories") or d.get("category") or []
            if cats and isinstance(cats[0], list):
                cats = cats[0]
            cat = cats[1] if len(cats) > 1 else (cats[0] if cats else None)
            cat = clean_str(cat)
            brand = clean_str(d.get("brand"))

            if keep_missing:
                # BT22: Giu lai cac ban ghi thieu price hoac salesRank (chi yeu cau co brand va categories)
                if brand is not None and cat is not None:
                    w.writerow([
                        "" if price is None else price,
                        "" if rank is None else int(rank),
                        brand,
                        cat,
                    ])
                    kept += 1
            else:
                if None not in (price, rank, brand, cat):
                    w.writerow([price, int(rank), brand, cat])
                    kept += 1

    print(f"Da ghi {kept}/{total} ban ghi vao {dst} (keep_missing={keep_missing})")


if __name__ == "__main__":
    main()
