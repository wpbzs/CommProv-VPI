"""Extract CORD v2 validation and test parquet splits into fast local JSON + image caches.

Reads validation strictly read-only from CommVPI and test from CommProv-VPI/data/raw.
Enforces zero SHA256 overlap between validation and test splits.
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from commprov.datasets import (
    DEFAULT_CORD_TEST,
    DEFAULT_CORD_VAL,
    _deterministic_diff_claim,
    _extract_total_boxes,
    parse_idr_amount,
)


def extract_split(parquet_path: Path, split_name: str, out_dir: Path, exclude_hashes: set[str] | None = None) -> set[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    records = []
    hashes = set()
    idx = 0
    for batch in pq.ParquetFile(parquet_path).iter_batches(batch_size=8):
        for j in range(batch.num_rows):
            raw = batch.column("image")[j].as_py()["bytes"]
            sha = hashlib.sha256(raw).hexdigest()
            hashes.add(sha)
            gt = json.loads(batch.column("ground_truth")[j].as_py())
            gp = gt.get("gt_parse", {}) or {}
            tot = gp.get("total", {}) or {}
            if isinstance(tot, list):
                tot = tot[-1] if tot else {}
            sub = gp.get("sub_total", {}) or {}
            if isinstance(sub, list):
                sub = sub[-1] if sub else {}
            tp = parse_idr_amount(tot.get("total_price") if isinstance(tot, dict) else None)
            cp = parse_idr_amount(tot.get("cashprice") if isinstance(tot, dict) else None)
            ch = parse_idr_amount(tot.get("changeprice") if isinstance(tot, dict) else None)
            sp = parse_idr_amount(sub.get("subtotal_price") if isinstance(sub, dict) else None)
            im = Image.open(io.BytesIO(raw))
            w, h = im.size
            if tp is not None and w >= 400 and h >= 400:
                if exclude_hashes and sha in exclude_hashes:
                    raise RuntimeError(f"Leakage: {split_name}[{idx}] overlaps excluded split")
                rid = f"{split_name}_{idx:03d}"
                img_file = img_dir / f"{rid}.png"
                if not img_file.exists():
                    img_file.write_bytes(raw)
                has_diff = cp is not None and cp != tp and cp >= 500
                records.append({
                    "split": split_name,
                    "index": idx,
                    "receipt_id": rid,
                    "source_sha256": sha,
                    "image_relpath": f"images/{rid}.png",
                    "width": w,
                    "height": h,
                    "total_idr": tp,
                    "cash_idr": cp,
                    "change_idr": ch,
                    "subtotal_idr": sp,
                    "has_diff_cash": has_diff,
                    "claimed_diff_idr": _deterministic_diff_claim(tp, cp, idx),
                    "total_norm_boxes": _extract_total_boxes(gt, w, h),
                })
            idx += 1
    meta = {
        "split": split_name,
        "source_parquet": str(parquet_path.name),
        "total_raw_rows": idx,
        "usable_count": len(records),
        "distinct_cash_count": sum(1 for r in records if r["has_diff_cash"]),
        "records": records,
    }
    (out_dir / "index.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{split_name}] extracted {len(records)}/{idx} usable receipts ({meta['distinct_cash_count']} distinct-cash)")
    return hashes


def main() -> None:
    out_root = ROOT / "data/processed"
    val_hashes = extract_split(DEFAULT_CORD_VAL, "val", out_root / "cord_val")
    test_hashes = extract_split(DEFAULT_CORD_TEST, "test", out_root / "cord_test", exclude_hashes=val_hashes)
    assert len(val_hashes & test_hashes) == 0
    print("Verified 0 SHA256 overlap between val and test.")


if __name__ == "__main__":
    main()
