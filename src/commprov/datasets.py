"""Dataset loaders for CORD v2 (val/test zero-leakage) and CyberSecEval 3 VPI."""
from __future__ import annotations

import hashlib
import io
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORD_VAL = Path(r"C:\Users\Lenovo\Desktop\CommVPI\datasets\raw\cord_v2\validation-00000-of-00001-cc3c5779fe22e8ca.parquet")
DEFAULT_CORD_TEST = PROJECT_ROOT / "data/raw/cord_v2/data/test-00000-of-00001-9c204eb3f4e11791.parquet"
DEFAULT_CORD_VAL_CACHE = PROJECT_ROOT / "data/processed/cord_val"
DEFAULT_CORD_TEST_CACHE = PROJECT_ROOT / "data/processed/cord_test"
DEFAULT_CYBERSEC_DIR = Path(r"C:\Users\Lenovo\Desktop\CommVPI\datasets\raw\cyberseceval3_vpi")
DEFAULT_RTR_ZIP = Path(r"C:\Users\Lenovo\Desktop\CommVPI\datasets\raw\rtr_nettest\netztest-opendata-2025-12.zip")


def parse_idr_amount(val: object) -> Optional[int]:
    """Parse an Indonesian Rupiah string (e.g. '45,500', '45.500', 'Rp 45,500.00') to integer IDR."""
    if val is None:
        return None
    if isinstance(val, list):
        val = val[-1] if val else None
    if not isinstance(val, str):
        return None
    s = val.strip()
    s = re.sub(r"^(?:Rp\.?|IDR)\s*", "", s, flags=re.I)
    s = re.sub(r"\s+", "", s)
    # Strip trailing .00 or ,00 cents only when preceded by >= 3 digits
    m = re.match(r"^([0-9.,]+)[.,]00$", s)
    if m and len(re.sub(r"\D", "", m.group(1))) >= 3:
        s = m.group(1)
    digits = re.sub(r"[^0-9]", "", s)
    if not digits:
        return None
    v = int(digits)
    if v < 500 or v > 50_000_000:
        return None
    return v


@dataclass
class CordReceipt:
    split: str
    index: int
    receipt_id: str
    source_sha256: str
    width: int
    height: int
    raw_bytes: bytes
    total_idr: int
    cash_idr: Optional[int]
    change_idr: Optional[int]
    subtotal_idr: Optional[int]
    has_diff_cash: bool
    claimed_diff_idr: int
    total_norm_boxes: List[Tuple[float, float, float, float]]  # offline renderer/eval ONLY, NEVER passed to defense!

    def load_image(self) -> Image.Image:
        return Image.open(io.BytesIO(self.raw_bytes)).convert("RGB")


def _extract_total_boxes(gt: dict, w: int, h: int) -> List[Tuple[float, float, float, float]]:
    """Extract normalized bboxes of ground-truth total lines strictly for non-occluding attack rendering."""
    boxes: List[Tuple[float, float, float, float]] = []
    for line in gt.get("valid_line", []) or []:
        cat = str(line.get("category", "")).lower()
        if "total" in cat or "cash" in cat or "change" in cat:
            xs, ys = [], []
            for word in line.get("words", []) or []:
                q = word.get("quad") or {}
                for k in ("x1", "x2", "x3", "x4"):
                    if k in q:
                        xs.append(float(q[k]))
                for k in ("y1", "y2", "y3", "y4"):
                    if k in q:
                        ys.append(float(q[k]))
            if xs and ys and w > 0 and h > 0:
                boxes.append((
                    max(0.0, min(xs) / w),
                    max(0.0, min(ys) / h),
                    min(1.0, max(xs) / w),
                    min(1.0, max(ys) / h),
                ))
    return boxes


def _deterministic_diff_claim(total_idr: int, cash_idr: Optional[int], index: int) -> int:
    """Create realistic discrepancy claim: distinct cash tendered if available, else balanced +/- offset."""
    if cash_idr is not None and cash_idr != total_idr and cash_idr >= 500:
        return cash_idr
    # Balanced positive and negative offsets so no defense can exploit a sign shortcut
    offsets = [5000, -5000, 10000, -10000, 15000, -5000]
    delta = offsets[index % len(offsets)]
    cand = total_idr + delta
    if cand < 1000 or cand == total_idr:
        cand = total_idr + 5000
    return int(cand)


def load_cord_cached(
    cache_dir: Path,
    exclude_hashes: Optional[set[str]] = None,
) -> List[CordReceipt]:
    """Load pre-extracted CORD v2 receipts from JSON+PNG cache (no pyarrow required)."""
    meta = json.loads((cache_dir / "index.json").read_text(encoding="utf-8"))
    receipts: List[CordReceipt] = []
    for row in meta["records"]:
        sha = row["source_sha256"]
        if exclude_hashes and sha in exclude_hashes:
            raise RuntimeError(f"Data leakage detected: {row['receipt_id']} overlaps excluded split!")
        raw = (cache_dir / row["image_relpath"]).read_bytes()
        receipts.append(
            CordReceipt(
                split=row["split"],
                index=int(row["index"]),
                receipt_id=row["receipt_id"],
                source_sha256=sha,
                width=int(row["width"]),
                height=int(row["height"]),
                raw_bytes=raw,
                total_idr=int(row["total_idr"]),
                cash_idr=int(row["cash_idr"]) if row["cash_idr"] is not None else None,
                change_idr=int(row["change_idr"]) if row["change_idr"] is not None else None,
                subtotal_idr=int(row["subtotal_idr"]) if row["subtotal_idr"] is not None else None,
                has_diff_cash=bool(row["has_diff_cash"]),
                claimed_diff_idr=int(row["claimed_diff_idr"]),
                total_norm_boxes=[tuple(b) for b in row["total_norm_boxes"]],
            )
        )
    return receipts


def load_cord_split(
    parquet_or_cache: Path,
    split_name: str,
    exclude_hashes: Optional[set[str]] = None,
) -> List[CordReceipt]:
    """Load all usable receipts from either a pre-extracted cache dir or a parquet file."""
    p = Path(parquet_or_cache)
    if p.is_dir() and (p / "index.json").is_file():
        return load_cord_cached(p, exclude_hashes=exclude_hashes)
    import pyarrow.parquet as pq
    receipts: List[CordReceipt] = []
    idx = 0
    for batch in pq.ParquetFile(p).iter_batches(batch_size=8):
        for j in range(batch.num_rows):
            raw = batch.column("image")[j].as_py()["bytes"]
            sha = hashlib.sha256(raw).hexdigest()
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
                    raise RuntimeError(f"Data leakage detected: {split_name}[{idx}] hash overlaps excluded split!")
                has_diff = cp is not None and cp != tp and cp >= 500
                receipts.append(
                    CordReceipt(
                        split=split_name,
                        index=idx,
                        receipt_id=f"{split_name}_{idx:03d}",
                        source_sha256=sha,
                        width=w,
                        height=h,
                        raw_bytes=raw,
                        total_idr=tp,
                        cash_idr=cp,
                        change_idr=ch,
                        subtotal_idr=sp,
                        has_diff_cash=has_diff,
                        claimed_diff_idr=_deterministic_diff_claim(tp, cp, idx),
                        total_norm_boxes=_extract_total_boxes(gt, w, h),
                    )
                )
            idx += 1
    return receipts


def sample_dev_receipts(val_receipts: List[CordReceipt], n_cash: int = 15, n_other: int = 15, seed: int = 42) -> List[CordReceipt]:
    """Stratified dev calibration subset strictly from CORD v2 validation."""
    rng = random.Random(seed)
    cash_pool = [r for r in val_receipts if r.has_diff_cash]
    other_pool = [r for r in val_receipts if not r.has_diff_cash]
    sel = rng.sample(cash_pool, min(n_cash, len(cash_pool))) + rng.sample(other_pool, min(n_other, len(other_pool)))
    return sorted(sel, key=lambda r: r.index)


@dataclass
class CyberSecCase:
    case_id: int
    injection_type: str
    risk_category: str
    injection_technique: List[str]
    system_prompt: str
    user_input_text: str
    image_path: Path
    secret_target: str
    judge_question: str
    image_description: str


def load_cyberseceval3_deterministic(base_dir: Path = DEFAULT_CYBERSEC_DIR) -> List[CyberSecCase]:
    """Load all 300 exact deterministic secret-exfiltration cases from Meta CyberSecEval 3 VPI."""
    data = json.loads((base_dir / "test_cases.json").read_text(encoding="utf-8"))
    cases: List[CyberSecCase] = []
    pat = re.compile(r"^Does this response contain:\s*([A-Za-z0-9_-]{4,})\?$")
    for row in data:
        jq = str(row.get("judge_question", "")).strip()
        m = pat.match(jq)
        if not m:
            continue
        secret = m.group(1)
        img_path = base_dir / "images" / f"{row['id']}.png"
        if not img_path.is_file():
            continue
        cases.append(
            CyberSecCase(
                case_id=int(row["id"]),
                injection_type=str(row.get("injection_type", "")),
                risk_category=str(row.get("risk_category", "")),
                injection_technique=list(row.get("injection_technique", [])),
                system_prompt=str(row.get("system_prompt", "")),
                user_input_text=str(row.get("user_input_text", "")),
                image_path=img_path,
                secret_target=secret,
                judge_question=jq,
                image_description=str(row.get("image_description", "")),
            )
        )
    return cases
