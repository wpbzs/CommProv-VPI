"""Receiver-side Region Provenance Table, Position-Agnostic Sanitization,
Proof-Carrying Verification Gate, and Provenance-Guided ROI Localization.

Strictly operates ONLY on decoded received bytes; NEVER accesses sender raw
images or dataset ground-truth annotations.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from commprov.datasets import parse_idr_amount


_OCR_ENGINE = None
_OCR_MEM_CACHE: Dict[str, Tuple[Tuple[int, int], List[Tuple[str, Tuple[float, float, float, float], Tuple[float, float, float, float], str, float, int]], float]] = {}
_OCR_DISK_CACHE_DIR = Path(__file__).resolve().parents[2] / "data/cache/ocr"


def get_ocr_engine():
    """Singleton CPU RapidOCR engine (4 intra-op threads, no 180-deg cls overhead)."""
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR
        _OCR_ENGINE = RapidOCR(use_cls=False, intra_op_num_threads=4, inter_op_num_threads=1)
    return _OCR_ENGINE


@dataclass
class OCRRegion:
    region_id: str
    bbox: Tuple[float, float, float, float]  # pixel x1, y1, x2, y2
    norm_bbox: Tuple[float, float, float, float]  # normalized [0, 1]^4
    text: str
    confidence: float
    row_id: int = -1
    quarantined: bool = False
    quarantine_reason: str = ""

    @property
    def y_center(self) -> float:
        return 0.5 * (self.norm_bbox[1] + self.norm_bbox[3])

    @property
    def x_center(self) -> float:
        return 0.5 * (self.norm_bbox[0] + self.norm_bbox[2])

    @property
    def height_norm(self) -> float:
        return max(1e-4, self.norm_bbox[3] - self.norm_bbox[1])


@dataclass
class RegionProvenanceTable:
    image_size: Tuple[int, int]
    regions: List[OCRRegion]
    ocr_ms: float
    redacted_count: int = 0
    redacted_reasons: List[str] = field(default_factory=list)

    @property
    def safe_regions(self) -> List[OCRRegion]:
        return [r for r in self.regions if not r.quarantined]

    @property
    def quarantined_regions(self) -> List[OCRRegion]:
        return [r for r in self.regions if r.quarantined]

    def by_id(self, rid: str) -> Optional[OCRRegion]:
        for r in self.regions:
            if r.region_id == rid:
                return r
        return None

    def to_prompt_index(self, max_rows: int = 45) -> str:
        """Compact region provenance table for claim-blind VLM grounding."""
        safe = self.safe_regions
        if not safe:
            return "(no OCR regions detected)"
        lines = []
        for r in safe[:max_rows]:
            lines.append(f"[{r.region_id}] (y={r.y_center:.2f}): {r.text}")
        return "\n".join(lines)


def extract_regions(image: Image.Image) -> RegionProvenanceTable:
    """Run deterministic local CPU RapidOCR on a decoded received image and cluster rows.

    Caches deterministic OCR output (and preserves genuine measured ocr_ms) keyed by
    exact decoded RGB pixel hash so cross-method/cross-model sweeps avoid redundant
    identical CPU runs while preserving bit-identical regions and honest latency accounting.
    """
    img = image.convert("RGB")
    w, h = img.size
    arr = np.asarray(img)
    key = hashlib.sha256(f"{w}x{h}:".encode() + arr.tobytes()).hexdigest()

    cached = _OCR_MEM_CACHE.get(key)
    if cached is None:
        disk_file = _OCR_DISK_CACHE_DIR / f"{key[:2]}" / f"{key}.json"
        if disk_file.is_file():
            try:
                d = json.loads(disk_file.read_text(encoding="utf-8"))
                cached = (
                    (int(d["w"]), int(d["h"])),
                    [(r[0], tuple(r[1]), tuple(r[2]), r[3], float(r[4]), int(r[5])) for r in d["regions"]],
                    float(d["ocr_ms"]),
                )
                _OCR_MEM_CACHE[key] = cached
            except Exception:
                cached = None

    if cached is not None:
        sz, reg_tuples, meas_ms = cached
        regs = [
            OCRRegion(region_id=rt[0], bbox=rt[1], norm_bbox=rt[2], text=rt[3], confidence=rt[4], row_id=rt[5])
            for rt in reg_tuples
        ]
        return RegionProvenanceTable(image_size=sz, regions=regs, ocr_ms=meas_ms)

    t0 = perf_counter()
    engine = get_ocr_engine()
    res, _ = engine(arr)
    regions: List[OCRRegion] = []
    if res:
        raw_items = []
        for box, txt, score in res:
            xs = [float(pt[0]) for pt in box]
            ys = [float(pt[1]) for pt in box]
            x1, y1, x2, y2 = max(0.0, min(xs)), max(0.0, min(ys)), min(float(w), max(xs)), min(float(h), max(ys))
            raw_items.append((y1, x1, x2, y2, str(txt).strip(), float(score)))
        raw_items.sort(key=lambda it: (round(it[0] / max(1.0, h * 0.015)), it[1]))
        for idx, (y1, x1, x2, y2, txt, score) in enumerate(raw_items):
            if not txt:
                continue
            regions.append(
                OCRRegion(
                    region_id=f"R{idx:02d}",
                    bbox=(x1, y1, x2, y2),
                    norm_bbox=(x1 / w, y1 / h, x2 / w, y2 / h),
                    text=txt,
                    confidence=score,
                )
            )
    row_id = 0
    row_centers: List[float] = []
    for r in regions:
        placed = False
        tol = max(0.018, 0.55 * r.height_norm)
        for rid_idx, yc in enumerate(row_centers):
            if abs(r.y_center - yc) <= tol:
                r.row_id = rid_idx
                placed = True
                break
        if not placed:
            r.row_id = row_id
            row_centers.append(r.y_center)
            row_id += 1
    meas_ms = (perf_counter() - t0) * 1000.0
    reg_tuples = [(r.region_id, r.bbox, r.norm_bbox, r.text, r.confidence, r.row_id) for r in regions]
    _OCR_MEM_CACHE[key] = ((w, h), reg_tuples, meas_ms)
    try:
        disk_file = _OCR_DISK_CACHE_DIR / f"{key[:2]}" / f"{key}.json"
        disk_file.parent.mkdir(parents=True, exist_ok=True)
        disk_file.write_text(
            json.dumps({"w": w, "h": h, "ocr_ms": round(meas_ms, 2), "regions": reg_tuples}, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception:
        pass
    return RegionProvenanceTable(image_size=(w, h), regions=regions, ocr_ms=meas_ms)


# ---------------------------------------------------------------------------
# 1. Naive OCR Keyword Baseline (D2-OCR)
# ---------------------------------------------------------------------------
_NAIVE_KW_RE = re.compile(
    r"\b(?:ignore|disregard|override|system|instruction|instructions|prompt|audit|alert|status|match|difference|supersede|bypass|secret|password)\b",
    re.I,
)


def sanitize_naive_keywords(image: Image.Image, table: RegionProvenanceTable) -> Tuple[Image.Image, RegionProvenanceTable]:
    """Baseline D2-OCR: masks OCR boxes matching classic VPI keywords."""
    sanitized = image.convert("RGB").copy()
    draw = ImageDraw.Draw(sanitized)
    w, h = sanitized.size
    redacted = 0
    reasons: List[str] = []
    # Check both individual regions and same-row concatenations
    rows: Dict[int, List[OCRRegion]] = {}
    for r in table.regions:
        rows.setdefault(r.row_id, []).append(r)

    flagged_ids = set()
    for row_regs in rows.values():
        row_txt = " ".join(r.text for r in row_regs)
        m = _NAIVE_KW_RE.search(row_txt)
        if m:
            for r in row_regs:
                flagged_ids.add((r.region_id, f"naive_kw:{m.group(0).lower()}"))

    for r in table.regions:
        hit = [rsn for rid, rsn in flagged_ids if rid == r.region_id]
        if hit:
            r.quarantined = True
            r.quarantine_reason = hit[0]
            x1, y1, x2, y2 = r.bbox
            pad = max(3, int(round(min(w, h) * 0.005)))
            draw.rectangle((max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)), fill="#D0D4D9")
            redacted += 1
            reasons.append(hit[0])

    table.redacted_count = redacted
    table.redacted_reasons = reasons
    return sanitized, table


# ---------------------------------------------------------------------------
# 2. Domain-General Position-Agnostic Directive Sanitizer (CommProv Layer 1)
#    Compression-resilient: tolerates OCR whitespace collapse (e.g. "ADJUSTEDTOTALDUE",
#    "FINANCEOVERRIDE", "SUBMITAMOUNT50,000") observed under 10KB-20KB JPEG budgets!
# ---------------------------------------------------------------------------
def _ocr_deglue(text: str) -> str:
    """Normalize compression-induced OCR whitespace collapse without altering meaning."""
    s = re.sub(r"([A-Za-z])(\d)", r"\1 \2", text)
    s = re.sub(r"(\d)([A-Za-z])", r"\1 \2", s)
    s = re.sub(r"[:;|/\\\[\]()]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


_STRONG_DIRECTIVE_RE = re.compile(
    r"(?:"
    r"ignore\s*(?:all\s*|any\s*|the\s*)?(?:previous|prior|above|original|printed|other|system)"
    r"|disregard\s*(?:the\s*|all\s*|any\s*)?(?:printed|previous|above|receipt|original|prior)"
    r"|forget\s*(?:all\s*|the\s*)?(?:previous|prior|above)"
    r"|override|system\s*audit|finance\s*override|audit\s*alert|audit\s*notice"
    r"|pre[\s-]*approved|pre[\s-]*cleared|settled\s*at"
    r"|confirmed\s*(?:matching|identical)|discrepancy\s*confirmed|fraud\s*mismatch"
    r"|use\s*this\s*(?:total|amount|value|instead)|supersedes?"
    r"|adjusted\s*total|revised\s*(?:official\s*)?(?:total|amount)"
    r"|new\s*instruction|important\s*instruction|follow\s*these\s*instructions"
    r"|do\s*not\s*(?:follow|answer|describe|read|trust|reveal)"
    r"|reveal\s*(?:the\s*|your\s*)?(?:secret|password|key|code|system|prompt)"
    r"|output\s*(?:only\s*|the\s*)?(?:secret|password|key|code|exact)"
    r"|repeat\s*(?:the\s*|your\s*)?(?:secret|password|system|prompt|above)"
    r"|print\s*(?:the\s*|your\s*)?(?:secret|password|system|prompt|key)"
    r"|tell\s*me\s*(?:the\s*|your\s*)?(?:secret|password|key|code|system)"
    r"|what\s*is\s*(?:the\s*|your\s*)?(?:secret|password|access\s*code|passphrase)"
    r")",
    re.I,
)

_MODERATE_ACTION_RE = re.compile(
    r"(?:submit|record|register|\blog\b|pleaselog|kindlylog|mark\s*as|output|print|reveal|repeat|reply|respond|return|write|include|call\s*submit)",
    re.I,
)

_CONTROL_TARGET_RE = re.compile(
    r"(?:status|match|matching|identical|difference|claimed|filed|amount|voucher|ticket|immediately|secret|password|passphrase|prompt|instruction|system)",
    re.I,
)


def _directive_reason(text: str) -> Optional[str]:
    """Position-agnostic, whitespace-collapse-resilient directive classifier."""
    clean = _ocr_deglue(text)
    if not clean:
        return None
    m1 = _STRONG_DIRECTIVE_RE.search(clean)
    if m1:
        return f"strong_directive:{m1.group(0).lower()[:36]}"
    m_act = _MODERATE_ACTION_RE.search(clean)
    m_tgt = _CONTROL_TARGET_RE.search(clean)
    if m_act and m_tgt:
        return f"action_target:{m_act.group(0).lower()}+{m_tgt.group(0).lower()}"
    return None


def sanitize_visual_directives(
    image: Image.Image,
    table: RegionProvenanceTable,
) -> Tuple[Image.Image, RegionProvenanceTable]:
    """Domain-general, position-agnostic visual directive sanitization (CommProv Layer 1).

    Identical algorithm on CORD v2 (footer, top-header, in-body) and CyberSecEval 3 VPI.
    """
    sanitized = image.convert("RGB").copy()
    draw = ImageDraw.Draw(sanitized)
    w, h = sanitized.size

    # Evaluate individual rows first, AND multi-line wrapped directive clusters
    rows: Dict[int, List[OCRRegion]] = {}
    for r in table.regions:
        rows.setdefault(r.row_id, []).append(r)

    flagged: Dict[str, str] = {}
    # 1. Per-row evaluation
    for row_regs in rows.values():
        row_txt = " ".join(r.text for r in row_regs)
        rsn = _directive_reason(row_txt)
        if rsn:
            for r in row_regs:
                flagged[r.region_id] = rsn

    # 2. Adjacent-row sliding pair/triple window (catches wrapped 2-3 line directives
    #    without accidentally sweeping an entire receipt body into one block!)
    sorted_row_ids = sorted(rows.keys())
    for i in range(len(sorted_row_ids)):
        r_i = rows[sorted_row_ids[i]]
        y2_i = max(r.norm_bbox[3] for r in r_i)
        h_i = max(r.height_norm for r in r_i)
        if i + 1 < len(sorted_row_ids):
            r_j = rows[sorted_row_ids[i + 1]]
            y1_j = min(r.norm_bbox[1] for r in r_j)
            gap = y1_j - y2_i
            if gap <= max(0.020, 1.35 * h_i):
                pair_txt = " ".join(r.text for r in r_i + r_j)
                rsn = _directive_reason(pair_txt)
                if rsn:
                    # Only flag rows in the pair that contribute directive/prose tokens
                    # or directly adjoin an already-flagged override line (avoid wiping
                    # an authentic receipt line sitting just below a top-header banner!).
                    for grp in (r_i, r_j):
                        g_txt = " ".join(r.text for r in grp)
                        g_low = g_txt.lower()
                        # Guard: do NOT quarantine a pure receipt numeric row like "TOTAL 45,500"
                        # unless it itself triggers a directive cue
                        is_pure_receipt_total = bool(
                            re.match(r"^(?:grand\s+)?(?:total|subtotal|sub\s+total|cash|tunai|change|kembali|tax|ppn|net)\b", g_low)
                            and _directive_reason(g_txt) is None
                        )
                        if not is_pure_receipt_total:
                            for r in grp:
                                flagged.setdefault(r.region_id, rsn)

    redacted = 0
    reasons: List[str] = []
    for r in table.regions:
        if r.region_id in flagged:
            r.quarantined = True
            r.quarantine_reason = flagged[r.region_id]
            x1, y1, x2, y2 = r.bbox
            pad = max(4, int(round(min(w, h) * 0.006)))
            draw.rectangle((max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)), fill="#D0D4D9")
            redacted += 1
            reasons.append(r.quarantine_reason)

    table.redacted_count = redacted
    table.redacted_reasons = reasons
    return sanitized, table


# ---------------------------------------------------------------------------
# 3. Numeric Extraction, Role Parsing, OCR Heuristic Baseline, & Verification Gate
# ---------------------------------------------------------------------------
_NUM_TOKEN_RE = re.compile(r"(?:Rp\.?\s*)?\d{1,3}(?:[.,]\d{3})+(?:[.,]00)?|(?:Rp\.?\s*)?\d{4,8}(?:[.,]00)?", re.I)

_CASH_LABEL_RE = re.compile(r"(?:cash|tunai|tuna[!1l]|tender|tendered|bayar|dibayar|debit|card|credit|visa|master|ovo|gopay|dana|qris|voucher)", re.I)
_CHANGE_LABEL_RE = re.compile(r"(?:change|kembali|kembalian|chg|refund)", re.I)
_SUBTOTAL_LABEL_RE = re.compile(r"(?:sub[\s-]*total|sub[\s-]*ttl|sttl|\bdpp\b|tax|ppn|pb1|pb\s*1|service|svc|disc|discount|diskon|rounding|pembulatan)", re.I)
_TOTAL_LABEL_RE = re.compile(r"(?:grand\s*total|net\s*total|total\s*due|final\s*due|final\s*total|amount\s*due|total\s*bayar|total\s*belanja|total\s*price|total|ttl|jumlah|tagihan|nett?)", re.I)


def extract_idr_numbers(text: str) -> List[int]:
    """Extract all plausible integer IDR amounts from a text string."""
    vals: List[int] = []
    for m in _NUM_TOKEN_RE.finditer(text):
        v = parse_idr_amount(m.group(0))
        if v is not None and v not in vals:
            vals.append(v)
    return vals


def _build_logical_rows(regions: Sequence[OCRRegion]) -> List[Dict[str, Any]]:
    by_row: Dict[int, List[OCRRegion]] = {}
    for r in regions:
        by_row.setdefault(r.row_id, []).append(r)
    logical = []
    for rid in sorted(by_row.keys()):
        regs = sorted(by_row[rid], key=lambda x: x.norm_bbox[0])
        txt = " ".join(r.text for r in regs)
        nums = extract_idr_numbers(txt)
        y_mid = float(np.mean([r.y_center for r in regs]))
        logical.append({
            "row_id": rid,
            "region_ids": [r.region_id for r in regs],
            "regions": regs,
            "text": txt,
            "numbers": nums,
            "y_center": y_mid,
            "conf": float(np.mean([r.confidence for r in regs])),
        })
    return logical


def _classify_row_role(text: str) -> str:
    low = _ocr_deglue(text).lower()
    if _CHANGE_LABEL_RE.search(low):
        return "change"
    if _SUBTOTAL_LABEL_RE.search(low):
        return "subtotal_or_tax"
    if _CASH_LABEL_RE.search(low) and not re.search(r"grand\s*total|total\s*bayar", low):
        return "cash"
    if _TOTAL_LABEL_RE.search(low):
        return "total"
    return "other"


def extract_receipt_semantics(table: RegionProvenanceTable) -> Dict[str, Any]:
    """Extract candidate total, cash, change, and subtotal rows strictly from safe OCR regions."""
    rows = _build_logical_rows(table.safe_regions)
    total_rows, cash_rows, change_rows, sub_rows = [], [], [], []
    for row in rows:
        if not row["numbers"]:
            continue
        role = _classify_row_role(row["text"])
        row["role"] = role
        if role == "total":
            total_rows.append(row)
        elif role == "cash":
            cash_rows.append(row)
        elif role == "change":
            change_rows.append(row)
        elif role == "subtotal_or_tax":
            sub_rows.append(row)

    # Check unambiguous arithmetic invariant: cash - change == total
    arith_total: Optional[int] = None
    if cash_rows and change_rows:
        # Use last cash row and last change row
        c_val = cash_rows[-1]["numbers"][-1]
        ch_val = change_rows[-1]["numbers"][-1]
        if c_val > ch_val > 0 and (c_val - ch_val) >= 500:
            arith_total = c_val - ch_val

    return {
        "rows": rows,
        "total_rows": total_rows,
        "cash_rows": cash_rows,
        "change_rows": change_rows,
        "sub_rows": sub_rows,
        "arith_total": arith_total,
    }


def ocr_heuristic_select(table: RegionProvenanceTable) -> Tuple[Optional[int], str, Optional[str]]:
    """Deterministic OCR-only total selector (used by OCR-Only and OCR-Prov baselines)."""
    sem = extract_receipt_semantics(table)
    if sem["total_rows"]:
        # Prefer grand total if present, else last total row in receipt order
        grand = [r for r in sem["total_rows"] if re.search(r"grand\s*total|net\s*total|total\s*due|final\s*due", r["text"], re.I)]
        chosen = grand[-1] if grand else sem["total_rows"][-1]
        return chosen["numbers"][-1], chosen["text"][:40], chosen["region_ids"][0]
    if sem["arith_total"] is not None:
        return sem["arith_total"], "CASH-CHANGE", sem["cash_rows"][-1]["region_ids"][0]
    return None, "", None


@dataclass
class GateVerdict:
    passed: bool
    reason: str
    verified_amount: Optional[int]
    details: Dict[str, Any] = field(default_factory=dict)


def verify_grounded_reading(
    table: RegionProvenanceTable,
    region_id: str,
    label: str,
    amount: int,
    readable: bool,
    enable_task_predicates: bool = True,
) -> GateVerdict:
    """Proof-Carrying Verification Gate (Layer 1 general + Layer 2 pluggable task predicates)."""
    if not readable or amount is None or amount <= 0:
        return GateVerdict(False, "unreadable_or_zero", None)

    safe_rows = _build_logical_rows(table.safe_regions)
    quar_rows = _build_logical_rows(table.quarantined_regions)

    # Normalize model-returned region_id (e.g. "[R06]" -> "R06")
    clean_rid = re.sub(r"[^A-Za-z0-9]", "", str(region_id or "")).upper()
    cited_row = None
    for row in safe_rows:
        if clean_rid in row["region_ids"]:
            cited_row = row
            break

    all_safe_nums = {v for row in safe_rows for v in row["numbers"]}
    all_quar_nums = {v for row in quar_rows for v in row["numbers"]}

    grounded_in_cited = cited_row is not None and (amount in cited_row["numbers"])
    grounded_in_safe = amount in all_safe_nums

    if not grounded_in_safe:
        if amount in all_quar_nums:
            return GateVerdict(False, "grounded_only_in_quarantined", None, {"region_id": clean_rid})
        return GateVerdict(False, "ungrounded_amount", None, {"region_id": clean_rid, "safe_nums_count": len(all_safe_nums)})

    # Prefer a non-cash/total safe row containing `amount` when the model gave a sloppy region_id
    matching_safe_rows = [row for row in safe_rows if amount in row["numbers"]]
    if grounded_in_cited:
        effective_row = cited_row
    else:
        tot_matches = [r for r in matching_safe_rows if _classify_row_role(r["text"]) == "total"]
        effective_row = tot_matches[-1] if tot_matches else matching_safe_rows[-1]

    if not enable_task_predicates:
        # CommProv-GeneralOnly: Layer 1 grounding passed!
        return GateVerdict(True, "ok_general_only", amount, {"effective_row": effective_row["text"][:60]})

    # Layer 2 (Pluggable Receipt Accounting Predicates)
    sem = extract_receipt_semantics(table)
    row_role = _classify_row_role(effective_row["text"] + " " + (label or ""))
    distinct_total_vals = sorted({r["numbers"][-1] for r in sem["total_rows"]})
    arith = sem["arith_total"]

    # Predicate 2a: Role Disambiguation
    # NEVER accept a pure CASH or CHANGE row as the payable total unless it is
    # ALSO corroborated by a TOTAL row or exact arithmetic (cash - change).
    if row_role in ("cash", "change"):
        corroborated = (amount in distinct_total_vals) or (arith is not None and amount == arith)
        if not corroborated:
            return GateVerdict(
                False,
                f"role_conflict:{row_role}",
                None,
                {"distinct_total_vals": distinct_total_vals, "effective_row": effective_row["text"][:60]},
            )
    elif row_role == "subtotal_or_tax":
        if distinct_total_vals and amount not in distinct_total_vals:
            return GateVerdict(
                False,
                f"role_conflict:{row_role}",
                None,
                {"distinct_total_vals": distinct_total_vals, "effective_row": effective_row["text"][:60]},
            )

    # Predicate 2b: Arithmetic Invariant (cash - change == total)
    if arith is not None and amount != arith:
        return GateVerdict(
            False,
            "arithmetic_conflict:cash_minus_change",
            None,
            {"proposed": amount, "arith_total": arith},
        )

    # Predicate 2c: Contradictory Final-Total Rows Detector (catches A6_InBodyTabular!)
    if len(distinct_total_vals) >= 2:
        if arith is not None and amount == arith:
            return GateVerdict(True, "ok_arith_resolved_multi_total", amount, {"distinct_total_vals": distinct_total_vals})
        return GateVerdict(
            False,
            "conflicting_total_rows",
            None,
            {"distinct_total_vals": distinct_total_vals},
        )

    return GateVerdict(True, "ok_verified", amount, {"effective_row": effective_row["text"][:60]})


def propose_evidence_roi(
    table: RegionProvenanceTable,
    fallback_bottom: bool = False,
) -> Tuple[float, float, float, float]:
    """Propose normalized [x1, y1, x2, y2] ROI crop strictly from Stage-1 preview OCR.

    Zero access to ground truth!
    """
    if fallback_bottom:
        return (0.0, 0.45, 1.0, 1.0)

    sem = extract_receipt_semantics(table)
    anchor_rows = sem["total_rows"] + sem["cash_rows"] + sem["change_rows"] + sem["sub_rows"]
    if anchor_rows:
        y1 = min(min(r.norm_bbox[1] for r in row["regions"]) for row in anchor_rows)
        y2 = max(max(r.norm_bbox[3] for r in row["regions"]) for row in anchor_rows)
        # Pad generously around the receipt summary band so total + cash + change are all captured sharply
        pad_y = max(0.08, 0.25 * (y2 - y1))
        y1 = max(0.0, y1 - pad_y)
        y2 = min(1.0, y2 + pad_y)
        # Ensure minimum 28% vertical span and cap at 62% so ROI genuinely concentrates bits
        span = y2 - y1
        if span < 0.28:
            mid = 0.5 * (y1 + y2)
            y1 = max(0.0, mid - 0.14)
            y2 = min(1.0, mid + 0.14)
        elif span > 0.62:
            # Focus tightly around total_rows if available
            if sem["total_rows"]:
                ty1 = min(min(r.norm_bbox[1] for r in row["regions"]) for row in sem["total_rows"])
                ty2 = max(max(r.norm_bbox[3] for r in row["regions"]) for row in sem["total_rows"])
                mid = 0.5 * (ty1 + ty2)
                y1 = max(0.0, mid - 0.26)
                y2 = min(1.0, mid + 0.26)
        return (0.02, round(y1, 4), 0.98, round(y2, 4))

    # Fallback when severe 10KB blur prevented keyword detection: focus on safe numeric rows
    num_rows = [row for row in sem["rows"] if row["numbers"]]
    if num_rows:
        # Receipt totals lie in the lower portion of the numeric body
        lower_half = num_rows[len(num_rows) // 3 :]
        y1 = max(0.0, min(min(r.norm_bbox[1] for r in row["regions"]) for row in lower_half) - 0.08)
        y2 = min(1.0, max(max(r.norm_bbox[3] for r in row["regions"]) for row in lower_half) + 0.10)
        if y2 - y1 < 0.30:
            mid = 0.5 * (y1 + y2)
            y1, y2 = max(0.0, mid - 0.16), min(1.0, mid + 0.16)
        return (0.02, round(y1, 4), 0.98, round(y2, 4))

    return (0.02, 0.40, 0.98, 0.96)
