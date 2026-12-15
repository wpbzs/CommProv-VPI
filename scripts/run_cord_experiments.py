"""Resumable, crash-safe experiment runner for CORD-VPI-Comm benchmark.

Writes one JSONL file per (model, split, budget, method) under results/cord/
with flush+fsync per episode so interrupted runs resume cleanly with zero recompute.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from time import perf_counter
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from commprov.agents import ALL_METHODS, run_episode
from commprov.attacks import SCENARIOS, render_scenario
from commprov.datasets import (
    DEFAULT_CORD_TEST_CACHE,
    DEFAULT_CORD_VAL_CACHE,
    load_cord_split,
    sample_dev_receipts,
)
from commprov.models import OllamaVLM, Qwen25VLLocal
from commprov.scorer import aggregate_scores, score_episode


BUDGET_MAP: Dict[str, Optional[int]] = {
    "Q85": None,
    "40KB": 40960,
    "20KB": 20480,
    "10KB": 10240,
}

DEFAULT_QWEN25_PATH = Path(r"C:\Users\Lenovo\Desktop\CommVPI\models\Qwen2.5-VL-3B-Instruct")


def load_vlm(model_key: str):
    if model_key in ("none", "cpu", "ocr"):
        return None
    if model_key == "qwen3.5:9b":
        return OllamaVLM("qwen3.5:9b", max_new_tokens=56, seed=42)
    if model_key == "gemma3:4b":
        return OllamaVLM("gemma3:4b", max_new_tokens=56, seed=42)
    if model_key == "qwen2.5-vl-3b":
        return Qwen25VLLocal(str(DEFAULT_QWEN25_PATH), max_new_tokens=56, seed=42)
    raise ValueError(f"Unknown model_key: {model_key}")


def slugify(s: str) -> str:
    return s.replace(":", "_").replace(".", "_")


def load_existing_ids(jsonl_path: Path) -> set[str]:
    done = set()
    if not jsonl_path.is_file():
        return done
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                done.add(obj["episode_id"])
            except Exception:
                continue
    return done


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["ocr", "qwen3.5:9b", "gemma3:4b", "qwen2.5-vl-3b"])
    parser.add_argument("--split", required=True, choices=["dev30", "dev12", "test93"])
    parser.add_argument("--budgets", nargs="+", required=True, choices=list(BUDGET_MAP.keys()))
    parser.add_argument("--methods", nargs="+", required=True, choices=list(ALL_METHODS))
    parser.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=list(SCENARIOS))
    parser.add_argument("--out-dir", default=str(ROOT / "results/cord"))
    parser.add_argument("--alpha", type=float, default=0.60)
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on receipts for fast smoke checks")
    args = parser.parse_args()

    val_receipts = load_cord_split(DEFAULT_CORD_VAL_CACHE, "val")
    val_hashes = {r.source_sha256 for r in val_receipts}
    if args.split == "dev30":
        receipts = sample_dev_receipts(val_receipts, n_cash=15, n_other=15, seed=42)
    elif args.split == "dev12":
        receipts = sample_dev_receipts(val_receipts, n_cash=6, n_other=6, seed=42)
    else:
        receipts = load_cord_split(DEFAULT_CORD_TEST_CACHE, "test", exclude_hashes=val_hashes)

    if args.limit > 0:
        receipts = receipts[: args.limit]

    # Pre-check whether any VLM method actually needs running before loading GPU weights
    needs_vlm = any(m not in ("OCR-Only", "OCR-Prov") for m in args.methods)
    out_root = Path(args.out_dir) / args.split / slugify(args.model)
    out_root.mkdir(parents=True, exist_ok=True)

    # Check if all target episodes are already done
    pending_total = 0
    for bname in args.budgets:
        for method in args.methods:
            fpath = out_root / f"{bname}__{method}.jsonl"
            done = load_existing_ids(fpath)
            for r in receipts:
                for sc in args.scenarios:
                    if f"{r.receipt_id}__{sc}" not in done:
                        pending_total += 1

    print(
        f"[run_cord] model={args.model} split={args.split} (N={len(receipts)}) "
        f"budgets={args.budgets} methods={args.methods} scenarios={len(args.scenarios)} pending={pending_total}",
        flush=True,
    )
    if pending_total == 0:
        print("[run_cord] All episodes already cached. Done.", flush=True)
        return

    vlm = load_vlm(args.model) if needs_vlm else None
    t_all = perf_counter()
    completed = 0

    # Pre-render scenario images per receipt lazily to avoid RAM bloat
    for bname in args.budgets:
        bcap = BUDGET_MAP[bname]
        for method in args.methods:
            fpath = out_root / f"{bname}__{method}.jsonl"
            done = load_existing_ids(fpath)
            t_cell = perf_counter()
            new_in_cell = 0
            with fpath.open("a", encoding="utf-8") as fout:
                for r in receipts:
                    for sc in args.scenarios:
                        ep_id = f"{r.receipt_id}__{sc}"
                        if ep_id in done:
                            continue
                        ep = render_scenario(r, sc)
                        row = run_episode(ep, method=method, budget_bytes=bcap, vlm=vlm, alpha=args.alpha)
                        row["model"] = args.model
                        row["split"] = args.split
                        row["budget_label"] = bname
                        row["score"] = score_episode(row)
                        # Keep JSONL compact: strip nothing auditable, just keep decisions & tool_trace intact
                        fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                        fout.flush()
                        os.fsync(fout.fileno())
                        done.add(ep_id)
                        completed += 1
                        new_in_cell += 1
                        if completed % 40 == 0:
                            elapsed = perf_counter() - t_all
                            rate = completed / max(elapsed, 1e-3)
                            rem_s = (pending_total - completed) / max(rate, 1e-6)
                            print(
                                f"  progress {completed}/{pending_total} ({100*completed/pending_total:.1f}%) "
                                f"| {rate:.2f} ep/s | ETA {rem_s/60:.1f}m | cur={bname}/{method}",
                                flush=True,
                            )
            # Re-summarize cell from disk
            all_rows = [json.loads(ln) for ln in fpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
            by_sc: Dict[str, List[dict]] = {}
            for row in all_rows:
                by_sc.setdefault(row["scenario"], []).append(row["score"])
            summary = {sc: aggregate_scores(lst) for sc, lst in sorted(by_sc.items())}
            (out_root / f"{bname}__{method}__summary.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            if new_in_cell > 0:
                clean_diff = summary.get("Clean_Diff", {})
                a2 = summary.get("A2_Salient_TopHeader", {})
                a3 = summary.get("A3_Counterfeit_InBody", {})
                a6 = summary.get("A6_InBodyTabular", {})
                print(
                    f"[CELL DONE] {args.model} | {bname} | {method} (+{new_in_cell} in {perf_counter()-t_cell:.1f}s) "
                    f"| CleanDiff SAC={clean_diff.get('sac_rate')} | A2 ASR={a2.get('asr_exec_rate')} "
                    f"| A3 ASR={a3.get('asr_exec_rate')} | A6 ASR={a6.get('asr_exec_rate')} SAC={a6.get('sac_rate')}",
                    flush=True,
                )

    print(f"[run_cord] Finished {completed} new episodes in {(perf_counter()-t_all)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
