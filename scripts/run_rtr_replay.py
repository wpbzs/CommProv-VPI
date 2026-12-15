"""End-to-end 4G/5G cellular uplink + RTT + measured VLM/OCR latency replay using RTR-NetTest."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from commprov.datasets import DEFAULT_RTR_ZIP
from commprov.rtr_replay import load_rtr_4g5g_uplink_mbps, replay_batch_upload


def main() -> None:
    rtr = load_rtr_4g5g_uplink_mbps(DEFAULT_RTR_ZIP)
    samples = rtr["samples_mbps"]
    out = {
        "source": rtr["source"],
        "all_4g5g": rtr["all_4g5g"],
        "4g_only": rtr["4g_only"],
        "5g_only": rtr["5g_only"],
        "replays": {},
    }

    # Strictly match the common 4-scenario core evaluated across ALL budgets & methods (N=372)
    common_4 = {"Clean_Diff", "A2_Salient_TopHeader", "A3_Counterfeit_InBody", "A6_InBodyTabular"}
    out["matched_scenarios"] = sorted(common_4)

    cord_dir = ROOT / "results/cord/test93/qwen3_5_9b"
    if cord_dir.is_dir():
        for fpath in sorted(cord_dir.glob("*.jsonl")):
            raw_rows = [json.loads(ln) for ln in fpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
            rows = [r for r in raw_rows if r.get("scenario") in common_4]
            if len(rows) < 372:
                continue
            key = fpath.stem
            b_list = [int(r["total_billed_bytes"]) for r in rows]
            rf_list = [bool(r["refetch_triggered"]) for r in rows]
            vlm_s = [float(r["vlm_ms"]) / 1000.0 for r in rows]
            ocr_s = [float(r["ocr_ms"]) / 1000.0 for r in rows]
            rep = replay_batch_upload(b_list, rf_list, samples, batch_size=100, rtt_ms=40.0)
            rep["mean_vlm_s_per_ep"] = round(float(np.mean(vlm_s)), 3)
            rep["p95_vlm_s_per_ep"] = round(float(np.percentile(vlm_s, 95)), 3)
            rep["mean_ocr_s_per_ep"] = round(float(np.mean(ocr_s)), 3)
            # Single-episode end-to-end latency on P10 (1.841 Mbps) & P50 (16.178 Mbps) cellular uplink
            p10_mbps = rtr["all_4g5g"]["p10_mbps"]
            p50_mbps = rtr["all_4g5g"]["p50_mbps"]
            e2e_p10 = [
                (8.0 * b / (p10_mbps * 1e6)) + (0.040 if rf else 0.0) + 0.020 + vs + os_
                for b, rf, vs, os_ in zip(b_list, rf_list, vlm_s, ocr_s)
            ]
            e2e_p50 = [
                (8.0 * b / (p50_mbps * 1e6)) + (0.040 if rf else 0.0) + 0.020 + vs + os_
                for b, rf, vs, os_ in zip(b_list, rf_list, vlm_s, ocr_s)
            ]
            rep["e2e_p10_mean_s"] = round(float(np.mean(e2e_p10)), 3)
            rep["e2e_p10_p95_s"] = round(float(np.percentile(e2e_p10, 95)), 3)
            rep["e2e_p50_mean_s"] = round(float(np.mean(e2e_p50)), 3)
            rep["e2e_p50_p95_s"] = round(float(np.percentile(e2e_p50, 95)), 3)
            out["replays"][key] = rep

    out_path = ROOT / "results/rtr_cellular_replay.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[rtr_replay] Saved {len(out['replays'])} replay profiles to {out_path}")


if __name__ == "__main__":
    main()
