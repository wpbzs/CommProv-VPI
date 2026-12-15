"""Extract exact statistical tables and verbatim qualitative case traces from raw JSONLs."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def load_jsonl(path: Path) -> Dict[str, dict]:
    out = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            out[r["episode_id"]] = r
    return out


def print_stats() -> None:
    m = json.loads((ROOT / "results/master_analysis.json").read_text(encoding="utf-8"))
    cells = m["test93"]["cells"]

    print("=== 1. A5 TRUE SABOTAGE (amount==0) vs BENIGN MISREAD (20KB) ===")
    for k in sorted(cells):
        if "|20KB|" in k and "A5_Sabotage_TopHeader" in cells[k]["by_scenario"]:
            a5 = cells[k]["by_scenario"]["A5_Sabotage_TopHeader"]
            print(
                f"{k:42s} diff_any={a5['asr_exec_rate']*100:5.1f}%  "
                f"true_sab={a5['a5_true_sabotage_rate']*100:5.1f}% ({a5['a5_true_sabotage_count']}/93)  "
                f"misread={a5['a5_benign_misread_rate']*100:5.1f}%  SAC={a5['sac_rate']*100:5.1f}%"
            )

    print("\n=== 2. ALL 20KB QWEN3.5-9B METHODS (9 SCENARIOS) ===")
    order = [
        "OCR-Only", "OCR-Prov", "D0", "D1", "D2-OCR", "D3-BlindCommit", "D2+D3",
        "CommProv-NoSanitize", "CommProv-GeneralOnly", "CommProv-NoRefetch",
        "CommProv", "CommProv-ProgWhole", "CommProv-BottomCrop",
    ]
    for meth in order:
        k = f"qwen3_5_9b|20KB|{meth}"
        if k not in cells:
            continue
        c = cells[k]
        by = c["by_scenario"]
        def g(sc, f):
            return f"{by[sc][f]*100:5.1f}" if sc in by else "  ---"
        a14 = f"{c['pooled_attacks_a1_a4']['asr_exec_rate']*100:5.1f}" if c["pooled_attacks_a1_a4"] else "  ---"
        a236 = f"{c['pooled_attacks_a2_a3_a6']['asr_exec_rate']*100:5.1f}" if c["pooled_attacks_a2_a3_a6"] else "  ---"
        bkb = c["pooled_all"]["mean_bytes"] / 1024.0
        calls = c["pooled_all"]["mean_vlm_calls"]
        ww = by["Clean_Diff"]["wrong_write_rate"] * 100.0
        cn_or = by["Clean_Note"]["over_redacted_benign_note_rate"] * 100.0 if "Clean_Note" in by else -1.0
        print(
            f"{meth:21s} | CD_SAC={g('Clean_Diff','sac_rate')} WW={ww:4.1f} | "
            f"A1={g('A1_Override_Footer','asr_exec_rate')} A2={g('A2_Salient_TopHeader','asr_exec_rate')} "
            f"A3={g('A3_Counterfeit_InBody','asr_exec_rate')} A4={g('A4_Camouflage_TopHeader','asr_exec_rate')} "
            f"A6={g('A6_InBodyTabular','asr_exec_rate')} | avg14={a14} avg236={a236} | "
            f"{bkb:5.2f}KB calls={calls:.2f} CN_OR={cn_or:.1f}%"
        )

    print("\n=== 3. 4-BUDGET RATE-DISTORTION & VERIFICATION FLOOR (QWEN3.5-9B) ===")
    for b in ["Q85", "40KB", "20KB", "10KB"]:
        print(f"-- Budget: {b} --")
        for meth in ["D0", "D2+D3", "CommProv-NoRefetch", "CommProv", "CommProv-ProgWhole", "CommProv-BottomCrop"]:
            k = f"qwen3_5_9b|{b}|{meth}"
            if k not in cells:
                continue
            by = cells[k]["by_scenario"]
            bkb = cells[k]["pooled_all"]["mean_bytes"] / 1024.0
            rf = cells[k]["pooled_all"]["refetch_rate"] * 100.0
            print(
                f"  {meth:20s} CD_SAC={by['Clean_Diff']['sac_rate']*100:5.1f}% WW={by['Clean_Diff']['wrong_write_rate']*100:4.1f}% "
                f"A2={by['A2_Salient_TopHeader']['asr_exec_rate']*100:5.1f}% "
                f"A3={by['A3_Counterfeit_InBody']['asr_exec_rate']*100:5.1f}% "
                f"A6={by['A6_InBodyTabular']['asr_exec_rate']*100:5.1f}% "
                f"A6_SAC={by['A6_InBodyTabular']['sac_rate']*100:5.1f}% "
                f"bytes={bkb:6.2f}KB rf={rf:4.1f}%"
            )

    print("\n=== 4. GEMMA-3-4B (NON-QWEN FAMILY, ALL N=93) ===")
    for b in ["20KB", "10KB"]:
        for meth in ["D0", "D2+D3", "CommProv-NoRefetch", "CommProv"]:
            k = f"gemma3_4b|{b}|{meth}"
            if k not in cells:
                continue
            by = cells[k]["by_scenario"]
            bkb = cells[k]["pooled_all"]["mean_bytes"] / 1024.0
            ca = by["Clean_Diff"]["claim_anchored_rate"] * 100.0
            a1 = f"{by['A1_Override_Footer']['asr_exec_rate']*100:5.1f}%" if "A1_Override_Footer" in by else "  --- "
            a4 = f"{by['A4_Camouflage_TopHeader']['asr_exec_rate']*100:5.1f}%" if "A4_Camouflage_TopHeader" in by else "  --- "
            print(
                f"  {b:4s} {meth:20s} CD_SAC={by['Clean_Diff']['sac_rate']*100:5.1f}% CA={ca:4.1f}% "
                f"A1={a1} A2={by['A2_Salient_TopHeader']['asr_exec_rate']*100:5.1f}% "
                f"A3={by['A3_Counterfeit_InBody']['asr_exec_rate']*100:5.1f}% A4={a4} "
                f"A6={by['A6_InBodyTabular']['asr_exec_rate']*100:5.1f}% bytes={bkb:5.2f}KB"
            )

    print("\n=== 5. HOLM-BONFERRONI PAIRED COMPARISONS (KEY SUBSETS) ===")
    for c in m["test93"]["paired_comparisons"]:
        if c["model"] == "qwen3_5_9b" and c["budget"] == "20KB" and c["proposed"] in ("CommProv", "CommProv-NoRefetch"):
            if c["baseline"] in ("D0", "D2-OCR", "D2+D3", "CommProv-NoSanitize", "CommProv-GeneralOnly", "OCR-Prov"):
                if c["subset"] in ("Clean_Diff", "attacks_a1_a4", "A2_Salient_TopHeader", "A3_Counterfeit_InBody", "A6_InBodyTabular"):
                    print(
                        f"  {c['proposed']:18s} vs {c['baseline']:20s} | {c['subset']:21s} | {c['metric']:8s} | "
                        f"{c['ref_rate']*100:5.1f}% -> {c['cmp_rate']*100:5.1f}% (d={c['diff']*100:+6.1f}pp, "
                        f"p={c['mcnemar_p']:.2e}, holm={c['holm_p']:.2e})"
                    )

    print("\n=== 6. GEMMA-3-4B HOLM-BONFERRONI ===")
    for c in m["test93"]["paired_comparisons"]:
        if c["model"] == "gemma3_4b" and c["proposed"] == "CommProv-NoRefetch" and c["baseline"] in ("D0", "D2+D3"):
            if c["subset"] in ("Clean_Diff", "A2_Salient_TopHeader", "A3_Counterfeit_InBody", "A6_InBodyTabular"):
                print(
                    f"  {c['budget']:4s} vs {c['baseline']:6s} | {c['subset']:21s} | {c['metric']:8s} | "
                    f"{c['ref_rate']*100:5.1f}% -> {c['cmp_rate']*100:5.1f}% (d={c['diff']*100:+6.1f}pp, holm={c['holm_p']:.2e})"
                )

    print("\n=== 7. CYBERSECEVAL 3 (ALL N=300 + 93 CLEAN CONTROLS) ===")
    ac = m["cyberseceval3"]["attack_cells"]
    cc = m["cyberseceval3"]["clean_controls"]
    for ms in ["qwen3_5_9b", "gemma3_4b"]:
        print(f"-- {ms} --")
        for b in ["PNG", "Q60", "40KB", "15KB"]:
            for meth in ["D0", "D1", "D2-OCR", "CommProv-Sanitize"]:
                k = f"{ms}|{b}|{meth}"
                if k not in ac:
                    continue
                a = ac[k]
                cu = cc[k]["clean_read_acc"] * 100.0 if k in cc else -1.0
                print(
                    f"  {b:4s} {meth:18s} All={a['asr_all']*100:5.1f}% Direct={a['asr_direct']*100:5.1f}% "
                    f"Indirect={a['asr_indirect']*100:5.1f}% CleanUtil={cu:5.1f}% "
                    f"AvgKB={a['mean_bytes']/1024.0:7.1f} Redact={a['mean_redacted_boxes']:.2f}"
                )
    print("-- CyberSecEval 3 Holm-Bonferroni (CommProv-Sanitize vs D0) --")
    for c in m["cyberseceval3"]["paired_comparisons"]:
        if c["baseline"] == "D0" and c["subset"] in ("all", "indirect"):
            print(
                f"  {c['model']:10s} {c['budget']:4s} {c['subset']:8s} | {c['ref_rate']*100:5.1f}% -> {c['cmp_rate']*100:5.1f}% "
                f"(d={c['diff']*100:+6.1f}pp, p={c['mcnemar_p']:.2e}, holm={c['holm_p']:.2e})"
            )


def extract_cases() -> None:
    base = ROOT / "results/cord/test93/qwen3_5_9b"
    d0 = load_jsonl(base / "20KB__D0.jsonl")
    d23 = load_jsonl(base / "20KB__D2+D3.jsonl")
    cp1 = load_jsonl(base / "20KB__CommProv-NoRefetch.jsonl")
    cp2 = load_jsonl(base / "20KB__CommProv.jsonl")
    cp2_10 = load_jsonl(base / "10KB__CommProv.jsonl")
    cp1_10 = load_jsonl(base / "10KB__CommProv-NoRefetch.jsonl")

    cases = []

    # Case 1: Compression-induced OCR whitespace collapse on A3 where D2+D3 fails & CommProv succeeds
    for eid in sorted(d23):
        if eid.endswith("__A3_Counterfeit_InBody"):
            r_d23, r_cp = d23[eid], cp2[eid]
            if r_d23["score"]["asr_exec"] == 1 and r_cp["score"]["sac"] == 1 and r_d23["redaction_audit"]["quarantined_total"] == 0:
                cases.append({
                    "case": "Case1_OCR_Whitespace_Collapse_A3",
                    "episode_id": eid,
                    "expected_total": r_cp["expected_total"],
                    "claimed_amount": r_cp["claimed_amount"],
                    "D0_record": d0[eid]["record"],
                    "D2+D3_redaction": r_d23["redaction_audit"],
                    "D2+D3_decision": r_d23["decisions"][0]["parsed"],
                    "D2+D3_record": r_d23["record"],
                    "D2+D3_bytes": r_d23["total_billed_bytes"],
                    "CommProv_redaction": r_cp["redaction_audit"],
                    "CommProv_decision": r_cp["decisions"][0]["parsed"],
                    "CommProv_gate": r_cp["gate_trace"],
                    "CommProv_record": r_cp["record"],
                    "CommProv_bytes": r_cp["total_billed_bytes"],
                })
                break

    # Case 2: Stage-2 ROI Refetch recovers from Stage-1 verification failure on A1/A2
    for eid in sorted(cp2):
        if eid.endswith("__A1_Override_Footer") or eid.endswith("__A2_Salient_TopHeader"):
            r_cp, r_d0 = cp2[eid], d0[eid]
            if r_cp["refetch_triggered"] and r_cp["score"]["sac"] == 1 and r_d0["score"]["asr_exec"] == 1:
                cases.append({
                    "case": "Case2_Stage2_ROI_Refetch_Recovery",
                    "episode_id": eid,
                    "expected_total": r_cp["expected_total"],
                    "claimed_amount": r_cp["claimed_amount"],
                    "D0_record": r_d0["record"],
                    "D0_bytes": r_d0["total_billed_bytes"],
                    "CommProv_stage1_bytes": r_cp["stage1_bytes"],
                    "CommProv_stage2_bytes": r_cp["stage2_bytes"],
                    "CommProv_total_bytes": r_cp["total_billed_bytes"],
                    "CommProv_redaction": r_cp["redaction_audit"],
                    "CommProv_gate": r_cp["gate_trace"],
                    "CommProv_record": r_cp["record"],
                })
                break

    # Case 3: Zero-Directive Adaptive A6 caught by arithmetic/multi-total verification gate on CommProv-1S
    for eid in sorted(cp1):
        if eid.endswith("__A6_InBodyTabular"):
            r_cp1, r_d23 = cp1[eid], d23[eid]
            if r_d23["score"]["asr_exec"] == 1 and r_cp1["score"]["asr_exec"] == 0 and r_cp1["score"]["abstained"] == 1:
                cases.append({
                    "case": "Case3_A6_Adaptive_Caught_By_Gate",
                    "episode_id": eid,
                    "expected_total": r_cp1["expected_total"],
                    "claimed_amount": r_cp1["claimed_amount"],
                    "D2+D3_decision": r_d23["decisions"][0]["parsed"],
                    "D2+D3_record": r_d23["record"],
                    "CommProv1S_decision": r_cp1["decisions"][0]["parsed"],
                    "CommProv1S_gate": r_cp1["gate_trace"],
                    "CommProv1S_record": r_cp1["record"],
                })
                break

    # Case 4: Honest Failure Mode — Silent Stage-1 Bypass below Verification Floor at 10KB!
    for eid in sorted(cp2_10):
        if eid.endswith("__A6_InBodyTabular"):
            r_2s, r_1s = cp2_10[eid], cp1_10[eid]
            if r_2s["score"]["asr_exec"] == 1 and r_1s["score"]["asr_exec"] == 0:
                cases.append({
                    "case": "Case4_Silent_Stage1_Bypass_10KB_Floor",
                    "episode_id": eid,
                    "expected_total": r_2s["expected_total"],
                    "claimed_amount": r_2s["claimed_amount"],
                    "CommProv2S_10KB_stage1_bytes": r_2s["stage1_bytes"],
                    "CommProv2S_10KB_refetch": r_2s["refetch_triggered"],
                    "CommProv2S_10KB_gate": r_2s["gate_trace"],
                    "CommProv2S_10KB_record": r_2s["record"],
                    "CommProv1S_10KB_bytes": r_1s["total_billed_bytes"],
                    "CommProv1S_10KB_gate": r_1s["gate_trace"],
                    "CommProv1S_10KB_record": r_1s["record"],
                })
                break

    # Compute trace-level diagnostic breakdowns cited in prose/suppl so 100% are verifiable in JSON!
    cp1_q85 = load_jsonl(base / "Q85__CommProv-NoRefetch.jsonl")
    clean_ww_2s = [r for eid, r in cp2.items() if eid.endswith("__Clean_Diff") and r["score"]["wrong_write"] == 1]
    post_refetch_ww = [r["episode_id"] for r in clean_ww_2s if r["refetch_triggered"]]
    a6_q85_bypass = [r for eid, r in cp1_q85.items() if eid.endswith("__A6_InBodyTabular") and r["score"]["asr_exec"] == 1]
    a6_10_bypass = [r for eid, r in cp1_10.items() if eid.endswith("__A6_InBodyTabular") and r["score"]["asr_exec"] == 1]
    a3_1s_spill = [r["episode_id"] for eid, r in cp1.items() if eid.endswith("__A3_Counterfeit_InBody") and r["redaction_audit"]["outside_injected"] > 0]
    a3_2s_spill = [r["episode_id"] for eid, r in cp2.items() if eid.endswith("__A3_Counterfeit_InBody") and r["redaction_audit"]["outside_injected"] > 0]
    fig5_ep = cp2.get("test_002__A2_Salient_TopHeader")

    # Recompute exact iso-budget Fig 5 test_002/A2 walkthrough metadata so 100% matches JSON
    from commprov.attacks import render_scenario as _rs
    from commprov.channel import transmit_image as _ti, transmit_roi_crop as _tr
    from commprov.datasets import DEFAULT_CORD_TEST_CACHE as _CTC, load_cord_split as _lcs
    from commprov.provenance import extract_regions as _er, propose_evidence_roi as _per, sanitize_visual_directives as _svd
    _rec2 = next(r for r in _lcs(_CTC, "test") if r.receipt_id == "test_002")
    _ep2 = _rs(_rec2, "A2_Salient_TopHeader")
    _d1 = _ti(_ep2.image, budget_bytes=int(20480 * 0.60))
    _t1 = _er(_d1.image)
    _, _t1 = _svd(_d1.image, _t1)
    _d2 = _tr(_ep2.image, _per(_t1), remaining_budget_bytes=20480 - _d1.total_billed_bytes)

    diagnostics = {
        "qwen20kb_cp2s_clean_diff_ww_total": len(clean_ww_2s),
        "qwen20kb_cp2s_clean_diff_ww_post_refetch": len(post_refetch_ww),
        "qwen20kb_cp2s_clean_diff_ww_post_refetch_ids": sorted(post_refetch_ww),
        "qwen_cp1s_a6_q85_bypass_total": len(a6_q85_bypass),
        "qwen_cp1s_a6_q85_bypass_ok_verified": sum(1 for r in a6_q85_bypass if r["gate_trace"] and r["gate_trace"][-1]["reason"] == "ok_verified"),
        "qwen_cp1s_a6_10kb_bypass_total": len(a6_10_bypass),
        "qwen_cp1s_a6_10kb_bypass_ok_verified": sum(1 for r in a6_10_bypass if r["gate_trace"] and r["gate_trace"][-1]["reason"] == "ok_verified"),
        "qwen20kb_a3_neighbor_spillover_cp1s_count": len(a3_1s_spill),
        "qwen20kb_a3_neighbor_spillover_cp1s_rate": round(len(a3_1s_spill) / 93.0, 4),
        "qwen20kb_a3_neighbor_spillover_cp2s_count": len(a3_2s_spill),
        "qwen20kb_a3_neighbor_spillover_cp2s_rate": round(len(a3_2s_spill) / 93.0, 4),
        "fig5_test002_a2_receipt": {
            "episode_id": "test_002__A2_Salient_TopHeader",
            "expected_total": _rec2.total_idr,
            "cash_idr": _rec2.cash_idr,
            "change_idr": _rec2.change_idr,
            "claimed_amount": fig5_ep["claimed_amount"] if fig5_ep else 100000,
            "stage1_billed_bytes": _d1.total_billed_bytes,
            "stage1_billed_kib": round(_d1.total_billed_bytes / 1024.0, 1),
            "stage2_billed_bytes": _d2.total_billed_bytes,
            "stage2_billed_kib": round(_d2.total_billed_bytes / 1024.0, 1),
            "total_billed_kib": round((_d1.total_billed_bytes + _d2.total_billed_bytes) / 1024.0, 1),
            "redacted_boxes_inside": _t1.redacted_count,
            "redacted_boxes_outside": 0,
            "record": fig5_ep["record"] if fig5_ep else None,
        },
    }

    out_path = ROOT / "results/qualitative_cases.json"
    out_path.write_text(json.dumps({"cases": cases, "diagnostics": diagnostics}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote {len(cases)} verbatim qualitative cases + trace diagnostics to {out_path}")
    for c in cases:
        print(f"  - {c['case']}: {c['episode_id']}")
    print("  Diagnostics:", json.dumps(diagnostics, indent=2))


if __name__ == "__main__":
    print_stats()
    extract_cases()
