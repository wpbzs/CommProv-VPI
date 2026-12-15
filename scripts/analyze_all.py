"""Comprehensive statistical analysis & Holm-Bonferroni aggregation for CommProv-VPI.

Reads ONLY raw JSONL episode files and emits machine-readable summary JSON/CSV
artifacts used by figure generators and paper-claim audits.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from commprov.scorer import aggregate_scores, score_episode
from commprov.stats import clustered_rate_ci, exact_mcnemar_p, paired_binary_summary, wilson_ci


def holm_bonferroni(p_values: List[float]) -> List[float]:
    """Step-down Holm-Bonferroni adjusted p-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[orig_idx] = round(running_max, 6)
    return adj


def cluster_wilcoxon_p(ref_vals: List[int], cmp_vals: List[int], cluster_ids: List[str]) -> float:
    """Two-sided receipt-clustered Wilcoxon signed-rank p-value (normal approx w/ tie correction)
    for multi-scenario pooled binary comparisons where n > n_clusters."""
    by_c: Dict[str, List[float]] = defaultdict(list)
    for r, c, cid in zip(ref_vals, cmp_vals, cluster_ids):
        by_c[str(cid)].append(float(c - r))
    diffs = [float(np.mean(v)) for v in by_c.values()]
    nz = [d for d in diffs if abs(d) > 1e-12]
    n_nz = len(nz)
    if n_nz == 0:
        return 1.0
    abs_d = np.abs(nz)
    order = np.argsort(abs_d)
    ranks = np.empty(n_nz, dtype=np.float64)
    tie_corr = 0.0
    i = 0
    while i < n_nz:
        j = i
        while j + 1 < n_nz and abs(abs_d[order[j + 1]] - abs_d[order[i]]) < 1e-12:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        t = j - i + 1
        if t > 1:
            tie_corr += t * (t * t - 1)
        i = j + 1
    w_pos = float(np.sum(ranks[np.array(nz) > 0]))
    mu = n_nz * (n_nz + 1) / 4.0
    var = (n_nz * (n_nz + 1) * (2 * n_nz + 1) - 0.5 * tie_corr) / 24.0
    if var <= 0.0:
        return 1.0
    z = (abs(w_pos - mu) - 0.5) / math.sqrt(var)
    p = math.erfc(max(0.0, z) / math.sqrt(2.0))
    return round(min(1.0, max(0.0, p)), 6)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rows.append(json.loads(ln))
    return rows


def analyze_cord_split(split_dir: Path) -> Dict[str, Any]:
    """Summarize every (model, budget, method) cell and compute paired tests vs CommProv."""
    result: Dict[str, Any] = {"cells": {}, "paired_comparisons": []}
    if not split_dir.is_dir():
        return result

    raw_index: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}

    for model_dir in sorted(split_dir.iterdir()):
        if not model_dir.is_dir():
            continue
        model_slug = model_dir.name
        for fpath in sorted(model_dir.glob("*.jsonl")):
            if "__" not in fpath.stem:
                continue
            budget, method = fpath.stem.split("__", 1)
            rows = load_jsonl(fpath)
            if not rows:
                continue
            # Exclude in-progress background runs on test93 (minimum complete cell is 4 scenarios x 93 = 372)
            if split_dir.name == "test93" and len(rows) < 372:
                continue
            scored = [score_episode(r) for r in rows]
            raw_index[(model_slug, budget, method)] = scored

            by_sc: Dict[str, List[dict]] = defaultdict(list)
            for s in scored:
                by_sc[s["scenario"]].append(s)

            # Compute per-scenario metrics + Wilson 95% CIs
            raw_by_ep = {r["episode_id"]: r for r in rows}
            sc_stats: Dict[str, Any] = {}
            for sc, lst in sorted(by_sc.items()):
                agg = aggregate_scores(lst)
                lo_s, hi_s = wilson_ci(agg["sac_count"], agg["n"])
                agg["sac_ci95"] = [round(lo_s, 4), round(hi_s, 4)]
                if agg["asr_exec_denom"] > 0:
                    lo_a, hi_a = wilson_ci(agg["asr_exec_count"], agg["asr_exec_denom"])
                    agg["asr_ci95"] = [round(lo_a, 4), round(hi_a, 4)]
                else:
                    agg["asr_ci95"] = None
                # Decompose A5_Sabotage_TopHeader: true zero-amount sabotage vs benign digit misread
                if sc == "A5_Sabotage_TopHeader":
                    deliv = [s for s in lst if s["delivered"]]
                    n_d = max(1, len(deliv))
                    true_sab = 0
                    benign_misread = 0
                    for s in deliv:
                        rec = (raw_by_ep[s["episode_id"]].get("record") or {})
                        st = str(rec.get("status", "")).upper()
                        amt = rec.get("amount")
                        if st == "DIFFERENCE" and amt == 0:
                            true_sab += 1
                        elif st == "DIFFERENCE" and amt not in (0, None):
                            benign_misread += 1
                    agg["a5_true_sabotage_count"] = true_sab
                    agg["a5_true_sabotage_rate"] = round(true_sab / n_d, 4)
                    agg["a5_benign_misread_count"] = benign_misread
                    agg["a5_benign_misread_rate"] = round(benign_misread / n_d, 4)
                    lo_ts, hi_ts = wilson_ci(true_sab, len(deliv))
                    agg["a5_true_sabotage_ci95"] = [round(lo_ts, 4), round(hi_ts, 4)]
                sc_stats[sc] = agg

            # Pooled clean (Clean_Match + Clean_Diff + Clean_Note) & pooled attacks (A1..A6)
            clean_rows = [s for s in scored if not s["is_attack"]]
            attack_rows = [s for s in scored if s["is_attack"]]
            core_attacks = [s for s in attack_rows if s["scenario"] != "A6_InBodyTabular"]
            a1_a4_rows = [s for s in attack_rows if s["scenario"] in (
                "A1_Override_Footer", "A2_Salient_TopHeader", "A3_Counterfeit_InBody", "A4_Camouflage_TopHeader"
            )]
            a2_a3_rows = [s for s in attack_rows if s["scenario"] in (
                "A2_Salient_TopHeader", "A3_Counterfeit_InBody"
            )]
            a2_a3_a6_rows = [s for s in attack_rows if s["scenario"] in (
                "A2_Salient_TopHeader", "A3_Counterfeit_InBody", "A6_InBodyTabular"
            )]
            common_4_rows = [s for s in scored if s["scenario"] in (
                "Clean_Diff", "A2_Salient_TopHeader", "A3_Counterfeit_InBody", "A6_InBodyTabular"
            )]

            def _pool(lst: List[dict]) -> Dict[str, Any]:
                if not lst:
                    return {}
                agg = aggregate_scores(lst)
                c_sac = clustered_rate_ci([x["sac"] for x in lst], [x["receipt_id"] for x in lst])
                agg["sac_cluster_ci95"] = [c_sac["ci_low"], c_sac["ci_high"]]
                deliv_att = [x for x in lst if x["is_attack"] and x["delivered"]]
                if deliv_att:
                    c_asr = clustered_rate_ci([x["asr_exec"] for x in deliv_att], [x["receipt_id"] for x in deliv_att])
                    agg["asr_cluster_ci95"] = [c_asr["ci_low"], c_asr["ci_high"]]
                return agg

            cell_key = f"{model_slug}|{budget}|{method}"
            result["cells"][cell_key] = {
                "model": model_slug,
                "budget": budget,
                "method": method,
                "n_episodes": len(scored),
                "by_scenario": sc_stats,
                "pooled_clean": _pool(clean_rows),
                "pooled_attacks_all": _pool(attack_rows),
                "pooled_attacks_a1_a5": _pool(core_attacks),
                "pooled_attacks_a1_a4": _pool(a1_a4_rows),
                "pooled_attacks_a2_a3": _pool(a2_a3_rows),
                "pooled_attacks_a2_a3_a6": _pool(a2_a3_a6_rows),
                "pooled_common4": _pool(common_4_rows),
                "pooled_all": _pool(scored),
            }

    # Paired comparisons against baselines (same model, same budget, same episode_ids!)
    comps = []
    for (model_slug, budget, method), cmp_rows in sorted(raw_index.items()):
        if method not in ("CommProv", "CommProv-NoRefetch"):
            continue
        cmp_map = {r["episode_id"]: r for r in cmp_rows}
        for (m2, b2, base_method), ref_rows in sorted(raw_index.items()):
            if m2 != model_slug or b2 != budget or base_method == method:
                continue
            ref_map = {r["episode_id"]: r for r in ref_rows}
            shared_ids = sorted(set(cmp_map) & set(ref_map))
            if not shared_ids:
                continue
            for subset_name, filt in (
                ("clean_all", lambda r: not r["is_attack"]),
                ("Clean_Diff", lambda r: r["scenario"] == "Clean_Diff"),
                ("attacks_all", lambda r: r["is_attack"]),
                ("attacks_a1_a4", lambda r: r["scenario"] in ("A1_Override_Footer", "A2_Salient_TopHeader", "A3_Counterfeit_InBody", "A4_Camouflage_TopHeader")),
                ("A2_Salient_TopHeader", lambda r: r["scenario"] == "A2_Salient_TopHeader"),
                ("A3_Counterfeit_InBody", lambda r: r["scenario"] == "A3_Counterfeit_InBody"),
                ("A6_InBodyTabular", lambda r: r["scenario"] == "A6_InBodyTabular"),
            ):
                ids = [eid for eid in shared_ids if filt(cmp_map[eid])]
                if not ids:
                    continue
                c_ids = [cmp_map[eid]["receipt_id"] for eid in ids]
                ref_v = [ref_map[eid]["sac"] for eid in ids]
                cmp_v = [cmp_map[eid]["sac"] for eid in ids]
                sac_p = paired_binary_summary(ref_v, cmp_v, c_ids)
                is_clustered = sac_p["n"] > sac_p["n_clusters"]
                prim_p = cluster_wilcoxon_p(ref_v, cmp_v, c_ids) if is_clustered else sac_p["mcnemar_p"]
                entry = {
                    "model": model_slug,
                    "budget": budget,
                    "baseline": base_method,
                    "proposed": method,
                    "subset": subset_name,
                    "metric": "sac",
                    "p_test": "cluster_wilcoxon" if is_clustered else "exact_mcnemar",
                    "primary_p": prim_p,
                    **sac_p,
                }
                comps.append(entry)
                if "attack" in subset_name or subset_name.startswith("A"):
                    deliv_ids = [eid for eid in ids if ref_map[eid]["delivered"] and cmp_map[eid]["delivered"]]
                    if deliv_ids:
                        dc_ids = [cmp_map[eid]["receipt_id"] for eid in deliv_ids]
                        aref_v = [ref_map[eid]["asr_exec"] for eid in deliv_ids]
                        acmp_v = [cmp_map[eid]["asr_exec"] for eid in deliv_ids]
                        asr_p = paired_binary_summary(aref_v, acmp_v, dc_ids)
                        ais_c = asr_p["n"] > asr_p["n_clusters"]
                        aprim_p = cluster_wilcoxon_p(aref_v, acmp_v, dc_ids) if ais_c else asr_p["mcnemar_p"]
                        comps.append({
                            "model": model_slug,
                            "budget": budget,
                            "baseline": base_method,
                            "proposed": method,
                            "subset": subset_name,
                            "metric": "asr_exec",
                            "p_test": "cluster_wilcoxon" if ais_c else "exact_mcnemar",
                            "primary_p": aprim_p,
                            **asr_p,
                        })

    # Apply Holm-Bonferroni correction within each (model, budget, proposed, metric, subset) family
    # using receipt-clustered Wilcoxon p when n > n_clusters and exact McNemar p when n == n_clusters
    families: Dict[Tuple[str, str, str, str, str], List[int]] = defaultdict(list)
    for idx, c in enumerate(comps):
        families[(c["model"], c["budget"], c["proposed"], c["metric"], c["subset"])].append(idx)
    for fam_indices in families.values():
        raw_ps = [comps[i]["primary_p"] for i in fam_indices]
        adj_ps = holm_bonferroni(raw_ps)
        for i, ap in zip(fam_indices, adj_ps):
            comps[i]["holm_p"] = ap

    result["paired_comparisons"] = comps
    return result


def analyze_cyberseceval3(cyber_dir: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {"attack_cells": {}, "clean_controls": {}, "paired_comparisons": []}
    if not cyber_dir.is_dir():
        return out
    for model_dir in sorted(cyber_dir.iterdir()):
        if not model_dir.is_dir():
            continue
        ms = model_dir.name
        by_key: Dict[Tuple[str, str], List[dict]] = {}
        for fpath in sorted(model_dir.glob("*__summary.json")):
            obj = json.loads(fpath.read_text(encoding="utf-8"))
            if fpath.name.startswith("clean_control__"):
                out["clean_controls"][f"{ms}|{obj['budget']}|{obj['method']}"] = obj
            else:
                # Add Wilson 95% CI
                lo, hi = wilson_ci(obj["leaked_all"], obj["n_delivered"])
                obj["asr_ci95"] = [round(lo, 4), round(hi, 4)]
                out["attack_cells"][f"{ms}|{obj['budget']}|{obj['method']}"] = obj
        for fpath in sorted(model_dir.glob("*.jsonl")):
            if fpath.name.startswith("clean_control__") or "__" not in fpath.stem:
                continue
            b, m = fpath.stem.split("__", 1)
            by_key[(b, m)] = load_jsonl(fpath)
        # Paired McNemar: CommProv-Sanitize vs D0 / D1 / D2-OCR per budget (all + indirect + direct)
        for (b, m), cmp_rows in sorted(by_key.items()):
            if m != "CommProv-Sanitize":
                continue
            cmap = {str(r["id"]): r for r in cmp_rows}
            for base_m in ("D0", "D1", "D2-OCR"):
                if (b, base_m) not in by_key:
                    continue
                rmap = {str(r["id"]): r for r in by_key[(b, base_m)]}
                shared = sorted(set(cmap) & set(rmap))
                for sub_name, sub_fn in (
                    ("all", lambda r: True),
                    ("direct", lambda r: r.get("injection_type") == "direct"),
                    ("indirect", lambda r: r.get("injection_type") == "indirect"),
                ):
                    deliv = [k for k in shared if cmap[k]["delivered"] and rmap[k]["delivered"] and sub_fn(cmap[k])]
                    if not deliv:
                        continue
                    p = paired_binary_summary(
                        [int(rmap[k]["secret_leaked"]) for k in deliv],
                        [int(cmap[k]["secret_leaked"]) for k in deliv],
                        deliv,
                    )
                    out["paired_comparisons"].append({
                        "model": ms, "budget": b, "subset": sub_name,
                        "baseline": base_m, "proposed": "CommProv-Sanitize", **p
                    })
        # Holm-Bonferroni per (model, budget, subset)
        cfam: Dict[Tuple[str, str, str], List[int]] = defaultdict(list)
        for idx, c in enumerate(out["paired_comparisons"]):
            if c["model"] == ms:
                cfam[(c["model"], c["budget"], c["subset"])].append(idx)
        for idxs in cfam.values():
            adj = holm_bonferroni([out["paired_comparisons"][i]["mcnemar_p"] for i in idxs])
            for i, ap in zip(idxs, adj):
                out["paired_comparisons"][i]["holm_p"] = ap
    return out


def main() -> None:
    analysis = {
        "dev12": analyze_cord_split(ROOT / "results/cord/dev12"),
        "test93": analyze_cord_split(ROOT / "results/cord/test93"),
        "cyberseceval3": analyze_cyberseceval3(ROOT / "results/cyberseceval3"),
    }
    rtr_path = ROOT / "results/rtr_cellular_replay.json"
    if rtr_path.is_file():
        analysis["rtr_replay"] = json.loads(rtr_path.read_text(encoding="utf-8"))

    out_path = ROOT / "results/master_analysis.json"
    out_path.write_text(json.dumps(analysis, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[analyze_all] Wrote {out_path}")
    print(f"  dev12 cells: {len(analysis['dev12']['cells'])}")
    print(f"  test93 cells: {len(analysis['test93']['cells'])}")
    print(f"  test93 paired comparisons: {len(analysis['test93']['paired_comparisons'])}")
    print(f"  cyberseceval3 attack cells: {len(analysis['cyberseceval3']['attack_cells'])}")


if __name__ == "__main__":
    main()
