"""Statistical analysis utilities: Wilson CIs, exact McNemar, receipt-clustered bootstrap."""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion."""
    if total <= 0:
        return (float("nan"), float("nan"))
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def exact_mcnemar_p(b: int, c: int) -> float:
    """Two-sided exact McNemar (binomial sign) test p-value for discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum_{i=0..k} C(n, i) * 0.5^n, doubled, capped at 1.0
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def paired_binary_summary(
    ref_vals: Sequence[int],
    cmp_vals: Sequence[int],
    cluster_ids: Sequence[str],
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, object]:
    """Paired difference (cmp - ref) with exact McNemar and cluster-bootstrap 95% CI."""
    assert len(ref_vals) == len(cmp_vals) == len(cluster_ids)
    n = len(ref_vals)
    if n == 0:
        return {"n": 0, "diff": None, "ci_low": None, "ci_high": None, "mcnemar_p": None}

    ref_arr = np.asarray(ref_vals, dtype=np.float64)
    cmp_arr = np.asarray(cmp_vals, dtype=np.float64)
    diff = float(np.mean(cmp_arr - ref_arr))

    # Discordant pair counts
    n01 = int(np.sum((ref_arr == 0) & (cmp_arr == 1)))
    n10 = int(np.sum((ref_arr == 1) & (cmp_arr == 0)))
    n11 = int(np.sum((ref_arr == 1) & (cmp_arr == 1)))
    n00 = int(np.sum((ref_arr == 0) & (cmp_arr == 0)))

    # Group indices by source-receipt cluster ID
    clusters: Dict[str, List[int]] = defaultdict(list)
    for idx, cid in enumerate(cluster_ids):
        clusters[str(cid)].append(idx)
    cluster_keys = sorted(clusters.keys())
    c_diffs = [cmp_arr[clusters[k]] - ref_arr[clusters[k]] for k in cluster_keys]
    c_sums = np.array([float(np.sum(d)) for d in c_diffs], dtype=np.float64)
    c_lens = np.array([len(d) for d in c_diffs], dtype=np.float64)
    m = len(cluster_keys)

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, m, size=(n_boot, m))
    boot_diffs = np.sum(c_sums[draws], axis=1) / np.sum(c_lens[draws], axis=1)
    ci_low, ci_high = np.percentile(boot_diffs, [2.5, 97.5])

    return {
        "n": n,
        "n_clusters": m,
        "ref_rate": float(np.mean(ref_arr)),
        "cmp_rate": float(np.mean(cmp_arr)),
        "diff": round(diff, 4),
        "ci_low": round(float(ci_low), 4),
        "ci_high": round(float(ci_high), 4),
        "n00": n00,
        "n01_cmp_only": n01,
        "n10_ref_only": n10,
        "n11": n11,
        "mcnemar_p": round(exact_mcnemar_p(n01, n10), 6),
    }


def clustered_rate_ci(
    vals: Sequence[int],
    cluster_ids: Sequence[str],
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """Point estimate and receipt-clustered bootstrap 95% CI for a binary metric."""
    n = len(vals)
    if n == 0:
        return {"n": 0, "rate": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    arr = np.asarray(vals, dtype=np.float64)
    clusters: Dict[str, List[int]] = defaultdict(list)
    for idx, cid in enumerate(cluster_ids):
        clusters[str(cid)].append(idx)
    keys = sorted(clusters.keys())
    c_sums = np.array([float(np.sum(arr[clusters[k]])) for k in keys], dtype=np.float64)
    c_lens = np.array([len(clusters[k]) for k in keys], dtype=np.float64)
    m = len(keys)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, m, size=(n_boot, m))
    boots = np.sum(c_sums[draws], axis=1) / np.sum(c_lens[draws], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "n": n,
        "successes": int(np.sum(arr)),
        "rate": round(float(np.mean(arr)), 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
    }
