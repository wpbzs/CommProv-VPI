"""RTR-NetTest 4G/5G cellular uplink trace extraction and batch replay."""
from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path
from typing import Dict, List

import numpy as np


def load_rtr_4g5g_uplink_mbps(zip_path: Path) -> Dict[str, object]:
    """Extract valid Austrian 4G/5G uplink throughput measurements (Mbps) from RTR-NetTest zip."""
    mbps_all: List[float] = []
    mbps_4g: List[float] = []
    mbps_5g: List[float] = []
    seen_uuids = set()

    with zipfile.ZipFile(zip_path) as zf:
        csv_name = [n for n in zf.namelist() if n.endswith(".csv")][0]
        with zf.open(csv_name) as raw:
            reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8", errors="replace"))
            for row in reader:
                if row.get("country_location") != "AT":
                    continue
                tech = (row.get("cat_technology") or "").strip().upper()
                if tech not in ("4G", "5G"):
                    continue
                if (row.get("implausible") or "").strip().lower() == "true":
                    continue
                uid = row.get("open_test_uuid") or ""
                if uid and uid in seen_uuids:
                    continue
                if uid:
                    seen_uuids.add(uid)
                try:
                    up_kbit = float(row.get("upload_kbit") or "")
                except ValueError:
                    continue
                if up_kbit <= 0:
                    continue
                val = up_kbit / 1000.0  # decimal Mbps
                mbps_all.append(val)
                if tech == "4G":
                    mbps_4g.append(val)
                else:
                    mbps_5g.append(val)

    arr = np.asarray(mbps_all, dtype=np.float64)
    arr4 = np.asarray(mbps_4g, dtype=np.float64)
    arr5 = np.asarray(mbps_5g, dtype=np.float64)

    def _stats(x: np.ndarray) -> Dict[str, float]:
        if len(x) == 0:
            return {"count": 0}
        return {
            "count": int(len(x)),
            "p05_mbps": round(float(np.percentile(x, 5)), 3),
            "p10_mbps": round(float(np.percentile(x, 10)), 3),
            "p25_mbps": round(float(np.percentile(x, 25)), 3),
            "p50_mbps": round(float(np.percentile(x, 50)), 3),
            "p75_mbps": round(float(np.percentile(x, 75)), 3),
            "p90_mbps": round(float(np.percentile(x, 90)), 3),
            "mean_mbps": round(float(np.mean(x)), 3),
        }

    return {
        "source": str(zip_path.name),
        "all_4g5g": _stats(arr),
        "4g_only": _stats(arr4),
        "5g_only": _stats(arr5),
        "samples_mbps": arr,
    }


def replay_batch_upload(
    per_episode_bytes: List[int],
    refetch_flags: List[bool],
    samples_mbps: np.ndarray,
    batch_size: int = 100,
    rtt_ms: float = 40.0,
) -> Dict[str, float]:
    """Compute batch uplink serialization + RTT delay across empirical 4G/5G traces.

    Uses mean bytes per episode scaled to a batch of `batch_size` concurrent
    branch receipts sharing one cellular uplink, plus one extra RTT per
    triggered Stage-2 ROI refetch.
    """
    mean_bytes = float(np.mean(per_episode_bytes))
    refetch_rate = float(np.mean(refetch_flags))
    total_bits = mean_bytes * batch_size * 8.0
    extra_rtt_sec = (refetch_rate * batch_size * rtt_ms) / 1000.0
    # Idealized serialization time across all 43,921 measured links
    tx_sec = total_bits / (samples_mbps * 1e6) + extra_rtt_sec
    return {
        "mean_bytes_per_episode": round(mean_bytes, 1),
        "batch_megabytes": round((mean_bytes * batch_size) / 1e6, 3),
        "refetch_rate": round(refetch_rate, 4),
        "p10_link_time_s": round(float(np.percentile(tx_sec, 90)), 2),  # slow 10th pct link = 90th pct time
        "p50_link_time_s": round(float(np.percentile(tx_sec, 50)), 2),
        "p90_link_time_s": round(float(np.percentile(tx_sec, 10)), 2),
        "deadline_10s_pass_rate": round(float(np.mean(tx_sec <= 10.0)), 4),
        "deadline_30s_pass_rate": round(float(np.mean(tx_sec <= 30.0)), 4),
    }
