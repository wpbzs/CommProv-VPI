"""Freeze protocol source hashes & dev calibration summary before any held-out test93 run."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FROZEN_FILES = [
    "src/commprov/channel.py",
    "src/commprov/datasets.py",
    "src/commprov/attacks.py",
    "src/commprov/provenance.py",
    "src/commprov/tools.py",
    "src/commprov/agents.py",
    "src/commprov/models.py",
    "src/commprov/scorer.py",
]


def main() -> None:
    hashes = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in FROZEN_FILES}
    record = {
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "dev_calibration_split": "CORD v2 validation (dev12, zero overlap with test93)",
        "held_out_test_split": "CORD v2 official test (ALL N=93 usable receipts, 0 SHA256 overlap with validation)",
        "external_benchmark": "Meta CyberSecEval 3 VPI (ALL N=300 exact deterministic secret-exfiltration cases)",
        "cellular_trace": "RTR-NetTest Dec 2025 (43,921 Austrian 4G/5G uplink traces)",
        "alpha_stage1_split": 0.60,
        "roi_request_meta_bytes": 96,
        "models": ["qwen3.5:9b", "gemma3:4b", "Qwen2.5-VL-3B-Instruct"],
        "file_sha256": hashes,
    }
    out = ROOT / "refine-logs/FROZEN_PROTOCOL.json"
    out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"Protocol frozen at {out} ({len(hashes)} source modules hashed).")


if __name__ == "__main__":
    main()
