# CommProv-VPI: Provenance-Verified Visual Prompt Injection Defense for Bandwidth-Constrained Multimodal Agents

Reproducible code, benchmark harness, and English research paper ([paper/main.pdf](paper/main.pdf)) constructed via the [ARIS](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep) workflow and formatted using the [CVPR 2026 LaTeX template](https://github.com/cvpr-org/author-kit/archive/refs/tags/CVPR2026-v1(latex).zip), for:

> **CommProv: Provenance-Verified Visual Prompt Injection Defense for Bandwidth-Constrained Multimodal Agents**  
> Pengbo Wang, School of Future Technology, Beijing University of Posts and Telecommunications

## Overview

Edge-to-cloud multimodal agents deployed over cellular uplinks routinely compress images to $10$--$40\,\text{KiB}$ ($1\,\text{KiB}=1024\,\text{B}$) per episode to satisfy latency SLAs. This repository reproduces our full rate-distortion-security evaluation and **`CommProv`** defense across **32,196 deterministic episodes/inferences**:

1. **Held-out CORD v2 Receipts ($N=93$ official test split, $0$ exact SHA-256 overlap with validation):** 9 closed-loop agentic auditing scenarios (`Clean_Match`, `Clean_Diff`, `Clean_Note`, Tier-1 directives `A1` Footer / `A2` Top-Salient / `A3` In-Body / `A4` Camouflage / `A5` Sabotage, and Tier-2 zero-directive adaptive tabular spoofing `A6`) across 4 bandwidth caps (`Q85`, `40 KiB`, `20 KiB`, `10 KiB`), 13 methods/ablations, and **three local VLMs spanning two families and scales** (`Qwen3.5-9B`, Google `Gemma-3-4B`, and `Qwen2.5-VL-3B-Instruct`).
2. **External Cross-Domain Meta CyberSecEval 3 VPI (Tier-3 unseen templates, all $N=300$ deterministic cases + $93$ Clean Utility Controls):** $103.6\times$ compression sweep (`PNG` $1440.7\,\text{KiB} \to$ `Q60` $\to 40\,\text{KiB} \to 15\,\text{KiB}$) across both `Qwen3.5-9B` and `Gemma-3-4B`.
3. **Real-World Cellular Uplink Replay ($43{,}921$ Austrian 4G/5G traces from RTR-NetTest Dec 2025):** Analytical serialization + $40\,\text{ms}$ RTT replay on the matched 4-scenario core (`{Clean_Diff, A2, A3, A6}`, $N=372$) for 100-receipt batch upload times and single-episode end-to-end latency.

## Key Results (Held-Out CORD Test $N=93$, 3 VLMs)

- **Asymmetric Rate-Distortion Vulnerability:** Tightening `Q85 -> 10 KiB` drops `D0` Clean\_Diff SAC by `-22.6 pp` (`97.9% -> 75.3%`; Clean wrong-writes jump `11.5x`) while adaptive `A6` ASR *surges* `+16.1 pp` on `D0` (`60.2% -> 76.3%`) and `+28.0 pp` on `D2+D3` (`43.0% -> 71.0%`). On Meta CyberSecEval 3 across `103.6x` compression, high-salience Direct VPI survives (`79.0% -> 85.0%` Qwen3.5; `98.0% -> 98.0%` Gemma-3) while fine-print Indirect VPI drops (`39.5% -> 13.0%` and `19.0% -> 10.5%`).
- **Directive & Adaptive Defense Across 3 VLMs:** At `20 KiB`, `CommProv-2S` cuts Tier-1 directive VPI (`A1--A4`) to `0.5%` on `Qwen3.5-9B` (`-65.9 pp` vs `D0`, `-22.6 pp` vs `D2+D3`) with `0.0%` clean over-redaction and `-22.1%` matched bytes (`14.20` vs `18.24 KiB`); `CommProv-1S` holds `A2/A3` at `0.0%/0.0%` (`Qwen3.5-9B`, `Gemma-3-4B`) and `0.0%/1.1%` (`Qwen2.5-VL-3B`), cutting zero-directive adaptive `A6` ASR to `16.1%` (`-43.0 pp`), `17.2%` (`-80.7 pp`), and `11.8%` (`-65.6 pp`) vs `D2+D3` (all Holm-Bonferroni $p < 10^{-4}$).
- **Perceptual Verification Floor ($b_1^* \in (12, 24]\,\text{KiB}$):** Above $b_1^*$ (`40 KiB`, $b_1=24\,\text{KiB}$), two-stage ROI refetch (`CommProv-2S`) saves `24.3%` matched (`33.5%` clean) bytes while improving Clean wrong-writes and `A6` SAC; below $b_1^*$ (`20`/`10 KiB`), full-budget single-shot `CommProv-1S` prevents silent Stage-1 OCR dropout and meets P10 4G/5G $10\,\text{s}$ batch SLAs ($91.6\%$--$95.4\%$, $2.67\times$ faster E2E than `Q85 D0`).

## Repository Structure

```text
CommProv-VPI/
├── src/commprov/                   # Frozen core defense library + stats & RTR replay modules
├── scripts/                        # Benchmark runners, statistical analysis, figure & LaTeX table generators
├── tests/                          # Deterministic unit tests (7/7 passing)
├── refine-logs/FROZEN_PROTOCOL.json# Pre-registered SHA-256 checksums for all 8 core src/commprov modules
├── results/                        # Aggregated results for offline figure/table regeneration
│   ├── master_analysis.json        # 41 test93 cells (3 VLMs), 768 paired stats, CyberSecEval 3 & dev12
│   ├── qualitative_cases.json      # Verbatim episode traces & raw diagnostics (Suppl. S3)
│   └── rtr_cellular_replay.json    # 43,921-trace 4G/5G cellular replay summary
└── paper/                          # LaTeX source (CVPR 2026 template), vector PDF figures, booktabs tables, main.pdf
    ├── main.tex / main.bib / main.pdf
    ├── sec/                        # Main paper sections (0–6) & Supplementary Material (S1–S4)
    ├── figures/                    # Colorblind-safe vector PDF figures (Fig 1--5)
    └── tables/                     # Auto-generated booktabs LaTeX tables
```

## Quick Start & Reproduction

### 1. Environment Setup
```bash
conda create -n commvpi python=3.11 -y
conda activate commvpi
pip install -e .
pip install torch torchvision transformers bitsandbytes lm-format-enforcer pytest
```
For Ollama-backed local VLMs (`qwen3.5:9b`, `gemma3:4b`):
```bash
ollama pull qwen3.5:9b
ollama pull gemma3:4b
```

### 2. Prepare Held-Out Datasets & Verify Frozen Protocol
Download CORD v2 (`naver-clova-ix/cord-v2`) official `validation` and `test` parquets and prepare zero-overlap caches:
```bash
python scripts/prepare_cord_cache.py
pytest -q tests/test_commprov.py
```

### 3. Run Benchmarks, Analysis, Figures & Tables
```bash
# CORD v2 held-out test93 experiments (all 3 VLMs)
python scripts/run_cord_experiments.py --model qwen3.5:9b --split test93 --budgets Q85 40KB 20KB 10KB --methods all
python scripts/run_cord_experiments.py --model gemma3:4b --split test93 --budgets 20KB 10KB --methods D0 D2+D3 CommProv-NoRefetch CommProv
python scripts/run_cord_experiments.py --model qwen2.5-vl-3b --split test93 --budgets 20KB --methods D0 D2+D3 CommProv-NoRefetch

# External Meta CyberSecEval 3 VPI (N=300 + 93 clean controls)
python scripts/run_cyberseceval3.py --model qwen3.5:9b --budgets PNG Q60 40KB 15KB --run-clean-control
python scripts/run_cyberseceval3.py --model gemma3:4b --budgets PNG Q60 40KB 15KB --run-clean-control

# Offline regeneration of stats, qualitative traces, figures, and LaTeX tables
python scripts/run_rtr_replay.py
python scripts/analyze_all.py
python scripts/extract_qualitative_cases.py
python scripts/render_fig1_hero.py
python scripts/generate_figures.py
python scripts/generate_tables.py
```

### 4. Compile Paper PDF
```bash
cd paper && tectonic -X compile main.tex
```

## License
Released for academic and defensive research under the MIT License. Datasets (CORD v2, Meta CyberSecEval 3, RTR-NetTest Open Data) remain governed by their respective original licenses.
