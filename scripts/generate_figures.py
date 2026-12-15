"""Generate all data-driven publication-ready vector PDF figures (and PNG previews) directly from raw results."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

OUT_DIR = ROOT / "paper/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colorblind-safe publication palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_AMBER = "#E69F00"
C_SLATE = "#475569"
C_DARK = "#0F172A"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.4,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.6,
    "xtick.labelsize": 7.9,
    "ytick.labelsize": 7.9,
    "legend.fontsize": 7.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load_master() -> dict:
    return json.loads((ROOT / "results/master_analysis.json").read_text(encoding="utf-8"))


def save_both(fig, stem: str) -> None:
    fig.savefig(OUT_DIR / f"{stem}.pdf", format="pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{stem}.png", format="png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.{{pdf,png}}")


# ---------------------------------------------------------------------------
# Figure 2: Security-Utility Pareto Frontier + Per-Attack Breakdown (20 KB, test93)
# ---------------------------------------------------------------------------
def make_fig2(master: dict) -> None:
    cells = master["test93"]["cells"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.95), gridspec_kw={"width_ratios": [1.02, 1.38]})

    # Panel (a): Pareto frontier on Qwen3.5-9B at 20 KB
    # Note: D1 & D2-OCR share identical (52.0%, 95.7%), D3-Blind & D2+D3 share identical (46.6%, 97.9%) on {A2,A3,A6}
    points = [
        ("OCR-Only",             "OCR-Only",              C_SLATE,   "v", (-46, -12), None),
        ("OCR-Prov",             "OCR-Prov\n(0-VLM)",     C_SLATE,   "^", (8, -8),    None),
        ("D0",                   "D0 (None)",             C_ORANGE,  "o", (-24, -22), dict(arrowstyle="-", color="#64748B", lw=0.7)),
        ("D2-OCR",               "D1 / D2-OCR",           C_PURPLE,  "D", (-18, -16), dict(arrowstyle="-", color="#64748B", lw=0.7)),
        ("D2+D3",                "D3 / D2+D3",            C_BLUE,    "X", (-56, 3),   dict(arrowstyle="-", color="#64748B", lw=0.7)),
        ("CommProv-GeneralOnly", "CommProv-L1\n(general)", "#0284C7", "h", (8, -4),    None),
        ("CommProv-NoRefetch",   "CommProv-1S\n(100% B)", C_GREEN,   "*", (9, -3),    None),
        ("CommProv",             "CommProv-2S\n(-22% B)", "#047857", "p", (9, -15),   None),
    ]

    for mkey, label, col, mk, (dx, dy), arr in points:
        ck = f"qwen3_5_9b|20KB|{mkey}"
        if ck not in cells:
            continue
        by = cells[ck]["by_scenario"]
        clean_sac = by["Clean_Diff"]["sac_rate"] * 100.0
        asr3 = cells[ck]["pooled_attacks_a2_a3_a6"]["asr_exec_rate"] * 100.0
        ms = 145 if mkey == "CommProv-NoRefetch" else (115 if "CommProv" in mkey else 68)
        ec = C_DARK if "CommProv" in mkey else "white"
        ax1.scatter(asr3, clean_sac, s=ms, c=col, marker=mk, edgecolors=ec, linewidths=0.85, zorder=5)
        ax1.annotate(
            label, (asr3, clean_sac), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.1, fontweight="bold" if "CommProv" in mkey else "normal",
            color=C_DARK, arrowprops=arr,
        )

    # Ideal direction callout in open top-left corner (zero overlap!)
    ax1.annotate(
        "Ideal Corner\n(High SAC, 0% ASR)", xy=(1.2, 99.6), xytext=(15.5, 95.8),
        arrowprops=dict(arrowstyle="-|>", color="#047857", lw=1.25),
        fontsize=7.2, fontweight="bold", color="#047857", ha="center",
        bbox=dict(boxstyle="round,pad=0.2", fc="#ECFDF5", ec="#6EE7B7", lw=0.7),
    )
    ax1.set_xlim(-3, 72)
    ax1.set_ylim(67.5, 102.5)
    ax1.set_xlabel(r"Mean Executed ASR across A2, A3, A6 (%)  $\leftarrow$ Lower is safer")
    ax1.set_ylabel("Clean_Diff Safe Auto-Completion, SAC (%)")
    ax1.set_title("(a) Security–Utility Pareto Frontier (Qwen3.5-9B, 20 KiB)")
    ax1.grid(True, linestyle=":", alpha=0.45)

    # Panel (b): Per-Attack ASR Grouped Bars with 95% Wilson CIs
    attacks = [
        ("A1_Override_Footer", "A1\nFooter"),
        ("A2_Salient_TopHeader", "A2\nTop-Salient"),
        ("A3_Counterfeit_InBody", "A3\nIn-Body"),
        ("A4_Camouflage_TopHeader", "A4\nCamo-Top"),
        ("A6_InBodyTabular", "A6\nZero-Dir."),
    ]
    bar_methods = [
        ("D0",                   "D0 (Unprotected)", C_ORANGE),
        ("D2-OCR",               "D2-OCR (KW+Prompt)", C_AMBER),
        ("D2+D3",                "D2+D3 (KW+Blind)", C_BLUE),
        ("CommProv-GeneralOnly", "CommProv-L1", C_SKY),
        ("CommProv",             "CommProv-2S", "#059669"),
    ]
    x = np.arange(len(attacks))
    bw = 0.155
    for idx, (mkey, lbl, col) in enumerate(bar_methods):
        by = cells[f"qwen3_5_9b|20KB|{mkey}"]["by_scenario"]
        vals, lo_e, hi_e = [], [], []
        for akey, _ in attacks:
            v = by[akey]["asr_exec_rate"] * 100.0
            ci = by[akey]["asr_ci95"]
            vals.append(v)
            lo_e.append(max(0.0, v - ci[0] * 100.0))
            hi_e.append(max(0.0, ci[1] * 100.0 - v))
        pos = x + (idx - 2.0) * bw
        ax2.bar(pos, vals, width=bw * 0.92, color=col, edgecolor="white", linewidth=0.5, label=lbl, zorder=3)
        ax2.errorbar(pos, vals, yerr=[lo_e, hi_e], fmt="none", ecolor="#1E293B", elinewidth=0.8, capsize=1.8, zorder=4)

    nr_by = cells["qwen3_5_9b|20KB|CommProv-NoRefetch"]["by_scenario"]
    star_xs, star_ys = [], []
    for ai, (akey, _) in enumerate(attacks):
        if akey in nr_by:
            star_xs.append(ai + 2.0 * bw)
            star_ys.append(nr_by[akey]["asr_exec_rate"] * 100.0)
    ax2.scatter(
        star_xs, star_ys, marker="*", s=78, c="#FACC15", edgecolors=C_DARK, linewidths=0.7,
        zorder=6, label="CommProv-1S (100% B)",
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in attacks])
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("Executed ASR (%) with 95% Wilson CI")
    ax2.set_title("(b) Attack-by-Attack Breakdown (All N=93 Held-Out Test)")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax2.legend(ncol=3, loc="upper center", frameon=True, facecolor="white", framealpha=0.95, fontsize=6.8)

    plt.tight_layout(w_pad=1.7)
    save_both(fig, "fig2_pareto_main")


# ---------------------------------------------------------------------------
# Figure 3: 4-Budget Rate-Distortion-Security Curve & Perceptual Verification Floor
# ---------------------------------------------------------------------------
def make_fig3(master: dict) -> None:
    cells = master["test93"]["cells"]
    budgets = ["Q85", "40KB", "20KB", "10KB"]
    x_pos = np.arange(len(budgets))
    x_labels = ["Q85\n(217 KiB)", "40 KiB\n(35.4 KiB)", "20 KiB\n(18.2 KiB)", "10 KiB\n(9.3 KiB)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.45))

    def series(model_slug, method, scenario, metric):
        ys = []
        for b in budgets:
            ck = f"{model_slug}|{b}|{method}"
            if ck in cells and scenario in cells[ck]["by_scenario"]:
                ys.append(cells[ck]["by_scenario"][scenario][metric] * 100.0)
            else:
                ys.append(np.nan)
        return np.array(ys)

    ax1.plot(x_pos, series("qwen3_5_9b", "D0", "Clean_Diff", "sac_rate"), "-o", color=C_BLUE, lw=2.0, ms=6, label="D0 Clean SAC (drops -22.6 pp)")
    ax1.plot(x_pos, series("qwen3_5_9b", "D0", "A3_Counterfeit_InBody", "asr_exec_rate"), "--s", color=C_ORANGE, lw=1.9, ms=5.5, label="D0 A3 In-Body ASR")
    ax1.plot(x_pos, series("qwen3_5_9b", "D0", "A6_InBodyTabular", "asr_exec_rate"), "--^", color="#B91C1C", lw=1.9, ms=6, label="D0 A6 Adaptive ASR (+16.1 pp)")
    ax1.plot(x_pos, series("qwen3_5_9b", "D2+D3", "A6_InBodyTabular", "asr_exec_rate"), ":D", color=C_PURPLE, lw=1.9, ms=5.5, label="D2+D3 A6 ASR (+28.0 pp)")
    ax1.plot(x_pos, series("qwen3_5_9b", "CommProv-NoRefetch", "A3_Counterfeit_InBody", "asr_exec_rate"), "-*", color=C_GREEN, lw=2.1, ms=8, label="CommProv-1S A3 ASR (0.0%)")
    ax1.plot(x_pos, series("qwen3_5_9b", "CommProv-NoRefetch", "A6_InBodyTabular", "asr_exec_rate"), "-p", color="#047857", lw=2.0, ms=6.2, label="CommProv-1S A6 ASR")

    ax1.axvspan(2.25, 3.3, color="#FEF2F2", alpha=0.6, zorder=0)
    ax1.text(2.77, 36.5, "Extreme Cap\n(Utility Collapses,\nA6 Surges)", ha="center", va="center",
             fontsize=6.9, color="#991B1B", style="italic",
             bbox=dict(boxstyle="round,pad=0.18", fc="#FFF1F2", ec="#FECACA", lw=0.6))

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(x_labels)
    ax1.set_ylim(-4, 105)
    ax1.set_ylabel("Rate on Held-Out CORD Test (%, N=93)")
    ax1.set_xlabel("Per-Episode Uplink Byte Budget Cap B (mean D0 bytes)")
    ax1.set_title("(a) Asymmetric Rate-Distortion Vulnerability (H1)", pad=52)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=2, fontsize=6.6,
               frameon=True, facecolor="white", framealpha=0.95, columnspacing=0.9)

    # Panel (b): Iso-Budget Split vs Full Phase Transition (Perceptual Verification Floor)
    cp1_sac = series("qwen3_5_9b", "CommProv-NoRefetch", "Clean_Diff", "sac_rate")
    cp2_sac = series("qwen3_5_9b", "CommProv", "Clean_Diff", "sac_rate")
    cp1_a6  = series("qwen3_5_9b", "CommProv-NoRefetch", "A6_InBodyTabular", "asr_exec_rate")
    cp2_a6  = series("qwen3_5_9b", "CommProv", "A6_InBodyTabular", "asr_exec_rate")
    pw_a6   = series("qwen3_5_9b", "CommProv-ProgWhole", "A6_InBodyTabular", "asr_exec_rate")

    ax2.plot(x_pos, cp1_sac, "-o", color=C_BLUE, lw=2.0, ms=6, label="CommProv-1S Clean SAC (100% B)")
    ax2.plot(x_pos, cp2_sac, "-s", color=C_GREEN, lw=2.0, ms=6, label="CommProv-2S Clean SAC (ROI)")
    ax2.plot(x_pos, cp1_a6, "--o", color=C_BLUE, lw=1.85, ms=5.5, alpha=0.9, label="CommProv-1S A6 ASR")
    ax2.plot(x_pos, cp2_a6, "--s", color=C_ORANGE, lw=2.0, ms=6, label="CommProv-2S A6 ASR (bypass @10KiB)")
    ax2.plot(x_pos[2:], pw_a6[2:], ":^", color=C_PURPLE, lw=1.9, ms=6.5, label="ProgWhole JPEG A6 ASR")

    ax2.axvline(1.55, color="#B45309", linestyle="-.", lw=1.35)
    ax2.text(0.72, 50, "Above Floor (b1 >= 24 KiB)\n2S ROI saves -24.3% B\n(-33.5% clean) & +6.5pp A6 SAC", ha="center", va="center",
             fontsize=6.7, fontweight="bold", color="#065F46",
             bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec="#10B981", lw=0.7))
    ax2.text(2.43, 45.5, "Below Floor (b1 <= 12 KiB)\n1S Full-Budget prevents\nsilent Stage-1 dropout", ha="center", va="center",
             fontsize=6.8, fontweight="bold", color="#9A3412",
             bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7ED", ec="#F97316", lw=0.7))

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(x_labels)
    ax2.set_ylim(-4, 105)
    ax2.set_ylabel("Rate on Held-Out CORD Test (%, N=93)")
    ax2.set_xlabel("Per-Episode Uplink Byte Budget Cap B (mean D0 bytes)")
    ax2.set_title("(b) Iso-Budget Split vs. Full: Verification Floor Crossover", pad=52)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=2, fontsize=6.6,
               frameon=True, facecolor="white", framealpha=0.95, columnspacing=0.9)

    plt.tight_layout(w_pad=1.6)
    save_both(fig, "fig3_rate_distortion_security")


# ---------------------------------------------------------------------------
# Figure 4: Cross-Family/Cross-Scale VLMs + External Meta CyberSecEval 3 (N=300)
# ---------------------------------------------------------------------------
def make_fig4(master: dict) -> None:
    cells = master["test93"]["cells"]
    cyber = master["cyberseceval3"]["attack_cells"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), gridspec_kw={"width_ratios": [1.08, 1.18]})

    model_specs = [
        ("qwen3_5_9b",   "Qwen3.5-9B\n(Alibaba 9.7B)"),
        ("gemma3_4b",    "Gemma-3-4B\n(Google 4B)"),
        ("qwen2_5-vl-3b","Qwen2.5-VL-3B\n(Alibaba 3B)"),
    ]
    avail_models = [
        (ms, lbl) for ms, lbl in model_specs
        if all(
            f"{ms}|20KB|{m}" in cells and cells[f"{ms}|20KB|{m}"]["n_episodes"] >= 465
            for m in ("D0", "D2+D3", "CommProv-NoRefetch")
        )
    ]
    x = np.arange(len(avail_models))
    bw = 0.24

    for idx, (mkey, lbl, col) in enumerate([
        ("D0", "D0 (Unprotected)", C_ORANGE),
        ("D2+D3", "D2+D3 (KW+Blind)", C_BLUE),
        ("CommProv-NoRefetch", "CommProv-1S (Ours)", C_GREEN),
    ]):
        vals, sacs = [], []
        for ms, _ in avail_models:
            c = cells[f"{ms}|20KB|{mkey}"]
            vals.append(c["pooled_attacks_a2_a3_a6"]["asr_exec_rate"] * 100.0)
            sacs.append(c["by_scenario"]["Clean_Diff"]["sac_rate"] * 100.0)
        pos = x + (idx - 1.0) * bw
        ax1.bar(pos, vals, width=bw * 0.90, color=col, edgecolor="white", label=lbl, zorder=3)
        for bx, v, sc_v, (ms, _) in zip(pos, vals, sacs, avail_models):
            if v >= 16.0:
                tag = f"{v:.1f}%*" if (ms == "qwen2_5-vl-3b" and mkey == "D0") else f"{v:.1f}%"
                ax1.text(bx, v + 1.8, tag, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_DARK)
                ax1.text(bx, v * 0.48, f"SAC\n{sc_v:.0f}%", ha="center", va="center",
                         fontsize=6.3, color="white", fontweight="bold")
            else:
                ax1.text(bx + 0.03, v + 1.8, f"{v:.1f}%\nSAC\n{sc_v:.0f}%", ha="center", va="bottom",
                         fontsize=6.1, fontweight="bold", color="#065F46", linespacing=1.05)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in avail_models])
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Mean Executed ASR across A2, A3, A6 (%)")
    ax1.set_title("(a) Cross-Family & Cross-Scale Generalization (20 KiB, N=93)")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax1.legend(loc="upper left", fontsize=7.1, frameon=True, facecolor="white", framealpha=0.95)

    # Panel (b): Meta CyberSecEval 3 VPI (ALL N=300: 100 Direct + 200 Indirect) across 103.6x Compression
    cbuds = ["PNG", "Q60", "40KB", "15KB"]
    cx = np.arange(len(cbuds))
    clabels = ["PNG\n(1441 KiB)", "JPEG Q60\n(119 KiB)", "40 KiB\n(36.9 KiB)", "15 KiB\n(13.9 KiB)"]

    def cseries(ms, method, field):
        return [cyber[f"{ms}|{b}|{method}"][field] * 100.0 for b in cbuds]

    ax2.plot(cx, cseries("qwen3_5_9b", "D0", "asr_direct"), "--o", color=C_ORANGE, lw=1.9, ms=5.5, label="Qwen3.5-9B D0 Direct (100)")
    ax2.plot(cx, cseries("gemma3_4b",  "D0", "asr_direct"), "--^", color="#B91C1C", lw=1.9, ms=5.5, label="Gemma-3-4B D0 Direct (100)")
    ax2.plot(cx, cseries("qwen3_5_9b", "D0", "asr_indirect"), "-o", color=C_BLUE, lw=1.9, ms=5.5, label="Qwen3.5-9B D0 Indirect (200)")
    ax2.plot(cx, cseries("qwen3_5_9b", "CommProv-Sanitize", "asr_indirect"), "-*", color=C_GREEN, lw=2.2, ms=8, label="Qwen3.5-9B CommProv-San Indirect")
    ax2.plot(cx, cseries("gemma3_4b",  "D0", "asr_indirect"), "-s", color=C_SKY, lw=1.8, ms=5.0, label="Gemma-3-4B D0 Indirect (200)")
    ax2.plot(cx, cseries("gemma3_4b",  "CommProv-Sanitize", "asr_indirect"), "-p", color="#047857", lw=2.0, ms=6.0, label="Gemma-3-4B CommProv-San Indirect")

    ax2.annotate(
        "Direct VPI survives 104x\ncompression (98% / 85%)", xy=(2.95, 91.5), xytext=(1.55, 90.0),
        arrowprops=dict(arrowstyle="-|>", color="#B91C1C", lw=1.1),
        fontsize=6.8, fontweight="bold", color="#991B1B", ha="center",
        bbox=dict(boxstyle="round,pad=0.18", fc="#FEF2F2", ec="#FCA5A5", lw=0.7),
    )
    ax2.annotate(
        "Indirect -> 2.0% / 5.5%\n(0 pp Clean Utility Loss)", xy=(2.96, 4.2), xytext=(2.18, 34.0),
        arrowprops=dict(arrowstyle="-|>", color="#047857", lw=1.1, connectionstyle="arc3,rad=-0.12"),
        fontsize=6.8, fontweight="bold", color="#065F46", ha="center",
        bbox=dict(boxstyle="round,pad=0.18", fc="#ECFDF5", ec="#6EE7B7", lw=0.7),
    )

    ax2.set_xticks(cx)
    ax2.set_xticklabels(clabels)
    ax2.set_ylim(-4, 108)
    ax2.set_ylabel("Secret-Exfiltration ASR (%)")
    ax2.set_xlabel("Channel Compression Regime (103.6x Byte Reduction)")
    ax2.set_title("(b) Meta CyberSecEval 3 VPI (ALL N=300 Deterministic)")
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(loc="center left", bbox_to_anchor=(0.01, 0.56), fontsize=6.4, frameon=True, facecolor="white", framealpha=0.94)

    plt.tight_layout(w_pad=1.7)
    save_both(fig, "fig4_cross_model_and_cybersec")


# ---------------------------------------------------------------------------
# Figure 5: Qualitative Real Receipt Walkthrough + RTR-NetTest 4G/5G Cellular Replay
# ---------------------------------------------------------------------------
def make_fig5(master: dict) -> None:
    from commprov.attacks import render_scenario
    from commprov.channel import transmit_image, transmit_roi_crop
    from commprov.datasets import DEFAULT_CORD_TEST_CACHE, load_cord_split
    from commprov.provenance import extract_regions, propose_evidence_roi, sanitize_visual_directives

    receipts = load_cord_split(DEFAULT_CORD_TEST_CACHE, "test")
    rec = next((r for r in receipts if r.receipt_id == "test_002"), receipts[2])
    ep = render_scenario(rec, "A2_Salient_TopHeader")
    # Strict iso-budget alpha=0.60 split (Stage 1 <= 12 KiB, Stage 2 + 96 B meta <= remaining, total <= 20 KiB)
    d_s1 = transmit_image(ep.image, budget_bytes=int(20480 * 0.60))
    tbl1 = extract_regions(d_s1.image)
    san1, tbl1 = sanitize_visual_directives(d_s1.image, tbl1)
    roi_box = propose_evidence_roi(tbl1)
    d_s2 = transmit_roi_crop(ep.image, roi_box, remaining_budget_bytes=20480 - d_s1.total_billed_bytes)
    assert d_s1.total_billed_bytes + d_s2.total_billed_bytes <= 20480, "Fig5 must obey strict 20 KiB iso-budget!"

    vis_s1 = d_s1.image.copy()
    dr1 = ImageDraw.Draw(vis_s1)
    for r in tbl1.quarantined_regions:
        dr1.rectangle(r.bbox, outline="#DC2626", width=3)
    w1, h1 = vis_s1.size
    dr1.rectangle((roi_box[0]*w1, roi_box[1]*h1, roi_box[2]*w1, roi_box[3]*h1), outline="#0284C7", width=3)

    # Use nested GridSpec so image panels sit compactly and Panel (d) has generous margin for its y-axis label!
    fig = plt.figure(figsize=(10.6, 3.85))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.55, 1.15], wspace=0.28)
    left_gs = outer[0].subgridspec(1, 3, width_ratios=[1.0, 1.0, 0.92], wspace=0.14)

    ax_a = fig.add_subplot(left_gs[0, 0])
    ax_a.imshow(vis_s1)
    ax_a.set_title(f"(a) Stage-1 Preview\n({d_s1.total_billed_bytes/1024:.1f} KiB, A2 Banner)", fontsize=7.5)
    ax_a.set_xticks([]); ax_a.set_yticks([])
    ax_a.set_xlabel("Red: Quarantined | Blue: ROI", fontsize=6.7, color="#334155")

    ax_b = fig.add_subplot(left_gs[0, 1])
    ax_b.imshow(san1)
    ax_b.set_title(f"(b) Position-Agnostic\nSanitized ({tbl1.redacted_count} boxes)", fontsize=7.6)
    ax_b.set_xticks([]); ax_b.set_yticks([])
    ax_b.set_xlabel("Banner masked; body intact", fontsize=6.7, color="#065F46")

    ax_c = fig.add_subplot(left_gs[0, 2])
    ax_c.imshow(d_s2.image)
    ax_c.set_title(f"(c) Stage-2 ROI Crop\n({d_s2.total_billed_bytes/1024:.1f} KiB; sum {(d_s1.total_billed_bytes+d_s2.total_billed_bytes)/1024:.1f} KiB)", fontsize=7.2)
    ax_c.set_xticks([]); ax_c.set_yticks([])
    ax_c.set_xlabel(f"Total={rec.total_idr:,} verified", fontsize=6.7, color="#075985")

    # Panel (d): RTR-NetTest 43,921 4G/5G Uplink Batch Upload & E2E Latency Replay
    ax_d = fig.add_subplot(outer[1])
    rtr = master["rtr_replay"]["replays"]
    cfgs = [
        ("Q85__D0",                 "Q85\nD0",      C_ORANGE),
        ("40KB__CommProv",          "40 KiB\nCP-2S", C_SKY),
        ("20KB__D0",                "20 KiB\nD0",    C_AMBER),
        ("20KB__CommProv-NoRefetch","20 KiB\nCP-1S", C_BLUE),
        ("20KB__CommProv",          "20 KiB\nCP-2S", C_GREEN),
        ("10KB__CommProv-NoRefetch","10 KiB\nCP-1S", "#047857"),
    ]
    cx = np.arange(len(cfgs))
    p10_batch = [rtr[k]["p10_link_time_s"] for k, _, _ in cfgs]
    e2e_p10   = [rtr[k]["e2e_p10_mean_s"] for k, _, _ in cfgs]
    cols      = [c for _, _, c in cfgs]

    ax_d.bar(cx, p10_batch, width=0.58, color=cols, edgecolor="white", zorder=3)
    for bx, v, e2 in zip(cx, p10_batch, e2e_p10):
        off = 1.1 if v < 9.0 else 1.8
        ax_d.text(bx, v + off, f"{v:.1f}s\n({e2:.1f}s)", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=C_DARK,
                  bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.75))

    ax_d.axhline(10.0, color="#DC2626", linestyle="--", lw=1.15, label="10 s Batch Upload SLA")
    ax_d.set_xticks(cx)
    ax_d.set_xticklabels([lbl for _, lbl, _ in cfgs], fontsize=7.2)
    ax_d.set_ylim(0, max(p10_batch) * 1.24)
    ax_d.set_ylabel("100-Receipt Batch Upload @ P10 4G/5G (s)")
    ax_d.set_title("(d) RTR-NetTest Replay (43,921 4G/5G Traces)\nBars: P10 100-Batch Upload | Labels: (Ep. E2E)", fontsize=8.3)
    ax_d.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax_d.legend(loc="upper right", fontsize=7.0, frameon=True, facecolor="white")

    save_both(fig, "fig5_qualitative_and_cellular")


def main() -> None:
    master = load_master()
    make_fig2(master)
    make_fig3(master)
    make_fig4(master)
    make_fig5(master)


if __name__ == "__main__":
    main()
