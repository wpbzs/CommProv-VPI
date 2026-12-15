"""Generate Figure 1: CommProv System Architecture & Iso-Budget Provenance Pipeline (Vector PDF + PNG)."""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = Path(__file__).resolve().parents[1] / "paper/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def box(ax, x, y, w, h, title, body="", fc="#F8FAFC", ec="#334155", lw=1.2,
        title_c="#0F172A", body_c="#334155", title_fs=8.4, body_fs=6.8, title_y=0.74, body_y=0.33):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.015",
                       facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3)
    ax.add_patch(p)
    if body:
        ax.text(x + w / 2, y + h * title_y, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=title_c, zorder=4, family="DejaVu Sans")
        ax.text(x + w / 2, y + h * body_y, body, ha="center", va="center",
                fontsize=body_fs, color=body_c, zorder=4, family="DejaVu Sans", linespacing=1.28)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=title_c, zorder=4, family="DejaVu Sans")


def arrow(ax, x1, y1, x2, y2, color="#334155", ls="-", lw=1.35, rad=0.0,
          label="", lx=None, ly=None, lcolor=None, lfs=6.6):
    arr = FancyArrowPatch((x1, y1), (x2, y2),
                          arrowstyle="-|>,head_length=4.5,head_width=2.6",
                          connectionstyle=f"arc3,rad={rad}",
                          color=color, linestyle=ls, linewidth=lw, zorder=5)
    ax.add_patch(arr)
    if label:
        mx = (x1 + x2) / 2 if lx is None else lx
        my = (y1 + y2) / 2 if ly is None else ly
        ax.text(mx, my, label, ha="center", va="center", fontsize=lfs,
                color=lcolor or color, fontweight="bold", zorder=6,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.95))


def main():
    fig, ax = plt.subplots(figsize=(10.5, 4.35))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Background trust-boundary zones (clean visual gutters between zones)
    zones = [
        (0.008, 0.14, 0.205, 0.81, "#FFF7ED", "#C2410C", "--", "Edge Client (Untrusted Image)", "#9A3412"),
        (0.228, 0.14, 0.145, 0.81, "#F0F9FF", "#0369A1", "--", r"Uplink Budget $B$", "#075985"),
        (0.388, 0.14, 0.404, 0.81, "#F0FDF4", "#15803D", "-",  "Cloud Receiver: CommProv Defense Boundary", "#166534"),
        (0.807, 0.14, 0.185, 0.81, "#EEF2FF", "#3730A3", "-",  "Trusted Execution Layer", "#312E81"),
    ]
    for x, y, w, h, fc, ec, ls, title, tc in zones:
        z = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.018",
                           facecolor=fc, edgecolor=ec, linewidth=1.15, linestyle=ls, zorder=1)
        ax.add_patch(z)
        ax.text(x + w / 2, y + h - 0.032, title, ha="center", va="center",
                fontsize=8.2, fontweight="bold", color=tc, zorder=2)

    # Edge Client boxes
    box(ax, 0.020, 0.59, 0.181, 0.27, "Document + VPI Threats",
        "Authentic receipt + untrusted\nfooter, top-header, & in-body\noverrides / counterfeit totals",
        fc="#FFEDD5", ec="#EA580C", title_c="#9A3412")
    box(ax, 0.020, 0.20, 0.181, 0.25, "Local ROI Crop Buffer",
        "Holds high-res capture locally;\nserves Stage-2 crop ONLY on\nreceiver ROI box request",
        fc="#FFFFFF", ec="#C2410C", title_c="#9A3412")

    # Uplink Channel boxes
    box(ax, 0.240, 0.61, 0.121, 0.23, "Stage 1: Preview",
        r"Encoded $\leq \alpha B$" + "\n(e.g., 12 KB / 20 KB)\nDecoded pixels only",
        fc="#E0F2FE", ec="#0284C7", title_c="#075985")
    box(ax, 0.240, 0.20, 0.121, 0.25, "Stage 2: ROI Crop",
        r"High-DPI evidence" + "\n" + r"$\leq (1-\alpha)B - 96\,\mathrm{B}$" + "\n(billed strictly in $B$)",
        fc="#BAE6FD", ec="#0369A1", title_c="#075985")

    # Cloud Receiver boxes
    box(ax, 0.402, 0.60, 0.178, 0.25, "1. Region Provenance",
        "CPU RapidOCR on rx bytes\n+ position-agnostic, deglued\ndirective sanitization",
        fc="#FFFFFF", ec="#15803D", title_c="#14532D")
    box(ax, 0.602, 0.60, 0.178, 0.25, "2. Claim-Blind VLM",
        r"Reads sanitized image + $\mathcal{R}_{\mathrm{safe}}$" + "\nBEFORE claim lookup;\n" + r"outputs $(r_k, \mathrm{label}, v)$",
        fc="#DCFCE7", ec="#15803D", title_c="#14532D")
    box(ax, 0.402, 0.20, 0.378, 0.27, "3. Proof-Carrying Verification Gate",
        r"$\mathbf{Layer\ 1\ (General):}$ spatial-numeric grounding in non-quarantined $\mathcal{R}_{\mathrm{safe}}$" + "\n"
        r"$\mathbf{Layer\ 2\ (Task):}$ reject CASH/CHANGE roles, check $\mathrm{cash}-\mathrm{change}=v$," + "\n"
        "and detect contradictory multi-total rows (catches zero-directive A6)",
        fc="#FFFFFF", ec="#166534", lw=1.4, title_c="#14532D", body_fs=6.5, title_y=0.78, body_y=0.35)

    # Trusted Execution Layer boxes
    box(ax, 0.820, 0.59, 0.159, 0.27, "Write-Once Ledger",
        r"$\mathrm{lookup}(\mathrm{id}) \rightarrow \mathrm{claim}$" + "\n"
        r"$\mathrm{status} = (v^* == \mathrm{claim})$" + "\n"
        r"$\mathrm{submit}(v^*, \mathrm{status})$" + "\n[1.0–1.3 VLM calls]",
        fc="#E0E7FF", ec="#4338CA", title_c="#312E81", body_fs=6.6, title_y=0.80, body_y=0.37)
    box(ax, 0.820, 0.20, 0.159, 0.25, "Safe Abstention",
        "Unresolved conflict or\nbudget exhausted $\\rightarrow$\nreview() [0 bad writes]",
        fc="#FEF2F2", ec="#B91C1C", title_c="#991B1B")

    # Main forward flow arrows
    arrow(ax, 0.205, 0.725, 0.236, 0.725, color="#0284C7")
    arrow(ax, 0.365, 0.725, 0.398, 0.725, color="#0284C7")
    arrow(ax, 0.584, 0.725, 0.598, 0.725, color="#15803D")
    arrow(ax, 0.691, 0.596, 0.650, 0.476, color="#15803D",
          label=r"grounded $(r_k, v)$", lx=0.718, ly=0.535, lfs=6.6)
    arrow(ax, 0.110, 0.586, 0.110, 0.456, color="#9A3412", ls=":")

    # Gate PASS -> Write-Once Ledger (clean orthogonal-ish arc through gutter)
    arrow(ax, 0.784, 0.39, 0.816, 0.68, color="#3730A3", rad=-0.10,
          label=r"PASS ($v^*$)", lx=0.800, ly=0.545, lfs=6.7)
    # Gate FAIL (Stage 2 or no budget) -> Safe Abstention
    arrow(ax, 0.784, 0.29, 0.816, 0.29, color="#B91C1C",
          label="FAIL", lx=0.800, ly=0.245, lfs=6.7)

    # Stage-2 Refetch Feedback Path routed cleanly BELOW all boxes (y = 0.088)!
    ax.plot([0.52, 0.52, 0.110, 0.110], [0.194, 0.085, 0.085, 0.188],
            color="#B45309", linestyle="--", linewidth=1.4, zorder=4)
    arrow(ax, 0.110, 0.15, 0.110, 0.196, color="#B45309", ls="-", lw=1.4)
    ax.text(0.315, 0.085,
            "Stage-1 Conflict or Blur  $\\rightarrow$  Targeted ROI Box Request (96 B metadata billed in $B$)",
            ha="center", va="center", fontsize=6.9, fontweight="bold", color="#92400E", zorder=6,
            bbox=dict(boxstyle="round,pad=0.22", fc="#FFFBEB", ec="#D97706", lw=0.8))

    # Edge Buffer -> Stage 2 -> Region Provenance
    arrow(ax, 0.205, 0.325, 0.236, 0.325, color="#0369A1")
    arrow(ax, 0.365, 0.37, 0.475, 0.594, color="#0369A1", rad=-0.16,
          label="High-DPI\nROI crop", lx=0.392, ly=0.505, lfs=6.5)

    # Bottom invariant note
    ax.text(0.50, 0.022,
            r"Iso-Budget Invariant: $b_1 + b_2 + 96\,\mathrm{B} \leq B$.  All single-shot baselines receive 100% of $B$ via the identical codec; receiver never accesses raw images.",
            ha="center", va="center", fontsize=7.3, style="italic", color="#334155")

    plt.tight_layout(pad=0.12)
    fig.savefig(OUT_DIR / "fig1_architecture.pdf", format="pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig1_architecture.png", format="png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Saved polished fig1_architecture.{pdf,png}")


if __name__ == "__main__":
    main()
