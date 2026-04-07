"""
charts.py
---------
Generates the dual-chart PNG saved to static/risk.png.
Kept separate from app.py to keep concerns isolated.
"""

import os
import matplotlib
matplotlib.use("Agg")           # non-interactive backend — safe for Flask
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
CHART_PATH = os.path.join(STATIC_DIR, "risk.png")

# Colour palette keyed by risk level
PALETTE = {
    "Low":    {"main": "#22c55e", "bg": "#052e16"},
    "Medium": {"main": "#f59e0b", "bg": "#1c1005"},
    "High":   {"main": "#ef4444", "bg": "#1c0505"},
}

BG_PAGE  = "#0a0f1e"
TEXT_CLR = "#e2e8f0"


def generate_risk_chart(risk_pct: float, risk_level: str) -> str:
    """
    Create and save the dual-chart PNG.

    Parameters
    ----------
    risk_pct   : float  — disease probability 0–100
    risk_level : str    — "Low" | "Medium" | "High"

    Returns
    -------
    str — absolute path to the saved PNG
    """
    os.makedirs(STATIC_DIR, exist_ok=True)

    colour = PALETTE.get(risk_level, PALETTE["Medium"])["main"]
    safe_pct = 100 - risk_pct

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor(BG_PAGE)

    # ── Left: Donut chart ────────────────────────────────────────────────────
    ax1.set_facecolor(BG_PAGE)
    sizes  = [risk_pct, safe_pct]
    colors = [colour, "#1e293b"]
    wedges, _ = ax1.pie(
        sizes,
        colors=colors,
        startangle=90,
        wedgeprops={"width": 0.55, "edgecolor": BG_PAGE, "linewidth": 2},
    )

    # Centre annotation
    ax1.text(0, 0.08, f"{risk_pct:.1f}%",
             ha="center", va="center", fontsize=28, fontweight="bold",
             color=colour, fontfamily="DejaVu Sans")
    ax1.text(0, -0.22, "Risk Score",
             ha="center", va="center", fontsize=11,
             color=TEXT_CLR, fontfamily="DejaVu Sans")

    ax1.set_title("Overall Risk", color=TEXT_CLR, fontsize=13,
                  fontweight="bold", pad=14)

    legend_handles = [
        mpatches.Patch(color=colour,   label=f"Disease Risk  {risk_pct:.1f}%"),
        mpatches.Patch(color="#1e293b", label=f"Safe Zone     {safe_pct:.1f}%"),
    ]
    ax1.legend(handles=legend_handles, loc="lower center", frameon=False,
               labelcolor=TEXT_CLR, fontsize=9, bbox_to_anchor=(0.5, -0.08))

    # ── Right: Bar chart ─────────────────────────────────────────────────────
    ax2.set_facecolor(BG_PAGE)
    categories = ["No Disease", "Disease"]
    values     = [safe_pct, risk_pct]
    bar_colors = ["#22c55e", colour]

    bars = ax2.bar(categories, values, color=bar_colors,
                   width=0.45, edgecolor=BG_PAGE, linewidth=1.5)

    for bar, val in zip(bars, values):
        ax2.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 1.5,
                 f"{val:.1f}%",
                 ha="center", va="bottom", fontsize=12,
                 fontweight="bold", color=TEXT_CLR)

    ax2.set_ylim(0, 115)
    ax2.set_title("Probability Breakdown", color=TEXT_CLR,
                  fontsize=13, fontweight="bold", pad=14)
    ax2.set_ylabel("Probability (%)", color=TEXT_CLR, fontsize=10)
    ax2.tick_params(colors=TEXT_CLR)
    ax2.spines[:].set_color("#334155")
    ax2.yaxis.grid(True, color="#1e293b", linewidth=0.8)
    ax2.set_axisbelow(True)

    for spine in ax2.spines.values():
        spine.set_edgecolor("#334155")

    plt.tight_layout(pad=2.5)
    fig.savefig(CHART_PATH, dpi=150, bbox_inches="tight",
                facecolor=BG_PAGE, edgecolor="none")
    plt.close(fig)

    return CHART_PATH
