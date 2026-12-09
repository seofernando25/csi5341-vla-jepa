"""Reserved-500 forest plot: paired success difference of every selected policy, with its gain.

One row per selected policy with a 500-episode reserved result, grouped as precision recipes, the
three memory searches and the speed search. The point is the task-stratified paired difference
against the bfloat16 reference in percentage points; the bar is its bootstrap 95 % interval. The
right-hand column states what the policy bought: peak allocated memory removed for recipes,
resident memory removed (fixed evaluator) for memory-search winners, or idle-GPU speedup.

Cell IDs are prefixed with the study key when the same local ID occurs across studies
(e.g. ``v4/iter_000-b0-a3`` vs the v1 ``iter_000-b0-a3``).
"""

import json

import matplotlib.pyplot as plt

from evaluation.common import ROOT
from report.plots.style import COL, COLORS, INK, INK_2, MUTED, OUT, text_ink

MARGIN_PP = -5.0  # margin, `decision_rules.reserved_gate` of the frozen plan
TIMING = ROOT / "studies" / "program-v4" / "timing.json"
# (lookup_key, label, group); lookup_key is ``<cell_id>`` for v1/v2 and ``<study>/<cell_id>``
# for v3 and v4 to avoid collisions between studies that reuse local cell IDs.
CELLS = [
    ("precision-lang-int8", "INT8 decoder", "precision"),
    ("precision-lang-nf4", "NF4 decoder", "precision"),
    ("ladder-nf4-graph-1step-packed", "NF4 + graph, 1 step", "precision"),
    ("iter_000-b0-a3", "First, cycle 1", "search-mem"),
    ("iter_001-b1-a3", "First, cycle 2", "search-mem"),
    ("iter_001-b2-a1", "Second, cycle 2", "search-mem"),
    ("iter_002-b2-a2", "Second, cycle 3", "search-mem"),
    ("v3/iter_000-b2-a2", "Third, cycle 1", "search-mem"),
    ("v3/iter_001-b2-a3", "Third, cycle 2", "search-mem"),
    ("v3/iter_002-b2-a2", "Third, cycle 3", "search-mem"),
    ("v4/iter_000-b0-a3", "4 flow steps", "search-spd"),
    ("v4/iter_001-b0-a2", "2 flow steps", "search-spd"),
    ("v4/iter_001-b1-a0", "1 flow step", "search-spd"),
]
# Group header, colour and gain heading; the marker repeats the grouping for greyscale readers.
GROUPS = {
    "precision": ("Precision recipes", COLORS["language"], "o"),
    "search-mem": ("Memory searches", COLORS["C1"], "D"),
    "search-spd": ("Speed search", COLORS["C2"], "^"),
}


def _summary_cells(n: dict) -> dict:
    """Reserved-summary entries keyed by cell id."""
    return {entry["cell"]: entry for entry in (n.get("reserved_summary") or {}).get("cells") or []}


def _solution_cells(n: dict) -> dict:
    """Dream-RSI solution cells keyed by lookup key (plain cell_id for v1/v2, study/cell for v3/v4)."""
    found = {}
    for key in ("dream_rsi_reserved", "dream_rsi_v2_reserved"):
        for entry in (n.get(key) or {}).get("cells") or []:
            found[entry["cell"]] = entry
    for prefix, key in (("v3", "dream_rsi_v3_reserved"), ("v4", "dream_rsi_v4_reserved")):
        for entry in (n.get(key) or {}).get("cells") or []:
            found[f"{prefix}/{entry['cell']}"] = entry
    return found


def _speedups() -> dict:
    """Idle-GPU speedup against the reference, keyed ``v4/<cell_id>``; empty without timing."""
    if not TIMING.is_file():
        return {}
    entries = json.loads(TIMING.read_text()).get("entries") or {}
    return {f"v4/{cell}": entry["speedup"] for cell, entry in entries.items() if "speedup" in entry}


def plotted_rows(n: dict) -> list[dict] | None:
    """One row per selected cell; None until every cell has a reserved result and a gain."""
    summary, solutions, speedups = _summary_cells(n), _solution_cells(n), _speedups()
    rows = []
    for cell, label, group in CELLS:
        entry, solution = summary.get(cell) or {}, solutions.get(cell) or {}
        pair = entry.get("paired_vs_B16") or solution
        if pair.get("difference_pp") is None:
            return None
        if group == "search-spd":
            gain = speedups.get(cell)
            text = gain and f"{gain:.1f}× faster"
        elif group == "precision":
            peak = (n["rows"].get(cell) or {}).get("benchmark_peak_allocated_gb")
            gain = peak and 1.0 - peak / n["rows"]["B16"]["benchmark_peak_allocated_gb"]
            text = gain and f"\u2212{gain * 100:.0f} % peak"
        else:
            gain = solution.get("size_reduction")
            text = gain and f"\u2212{gain * 100:.0f} % resident"
        if not gain:
            return None
        rows.append(
            {
                "cell": cell,
                "label": label,
                "group": group,
                "difference_pp": pair["difference_pp"],
                "ci95_pp": list(pair["ci95_pp"]),
                "gain": gain,
                "gain_text": text,
            }
        )
    return rows


def fig_reserved(n: dict) -> dict | None:
    """Forest plot of reserved paired differences; None while a cell is missing."""
    rows = plotted_rows(n)
    if rows is None:
        return None

    # Lay rows top to bottom with a header line before each group.
    layout, y = [], 0.0
    for group in GROUPS:
        layout.append(("header", group, y))
        y -= 1.0
        for row in (r for r in rows if r["group"] == group):
            layout.append(("row", row, y))
            y -= 1.0
        y -= 0.35

    fig, ax = plt.subplots(figsize=(COL, 2.95))
    fig.subplots_adjust(left=0.30, right=0.74, top=0.985, bottom=0.13)
    xlim = (-6.0, 5.0)
    ax.set(xlim=xlim, ylim=(y + 0.55, 0.6))
    ax.axvline(0.0, color=INK_2, lw=0.7, zorder=1)
    ax.axvline(MARGIN_PP, color=MUTED, lw=0.75, ls=(0, (3, 2)), zorder=1)
    ax.text(
        MARGIN_PP + 0.15,
        0.0,
        "\u22125 pp margin",
        fontsize=6.2,
        color=MUTED,
        ha="left",
        va="center",
    )
    label_x = -0.02  # axes fraction, left of the plot
    gain_x = 1.03  # axes fraction, right of the plot

    for kind, item, ypos in layout:
        if kind == "header":
            name, color, _ = GROUPS[item]
            ax.text(
                label_x - 0.66,
                ypos,
                name,
                transform=ax.get_yaxis_transform(),
                fontsize=6.6,
                fontweight="bold",
                color=text_ink(color),
                va="center",
                ha="left",
            )
            continue
        _, color, marker = GROUPS[item["group"]]
        low, high = item["ci95_pp"]
        ax.plot([low, high], [ypos, ypos], color=color, lw=1.1, solid_capstyle="butt", zorder=2)
        ax.plot(
            item["difference_pp"],
            ypos,
            marker=marker,
            ms=3.6,
            color=color,
            mec="white",
            mew=0.6,
            zorder=3,
        )
        ax.text(
            label_x,
            ypos,
            item["label"],
            transform=ax.get_yaxis_transform(),
            fontsize=6.6,
            color=INK,
            va="center",
            ha="right",
        )
        ax.text(
            gain_x,
            ypos,
            item["gain_text"],
            transform=ax.get_yaxis_transform(),
            fontsize=6.6,
            color=INK_2,
            va="center",
            ha="left",
        )

    ax.set_yticks([])
    ax.set_xticks([-5, -2.5, 0, 2.5, 5])
    ax.set_xticklabels(["−5", "", "0", "", "+5"])
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("Change in reserved success vs. original (pp)")
    fig.savefig(OUT / "reserved.pdf")
    plt.close(fig)
    return {
        "status": "ok",
        "margin_pp": MARGIN_PP,
        "cells": [
            {key: row[key] for key in ("cell", "label", "difference_pp", "ci95_pp", "gain")}
            for row in rows
        ],
    }
