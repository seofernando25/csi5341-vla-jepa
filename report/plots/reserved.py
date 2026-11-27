"""Reserved-500 headline figure: peak memory against the paired success difference.

Every selected cell with a 500-episode reserved result: the reference, the two language-precision
cells, the packed-NF4 graph cell and the search winners from all three memory searches and the
speed search. The x axis is peak allocated GPU memory: the benchmark phase for recipe cells, and
the evaluator's resident-plus-peak measure for solution cells. The y axis is the task-stratified
paired difference against the reference, so it is a difference, not a success rate, and the
interval is the bootstrap 95 % interval of that difference.

Cell IDs are prefixed with the study key when the same local ID occurs across studies
(e.g. ``v4/iter_000-b0-a3`` vs the v1 ``iter_000-b0-a3``).
"""

import math

import matplotlib.pyplot as plt

from report.plots.style import COL, COLORS, INK_2, MUTED, OUT, style_axes, tint

MARGIN_PP = -5.0  # margin, `decision_rules.reserved_gate` of the frozen plan
# (lookup_key, label, group); lookup_key is ``<cell_id>`` for v1/v2 and ``<study>/<cell_id>``
# for v3 and v4 to avoid collisions between studies that reuse local cell IDs.
CELLS = [
    ("B16", "Reference", "reference"),
    ("precision-lang-int8", "INT8 decoder", "precision"),
    ("precision-lang-nf4", "NF4 decoder", "precision"),
    ("ladder-nf4-graph-1step-packed", "NF4 packed + graph", "precision"),
    # First memory search (program-v1)
    ("iter_000-b0-a3", "First search, cycle 1", "search-mem"),
    ("iter_001-b1-a3", "First search, cycle 2", "search-mem"),
    # Second memory search (program-v2)
    ("iter_001-b2-a1", "Second search, cycle 2", "search-mem"),
    ("iter_002-b2-a2", "Second search, cycle 3", "search-mem"),
    # Third memory search (program-v3) — prefixed to avoid clash with v2 iter_002-b2-a2
    ("v3/iter_000-b2-a2", "Third search, cycle 1", "search-mem"),
    ("v3/iter_001-b2-a3", "Third search, cycle 2", "search-mem"),
    ("v3/iter_002-b2-a2", "Third search, cycle 3", "search-mem"),
    # Speed search (program-v4) — prefixed to avoid clash with v1 iter_000-b0-a3
    ("v4/iter_000-b0-a3", "Speed, 4 steps", "search-spd"),
    ("v4/iter_001-b0-a2", "Speed, 2 steps", "search-spd"),
    ("v4/iter_001-b1-a0", "Speed, 1 step", "search-spd"),
]
# One hue per group; the marker shape repeats the grouping for greyscale and colour-blind readers.
GROUPS = {
    "reference": ("s", COLORS["B16"]),
    "precision": ("o", COLORS["language"]),
    "search-mem": ("D", COLORS["C1"]),
    "search-spd": ("^", COLORS["C2"]),
}
FAN_DX_GB = 0.28  # label column of the search fan, just right of the search cluster
FAN_TEXT_GB = 0.05  # gap between a leader's end and its label
FAN_GAP_PP = 0.70  # clearance above the fan's top label and below its bottom label
FAN_LINE_PP = 1.15  # label line spacing of the fan, percentage points


def _summary_cells(n: dict) -> dict:
    """Reserved-summary entries keyed by cell id."""
    return {entry["cell"]: entry for entry in (n.get("reserved_summary") or {}).get("cells") or []}


def _solution_cells(n: dict) -> dict:
    """Dream-RSI solution cells keyed by lookup key (plain cell_id for v1/v2, study/cell for v3/v4).

    v1 and v2 use bare cell IDs; v3 and v4 are prefixed with their study short name to avoid
    collisions across studies that share local cell IDs.
    """
    found = {}
    for key in ("dream_rsi_reserved", "dream_rsi_v2_reserved"):
        for entry in (n.get(key) or {}).get("cells") or []:
            found[entry["cell"]] = entry
    for prefix, key in (("v3", "dream_rsi_v3_reserved"), ("v4", "dream_rsi_v4_reserved")):
        for entry in (n.get(key) or {}).get("cells") or []:
            found[f"{prefix}/{entry['cell']}"] = entry
    return found


def paired(n: dict, cell: str) -> tuple | None:
    """Paired difference against the reference in pp, with its 95 % interval."""
    if cell == "B16":
        values = (n["rows"].get(cell) or {}).get("final_paired_pp")
        return (values[0], values[1:3]) if values else None
    entry = _summary_cells(n).get(cell) or {}
    if entry.get("paired_vs_B16"):
        pair = entry["paired_vs_B16"]
        return pair["difference_pp"], pair["ci95_pp"]
    solution = _solution_cells(n).get(cell) or {}
    if solution.get("difference_pp") is not None:
        return solution["difference_pp"], solution["ci95_pp"]
    return None


def memory_gb(n: dict, cell: str) -> float | None:
    """Peak allocated GPU memory of the cell's weights, in GB."""
    row = n["rows"].get(cell)
    if row is not None:
        return row.get("benchmark_peak_allocated_gb")
    return (_solution_cells(n).get(cell) or {}).get("resident_gb")


def plotted_rows(n: dict) -> list[dict] | None:
    """One row per plotted cell; None until every cell has a 500-episode reserved result."""
    rows = []
    for cell, label, group in CELLS:
        memory, pair = memory_gb(n, cell), paired(n, cell)
        if memory is None or pair is None:
            return None
        rows.append(
            {
                "cell": cell,
                "label": label,
                "group": group,
                "memory_gb": memory,
                "difference_pp": pair[0],
                "ci95_pp": list(pair[1]),
            }
        )
    return rows


def annotate_cells(ax: plt.Axes, rows: list[dict]) -> None:
    """Direct labels: precision cells above their interval, search winners in per-group fans.

    Memory-search winners cluster near 1 GB resident; they stack in a column just right of that
    cluster. Speed-search winners cluster near the reference at 5–6 GB; they are labelled below
    the zero line to avoid crowding the reference label.
    """
    mem_search = sorted(
        (row for row in rows if row["group"] == "search-mem"), key=lambda row: -row["memory_gb"]
    )
    spd_search = sorted(
        (row for row in rows if row["group"] == "search-spd"), key=lambda row: row["memory_gb"]
    )
    others = [row for row in rows if row["group"] not in ("search-mem", "search-spd")]

    leader = {
        "arrowstyle": "-",
        "lw": 0.4,
        "color": tint(INK_2, 0.45),
        "shrinkA": 1.5,
        "shrinkB": 2.5,
    }

    if mem_search:
        column = max(row["memory_gb"] for row in mem_search) + FAN_DX_GB
        right = [row for row in others if row["memory_gb"] > column]
        nearest = min(right, key=lambda row: row["memory_gb"]) if right else None
        top = min(0.0, nearest["ci95_pp"][0] if nearest else 0.0) - FAN_GAP_PP
        floor = MARGIN_PP + FAN_GAP_PP
        step = min(FAN_LINE_PP, (top - floor) / max(len(mem_search) - 1, 1))
        for index, row in enumerate(mem_search):
            ax.annotate(
                "",
                (row["memory_gb"], row["difference_pp"]),
                xytext=(column, top - index * step),
                textcoords="data",
                arrowprops=dict(leader, shrinkA=0.0),
                annotation_clip=False,
            )
            ax.text(
                column + FAN_TEXT_GB,
                top - index * step,
                row["label"],
                ha="left",
                va="center",
                fontsize=6.5,
                color=COLORS["C1"],
            )

    if spd_search:
        # Speed winners cluster near the reference at 5–6 GB; labels go left of the cluster
        # to avoid crowding the reference label (which is to the left of reference at 5.6 GB).
        spd_col = min(row["memory_gb"] for row in spd_search) - FAN_DX_GB * 1.5
        base_y = min(row["difference_pp"] for row in spd_search) - FAN_GAP_PP
        for index, row in enumerate(spd_search):
            y_label = base_y - index * FAN_LINE_PP
            ax.annotate(
                "",
                (row["memory_gb"], row["difference_pp"]),
                xytext=(spd_col, y_label),
                textcoords="data",
                arrowprops=dict(leader, shrinkA=0.0),
                annotation_clip=False,
            )
            ax.text(
                spd_col - FAN_TEXT_GB,
                y_label,
                row["label"],
                ha="right",
                va="center",
                fontsize=6.5,
                color=COLORS["C2"],
            )

    for row in others:
        color = GROUPS[row["group"]][1]
        if row["group"] == "reference":
            ax.annotate(
                row["label"],
                (row["memory_gb"], row["difference_pp"]),
                xytext=(-5.0, 1.5),
                textcoords="offset points",
                ha="right",
                va="bottom",
                fontsize=6.5,
                color=color,
                annotation_clip=False,
            )
            continue
        ax.annotate(
            row["label"],
            (row["memory_gb"], row["ci95_pp"][1]),
            xytext=(0.0, 4.0),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=6.5,
            color=color,
            annotation_clip=False,
        )


def fig_reserved(n: dict) -> dict | None:
    """Reserved success against peak memory, one point per cell; None while a cell is missing."""
    rows = plotted_rows(n)
    if rows is None:
        return None

    fig, ax = plt.subplots(figsize=(COL, 2.8))
    fig.subplots_adjust(left=0.135, right=0.985, top=0.965, bottom=0.135)
    low = min(row["ci95_pp"][0] for row in rows)
    high = max(row["ci95_pp"][1] for row in rows)
    xlim = (0.0, float(math.ceil(max(row["memory_gb"] for row in rows))))
    ylim = (min(low, MARGIN_PP) - 1.0, high + 1.4)
    ax.set(xlim=xlim, ylim=ylim)

    ax.axhline(0.0, color=INK_2, lw=0.7, zorder=1)
    ax.axhline(MARGIN_PP, color=MUTED, lw=0.75, ls=(0, (3, 2)), zorder=1)
    ax.text(
        xlim[1] - 0.06,
        MARGIN_PP + 0.12,
        "$-5$ pp margin",
        ha="right",
        va="bottom",
        fontsize=6.2,
        color=MUTED,
    )
    for row in rows:
        marker, color = GROUPS[row["group"]]
        ax.errorbar(
            row["memory_gb"],
            row["difference_pp"],
            yerr=[
                [row["difference_pp"] - row["ci95_pp"][0]],
                [row["ci95_pp"][1] - row["difference_pp"]],
            ],
            color=color,
            marker=marker,
            ms=3.4,
            mfc=color,
            mec="white",
            mew=0.7,
            elinewidth=0.8,
            capsize=0,
            zorder=3,
        )
    annotate_cells(ax, rows)
    style_axes(
        ax,
        ylabel="Paired difference vs reference (pp)",
        xlabel="Peak allocated GPU memory (GB)",
        yticks=list(range(int(ylim[0]), int(ylim[1]) + 1, 2)),
    )

    fig.savefig(OUT / "reserved.pdf")
    plt.close(fig)
    return {
        "status": "ok",
        "memory": "peak allocated GPU memory (GB)",
        "margin_pp": MARGIN_PP,
        "cells": [
            {
                "cell": row["cell"],
                "label": row["label"],
                "memory_gb": row["memory_gb"],
                "difference_pp": row["difference_pp"],
                "ci95_pp": row["ci95_pp"],
            }
            for row in rows
        ],
    }
