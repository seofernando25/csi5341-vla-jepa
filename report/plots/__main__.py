"""Build all report figures and data/numbers.json from committed study evidence.

Usage: python -m report.plots   (repository root; CPU only, no model loading)
Every number quoted in report/main.tex is written to report/data/numbers.json.
A figure whose clean-room evidence is absent is skipped, named on stdout, and recorded under
`figures`; no number from a skipped figure reaches numbers.json.
"""

import argparse
import json

from report.plots.cycles import dream_rsi_cycles
from report.plots.data import (
    DATA,
    STUDY,
    collect,
    memory_ceiling,
    parameter_census,
    plan,
    policy_dev,
    recovery_dev,
    reserved_summary,
    solution_reserved,
)
from report.plots.divergence import divergence_record, fig_divergence
from report.plots.failure import failure_record, fig_failure
from report.plots.precision import fig_precision
from report.plots.reserved import fig_reserved
from report.plots.results import fig_ladder
from report.plots.style import OUT
from report.plots.timeline import fig_latency_timeline, fig_size_timeline


def build(name, builder, *args) -> str:
    """Run one figure builder; report a skip by name instead of failing the whole build."""
    result = builder(*args)
    if result is None:
        print(f"skip {name}: evidence absent")
        return "skipped: evidence absent"
    return "ok"


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    if not (STUDY / "measurements").is_dir():
        print("No clean-room measurements yet; report figures were not rebuilt.")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    n = collect()
    census = parameter_census()
    n["census"] = census
    n["plan"] = plan()
    b16 = n["rows"].get("B16") or {}
    if "benchmark_peak_allocated_gb" in b16:
        n["memory_ceiling"] = memory_ceiling(census, b16["benchmark_peak_allocated_gb"])
    n["figures"] = {
        "precision": build("precision", fig_precision, n),
        "ladder": build("ladder", fig_ladder, n),
    }
    record = divergence_record(STUDY)
    (STUDY / "divergence.json").write_text(json.dumps(record, indent=2, default=float) + "\n")
    n["divergence"] = {
        "study": record["study"],
        "counts": record["counts"],
        "phases": record["phases"],
    }
    n["figures"]["divergence"] = build("divergence", fig_divergence, record)
    n["dream_rsi"] = dream_rsi_cycles()
    n["dream_rsi_v2"] = dream_rsi_cycles(STUDY.parent / "program-v2")
    n["dream_rsi_v3"] = dream_rsi_cycles(STUDY.parent / "program-v3")
    n["failure"] = failure_record(STUDY)
    n["figures"]["failure"] = build("failure", fig_failure, n["failure"])
    n["reserved_summary"] = reserved_summary()
    n["dream_rsi_reserved"] = solution_reserved()
    n["dream_rsi_v2_reserved"] = solution_reserved(STUDY.parent / "program-v2")
    n["dream_rsi_v3_reserved"] = solution_reserved(STUDY.parent / "program-v3")
    n["dream_rsi_v4_reserved"] = solution_reserved(STUDY.parent / "program-v4")
    reserved = fig_reserved(n)
    if reserved is None:
        print("skip reserved: evidence absent")
    else:
        n["reserved_figure"] = reserved
    n["figures"]["reserved"] = "skipped: evidence absent" if reserved is None else "ok"
    for key, name, figure in (
        ("size_timeline", "size-timeline", fig_size_timeline(n)),
        (
            "latency_timeline",
            "latency-timeline",
            fig_latency_timeline(n, STUDY.parent / "program-v4" / "nodes.json"),
        ),
    ):
        if figure is None:
            print(f"skip {name}: evidence absent")
        else:
            n[key] = figure
        n["figures"][name] = "skipped: evidence absent" if figure is None else "ok"
    n["recovery_dev"] = recovery_dev()
    n["policy_dev_v1"] = policy_dev(STUDY)
    n["policy_dev_v2"] = policy_dev(STUDY.parent / "program-v2")
    (DATA / "numbers.json").write_text(json.dumps(n, indent=2, default=float) + "\n")
    print(f"Wrote {len(list(OUT.glob('*.pdf')))} figures and {DATA / 'numbers.json'}")


if __name__ == "__main__":
    main()
