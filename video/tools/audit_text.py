#!/usr/bin/env python3
"""Static typography & scene-framing audit for video/site/js/.

Catches common projector-legibility and clipping issues before rendering:
1. Upright/flat labels placed at or below the y=0.006 cutting mat surface.
2. Unicode minus '−' in stencil/mono labels (can render as '_' in condensed fonts).
3. Compact calloutCards that may be too small for classroom projection (h < 0.042).
4. Floating non-overlay scene labels that could be upgraded to calloutCard().
"""

from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent / "site" / "js"


def audit() -> int:
    issues: list[str] = []
    notes: list[str] = []
    for path in sorted(list(ROOT.glob("*.js")) + [ROOT.parent / "index.html"]):
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            loc = f"{path.name}:{lineno}"
            # 1. No emojis or middle-dot Unicode (·)
            if "\u00b7" in line:
                issues.append(f"[MIDDOT] {loc}: middle-dot '·' found (use '/' or space)")
            if any(ord(ch) >= 0x1F300 for ch in line):
                issues.append(
                    f"[EMOJI] {loc}: emoji character found (use monochrome SVG or plain text)"
                )
            # 2. Labels positioned at y <= 0.006 (cutting mat top is y=0.006)
            for m in re.finditer(r"label\([^)]*\)\.at\([^,]+,\s*(-?[0-9.]+)\s*,", line):
                y = float(m.group(1))
                if y <= 0.006:
                    notes.append(
                        f"[MAT-Y] {loc}: label y={y} <= 0.006 (verify parent lifts it above cutting mat)"
                    )
            # 3. Unicode minus in label() or calloutCard()
            glyph_call = "label(" in line or "calloutCard(" in line
            if glyph_call and "\u2212" in line and ("stencil" in line or "mono" in line):
                issues.append(
                    f"[GLYPH] {loc}: Unicode minus '−' in stencil/mono text (use ASCII '-')"
                )
            # 4. Keyword-only discipline: calloutCard subtitle should be <= 3 words
            for m in re.finditer(r"calloutCard\([^,]+,\s*'([^']*)'", line):
                sub = m.group(1).strip()
                if sub and len(sub.split()) > 3:
                    issues.append(
                        f"[VERBOSE] {loc}: callout subtitle has {len(sub.split())} words ('{sub}') — keep to keywords"
                    )
            # 3. Very small calloutCard height (< 0.042)
            for m in re.finditer(r"calloutCard\([^)]*h:\s*([0-9.]+)", line):
                h = float(m.group(1))
                if h < 0.042:
                    notes.append(
                        f"[SMALL-CARD] {loc}: calloutCard h={h} (< 0.042 may be tight on a projector)"
                    )
            # 4. Raw label() in scene files (excluding props/workshop/stage/extras definitions)
            if path.name.startswith("scenes_") and "label(" in line:
                notes.append(
                    f"[RAW-LABEL] {loc}: raw label() in scene — consider calloutCard() overlay if key info"
                )
            # 5. Hard 1-frame pop-in check: .visible = ... directly comparing u without a smooth/seg ramp
            if path.name.startswith("scenes_") and re.search(
                r"\.visible\s*=[^;]*\bu\s*[<>]=?", line
            ):
                notes.append(
                    f"[POP-IN] {loc}: hard .visible toggle on raw u — consider easing with smooth(seg(...))"
                )

    print(f"Audited {len(list(ROOT.glob('*.js')))} JS files in {ROOT}")
    if issues:
        print(f"\nISSUES ({len(issues)}):")
        for item in issues:
            print(" ", item)
    else:
        print("\nISSUES: 0")
    if notes:
        print(f"\nNOTES ({len(notes)}):")
        for item in notes:
            print(" ", item)
    return 1 if issues else 0


if __name__ == "__main__":
    sys.exit(audit())
