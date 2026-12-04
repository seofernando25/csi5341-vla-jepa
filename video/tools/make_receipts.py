"""Typeset every receipt texture. Run: blender -b -P tools/make_receipts.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kit.receipts import RECEIPTS, bake  # noqa: E402

for name, rows in RECEIPTS.items():
    print(f"RECEIPT {name} height {bake(name, rows):.2f}")

from kit import cards  # noqa: E402

for n in range(1, 8):
    cards.bake(n)
cards.bake_back()
print("CARDS done")
