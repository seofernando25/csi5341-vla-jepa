"""Render storyboard stills inside Blender.

Run: blender -b -P video/tools/render_boards.py -- [--scale 0.5] [board ids...]
Writes video/frames/boards/<id>.png. With no ids, renders every board.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from boards import beats_1_5, beats_6_10  # noqa: E402
from kit import stage  # noqa: E402

BOARDS = {**beats_1_5.BOARDS, **beats_6_10.BOARDS}


def main() -> None:
    args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    scale = 0.5
    if "--scale" in args:
        i = args.index("--scale")
        scale = float(args[i + 1])
        del args[i : i + 2]
    out = ROOT / "frames" / "boards"
    out.mkdir(parents=True, exist_ok=True)
    for board_id in args or sorted(BOARDS):
        BOARDS[board_id]()
        stage.render(out / f"{board_id}.png", scale=scale)
        print(f"BOARD {board_id} done")


main()
