"""Render an animated shot to frames/shots/<name>/NNNN.png and cut it to out/shots/<name>.mp4.

Run: blender -b -P tools/render_shot.py -- tables [--scale 0.5] [--frames 0 60 143]
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shots import tables

SHOTS = {"tables": tables}


def main() -> None:
    args = sys.argv[sys.argv.index("--") + 1 :]
    name, scale, only = args[0], 0.5, None
    if "--scale" in args:
        scale = float(args[args.index("--scale") + 1])
    if "--frames" in args:
        only = [int(a) for a in args[args.index("--frames") + 1 :] if a.isdigit()]
    out = ROOT / "frames" / "shots" / name
    SHOTS[name].render_frames(out, scale=scale, only=only)
    if only is None:
        clip = ROOT / "out" / "shots" / f"{name}.mp4"
        clip.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                "12",
                "-i",
                str(out / "%04d.png"),
                "-vf",
                "fps=24",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(clip),
            ],
            check=True,
        )
        print(f"CLIP {clip}")


main()
