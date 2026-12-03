"""Cut storyboard stills to the narration.

Reads voice/final/beats.json (else voice/scratch/) and frames/boards/*.png; writes out/animatic.mp4.
Each still gets a slow push-in animated at 12 fps (stop-motion cadence) in a 24 fps file.
Run: python3 video/tools/animatic.py
"""

import json
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOARDS = ROOT / "frames" / "boards"
VOICE = next(d for d in (ROOT / "voice" / "final", ROOT / "voice" / "scratch") if (d / "beats.json").exists())
OUT = ROOT / "out" / "animatic.mp4"
LEAD, FINAL_HOLD = 0.6, 4.0  # silence before each beat; hold on the last frame

# Boards per beat with their share of the beat's running time.
SHOTS = {
    1: [("01a", 0.45), ("01b", 0.55)],
    2: [("02a", 0.45), ("02b", 0.55)],
    3: [("03a", 0.5), ("03b", 0.5)],
    4: [("04a", 0.6), ("04b", 0.4)],
    5: [("05a", 0.6), ("05b", 0.4)],
    6: [("06a", 0.65), ("06b", 0.35)],
    7: [("07a", 0.4), ("07b", 0.35), ("07c", 0.25)],
    8: [("08a", 0.5), ("08b", 0.5)],
    9: [("09a", 0.6), ("09b", 0.4)],
    10: [("10a", 1.0)],
}


def ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)


def segment(board: str, seconds: float, out: Path) -> None:
    frames = max(2, round(seconds * 12))
    push = (
        f"scale=1920:-1,zoompan=z='1+0.04*on/{frames}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
        f":d={frames}:s=960x540:fps=12,fps=24"
    )
    ffmpeg("-loop", "1", "-i", str(BOARDS / f"{board}.png"), "-vf", push, "-t", f"{seconds:.3f}",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "24", str(out))


def main() -> None:
    beats = json.loads((VOICE / "beats.json").read_text())
    OUT.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        clips, audio = [], []
        for b in beats:
            length = LEAD + b["duration"] + (FINAL_HOLD if b["beat"] == len(beats) else 0)
            for board, share in SHOTS[b["beat"]]:
                clip = tmp / f"{board}.mp4"
                segment(board, length * share, clip)
                clips.append(clip)
            padded = tmp / f"beat-{b['beat']:02d}.wav"
            pad = f"adelay={int(LEAD * 1000)}:all=1,apad=pad_dur={FINAL_HOLD if b['beat'] == len(beats) else 0}"
            ffmpeg("-i", str(VOICE / b["wav"]), "-af", pad, "-ar", "48000", "-ac", "1", str(padded))
            audio.append(padded)
        (tmp / "v.txt").write_text("".join(f"file '{c}'\n" for c in clips))
        (tmp / "a.txt").write_text("".join(f"file '{a}'\n" for a in audio))
        ffmpeg("-f", "concat", "-safe", "0", "-i", str(tmp / "a.txt"), str(tmp / "voice.wav"))
        ffmpeg("-f", "concat", "-safe", "0", "-i", str(tmp / "v.txt"), "-i", str(tmp / "voice.wav"),
               "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest", str(OUT))
    print(OUT)


if __name__ == "__main__":
    main()
