"""Scratch narration for the animatic: one WAV per beat from script.md, plus timings.

Uses macOS `say`. Writes voice/scratch/beat-NN.wav and voice/scratch/beats.json.
Run: python3 video/tools/scratch_voice.py
"""

import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "voice" / "scratch"
VOICE, WPM = "Daniel", 140  # slower than real speech; approximates the final pacing


def beats(script: str) -> list[tuple[str, str]]:
    """Return (title, spoken text) per '## N · Title' section, skipping [SHOT] lines."""
    parts = re.split(r"^## \d+ · (.+)$", script, flags=re.M)[1:]
    pairs = zip(parts[0::2], parts[1::2], strict=True)
    return [
        (title.strip(), " [[slnc 600]] ".join(ln for ln in body.splitlines() if ln and not ln.startswith("[")))
        for title, body in pairs
    ]


def duration(wav: Path) -> float:
    probe = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(wav)]
    return float(subprocess.check_output(probe))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    timeline, t = [], 0.0
    for i, (title, text) in enumerate(beats((ROOT / "script.md").read_text()), start=1):
        aiff, wav = OUT / f"beat-{i:02d}.aiff", OUT / f"beat-{i:02d}.wav"
        subprocess.run(["say", "-v", VOICE, "-r", str(WPM), "-o", str(aiff), text], check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(aiff), "-ar", "48000", str(wav)], check=True)
        aiff.unlink()
        d = duration(wav)
        timeline.append({"beat": i, "title": title, "start": round(t, 2), "duration": round(d, 2), "wav": wav.name})
        t += d
    (OUT / "beats.json").write_text(json.dumps(timeline, indent=2))
    for b in timeline:
        print(f"{b['beat']:2d} {b['start']:7.2f} {b['duration']:6.2f}  {b['title']}")
    print(f"total {t:.1f} s")


if __name__ == "__main__":
    main()
