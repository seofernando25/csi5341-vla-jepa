"""Final narration: one Gemini TTS take per beat via OpenRouter, slowed to ~157 wpm.

Reads OPENROUTER_API_KEY from the environment or ~/.hermes/.env (never printed).
Writes voice/final/beat-NN.wav and voice/final/beats.json.
Run: python3 video/tools/final_voice.py [beat numbers...]
"""

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scratch_voice import beats, duration  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "voice" / "final"
URL = "https://openrouter.ai/api/v1/audio/speech"
MODEL, VOICE = "google/gemini-3.8-flash-lite-tts", "Charon"
TARGET_WPM = 157  # the TTS ignores rate prompts, so pace is set afterwards with atempo
STYLE = "Calm, warm documentary narrator. Unhurried, conversational, clear. "


def api_key() -> str:
    if key := os.environ.get("OPENROUTER_API_KEY"):
        return key
    for line in (Path.home() / ".hermes" / ".env").read_text().splitlines():
        name, _, value = line.partition("=")
        if name.strip().removeprefix("export ") == "OPENROUTER_API_KEY":
            return value.strip().strip("'\"")
    raise SystemExit("OPENROUTER_API_KEY not found")


def speak(text: str, key: str, out: Path, tries: int = 4) -> None:
    body = json.dumps({"model": MODEL, "input": text, "voice": VOICE, "response_format": "wav",
                       "instructions": STYLE}).encode()
    for attempt in range(1, tries + 1):
        req = urllib.request.Request(URL, body, {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                data = resp.read()
                declared = int(resp.headers.get("Content-Length") or len(data))
        except OSError as err:
            print(f"  attempt {attempt}: {err}")
            time.sleep(5 * attempt)
            continue
        if data[:4] == b"RIFF" and len(data) == declared and len(data) > 48_000:
            out.write_bytes(data)
            return
        print(f"  attempt {attempt}: bad payload ({len(data)} of {declared} bytes)")
        time.sleep(5 * attempt)
    raise SystemExit(f"TTS failed for {out.name}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    key = api_key()
    redo = {int(a) for a in sys.argv[1:]}
    script = beats((ROOT / "script.md").read_text())
    raws = [OUT / f"raw-{i:02d}.wav" for i in range(1, len(script) + 1)]
    for i, ((title, text), raw) in enumerate(zip(script, raws, strict=True), start=1):
        if raw.exists() and i not in redo:
            continue
        print(f"recording beat {i}: {title}")
        speak(text.replace(" [[slnc 600]] ", "\n\n"), key, raw)

    words = sum(len(text.replace("[[slnc 600]]", "").split()) for _, text in script)
    raw_wpm = words / (sum(duration(r) for r in raws) / 60)
    tempo = min(1.0, TARGET_WPM / raw_wpm)
    print(f"raw {raw_wpm:.0f} wpm -> atempo {tempo:.3f}")

    timeline, t = [], 0.0
    for i, ((title, _), raw) in enumerate(zip(script, raws, strict=True), start=1):
        wav = OUT / f"beat-{i:02d}.wav"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-af", f"atempo={tempo:.4f}",
                        "-ar", "48000", "-ac", "1", str(wav)], check=True)
        d = duration(wav)
        timeline.append({"beat": i, "title": title, "start": round(t, 2), "duration": round(d, 2), "wav": wav.name})
        t += d
    (OUT / "beats.json").write_text(json.dumps(timeline, indent=2))
    for b in timeline:
        print(f"{b['beat']:2d} {b['start']:7.2f} {b['duration']:6.2f}  {b['title']}")
    print(f"total {t:.1f} s at {words / (t / 60):.0f} wpm")


if __name__ == "__main__":
    main()
