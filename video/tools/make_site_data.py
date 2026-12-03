"""Build site/data/timeline.json (beats, sentences with word timings) and site/audio/*.m4a from voice/final."""
import json, subprocess, pathlib, re
V = pathlib.Path("voice/final"); S = pathlib.Path("site"); MODEL = pathlib.Path.home() / ".cache/whisper/ggml-small-q5_1.bin"
beats = json.loads((V / "beats.json").read_text()); out = []
for b in beats:
    n = f"{b['beat']:02d}"; stem = V / f"w{n}"
    if not stem.with_suffix(".json").exists():
        subprocess.run(["whisper-cli", "-m", str(MODEL), "-f", str(V / f"beat-{n}.wav"), "-ojf", "-of", str(stem), "-l", "en", "-np", "-nt"], check=True, capture_output=True)
    d = json.loads(stem.with_suffix(".json").read_text()); words = []
    for seg in d["transcription"]:
        for t in seg.get("tokens", []):
            tx = t["text"]
            if tx.startswith("[_") or not tx.strip(): continue
            if tx.startswith(" ") or not words: words.append({"w": tx.strip(), "t": t["offsets"]["from"] / 1000, "e": t["offsets"]["to"] / 1000})
            else: words[-1]["w"] += tx; words[-1]["e"] = t["offsets"]["to"] / 1000
    sents, cur = [], []
    for w in words:
        cur.append(w)
        if re.search(r"[.?!]$", w["w"]): sents.append(cur); cur = []
    if cur: sents.append(cur)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(V / f"beat-{n}.wav"), "-c:a", "aac", "-b:a", "64k", str(S / "audio" / f"beat-{n}.m4a")], check=True)
    out.append({"beat": b["beat"], "title": b["title"], "start": b["start"], "duration": b["duration"], "audio": f"audio/beat-{n}.m4a", "sentences": [{"text": " ".join(w["w"] for w in s), "t": s[0]["t"], "e": s[-1]["e"], "words": s} for s in sents]})
(S / "data/timeline.json").write_text(json.dumps(out))
print(sum(b["duration"] for b in out), [len(b["sentences"]) for b in out])
