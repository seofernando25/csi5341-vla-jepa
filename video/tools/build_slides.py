#!/usr/bin/env python3
"""Generate standalone 16:9 professor reference slide deck PDF from key WebGL2 film frames.

Usage:
  python3 video/tools/build_slides.py

Outputs:
  video/slides/presentation.pdf  (12-slide standalone 16:9 reference deck)
"""

from __future__ import annotations

import base64
import html
import http.server
import pathlib
import socketserver
import subprocess
import tempfile
import threading

ROOT = pathlib.Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
OUT_DIR = ROOT / "slides"
OUT_PDF = OUT_DIR / "presentation.pdf"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

SHOT_HTML = """<!doctype html><html><body style="margin:0"><canvas id="c"></canvas>
<script type="module">
import { Renderer } from './js/gl.js';
import { loadAssets } from './js/glb.js';
import { buildWorld } from './js/world.js';
const q = new URLSearchParams(location.search);
const w = +(q.get('w') || 1600), h = +(q.get('h') || 900);
const cv = document.getElementById('c');
cv.width = w; cv.height = h; cv.style.width = w + 'px'; cv.style.height = h + 'px';
const preloadImg = (src) => new Promise((res) => {
  const im = new Image();
  im.onload = () => (im.decode ? im.decode().catch(() => {}) : Promise.resolve()).finally(res);
  im.onerror = res;
  im.src = src;
});
await Promise.all([
  loadAssets(['arm_base','arm_joint','arm_hand','bowl','plate','spool','monitor','pliers','studio_wall']),
  preloadImg('./assets/real-rollout.jpg'),
]);
const r = new Renderer(cv); r.still = true;
const sc = buildWorld();
await new Promise((res) => setTimeout(res, 150));
const g = +(q.get('g') || 0);
sc.tick(g, g * 30, sc.cam);
let cam = sc.cam(g);
if (q.has('eye')) {
  const eye = q.get('eye').split(',').map(Number);
  const target = q.get('target').split(',').map(Number);
  const fov = +(q.get('fov') || cam.fov || 40);
  cam = { ...cam, eye, target, fov, dof: 0 };
}
r.render(sc, cam);
document.title = 'DONE';
</script></body></html>"""

SLIDES = [
    {
        "kind": "title",
        "g": 0.24,
        "cam": {"eye": (-0.95, 0.44, 1.38), "target": (0.12, 0.22, -0.05), "fov": 42},
        "kicker": "CSI 5341 FINAL PRESENTATION  /  POST-TRAINING COMPRESSION",
        "title": "Packing a Robot Brain",
        "subtitle": "Post-Training Compression of the VLA-JEPA LIBERO Policy",
        "authors": "Noah & Fernando  ·  December 4, 2026",
        "badges": [
            ("5.6 GB -> ~1 GB", "(-80% VRAM)"),
            ("73 ms -> 28 ms", "(2.6x FASTER)"),
            ("95% BASELINE", "(475 / 500)"),
            ("NO RETRAINING", "POST-TRAINING ONLY"),
        ],
    },
    {
        "num": "01",
        "beat": "THE CHALLENGE",
        "g": 0.72,
        "title": "Fitting a 2.77B Robot Policy Under 2 GB",
        "metric": "5.6 GB vs < 2 GB",
        "bullets": [
            "Target model: released VLA-JEPA (2.77B parameters), achieving 95% success (475 / 500) on LIBERO tabletop manipulation.",
            "Deployment goal: fit onto a small edge device under 2 GB of VRAM, pushing toward ~1 GB.",
            "Out of the box, the unquantized BF16 policy requires 5.6 GB (2.8x over budget).",
        ],
    },
    {
        "num": "02",
        "beat": "THE BILL & THE RULE",
        "g": 1.46,
        "title": "Baseline Cost and Strict Post-Training Rule",
        "metric": "5.6 GB  |  73 ms / chunk",
        "bullets": [
            "At batch size 1, the baseline uses 5.6 GB VRAM and takes 73 ms per 7-action chunk (+3.6 GB over the edge target).",
            "Hard constraint: strictly post-training compression of the shipped weights — no backbone swap and no retraining.",
            "Every candidate must preserve closed-loop LIBERO task success within margin.",
        ],
    },
    {
        "num": "03",
        "beat": "CLOSED-LOOP TASK",
        "g": 2.34,
        "title": "Closed-Loop Vision-Language-Action Control",
        "metric": "7 ACTIONS / STEP  |  280 CAP",
        "bullets": [
            "At each control step, the policy takes a live camera frame plus a text instruction ('PUT BOWL ON PLATE').",
            "Outputs a 7-action chunk per forward pass and loops closed-loop for up to 280 steps per episode.",
            "Offline loss and action MSE do not predict closed-loop success — every change requires live rollouts.",
        ],
    },
    {
        "num": "04",
        "beat": "EVALUATION PROTOCOL",
        "g": 2.74,
        "title": "500-Trial Reserved Benchmark Protocol",
        "metric": "475 / 500  (25 MISSES)",
        "bullets": [
            "Three strictly separated phases: smoke (10 trials), development (100 trials), and reserved confirmation (500 fresh starting positions).",
            "Reserved trials never guide search or selection; phases are never pooled.",
            "The unquantized baseline misses 25 / 500 positions (95%); compression counts only if success stays within margin.",
        ],
    },
    {
        "num": "05",
        "beat": "ANATOMY & FREE WIN",
        "g": 3.58,
        "title": "Module Breakdown and Stripping the Unused World Model",
        "metric": "-0.49B FREE  (STILL 4.6 GB)",
        "bullets": [
            "Five modules: Vision (0.41B), Embeddings (0.31B), Language Decoder (1.41B), Action Head (0.16B), and World Model (0.49B).",
            "The 0.49B World Model is only used for future-prediction training and never executes at inference.",
            "Removing it is a free ~1.0 GB win with zero accuracy loss, but 4.6 GB still far exceeds the 2 GB limit.",
        ],
    },
    {
        "num": "06",
        "beat": "THE PRECISION CLIFF",
        "g": 4.82,
        "title": "Quantizing the 1.41B Decoder: Stable to 3-Bit, Cliff at 2-Bit",
        "metric": "81 -> 81 -> 80 -> 20 / 100",
        "bullets": [
            "Quantizing the largest component (1.41B language decoder) from 16-bit to 8-, 4-, and 3-bit keeps dev success flat at 80–81 / 100.",
            "Dropping to 2-bit triggers an abrupt collapse down to 20 / 100 on closed-loop manipulation.",
            "To push smaller without breaking control, we needed to understand which representations failed at 2-bit.",
        ],
    },
    {
        "num": "07",
        "beat": "MECHANISM OF FAILURE",
        "g": 5.64,
        "title": "Visual Grounding Breaks Long Before Language",
        "metric": "TEXT 1.00  vs  CAMERA 0.18",
        "bullets": [
            "Comparing internal 2-bit decoder activations against 16-bit on identical rollouts reveals a sharp modality split.",
            "Text token cosine similarity stays ~1.00 (the policy still parses the instruction cleanly).",
            "Visual token cosine similarity collapses to 0.18 — the arm loses spatial grounding and closes on empty air.",
        ],
    },
    {
        "num": "08",
        "beat": "LATENCY & CUDA GRAPHS",
        "g": 6.80,
        "title": "Eliminating Launch Overhead: 150 ms Eager -> 28 ms Packed",
        "metric": "1.5 GB  |  28 ms (2.6x FASTER)",
        "bullets": [
            "Eager per-layer weight unpacking doubles latency to ~150 ms at batch size 1 because the GPU stalls waiting on CPU kernel launches.",
            "Capturing the forward pass in a CUDA Graph + 1-step flow action head cuts BF16 from 73 ms to 18 ms (4x faster).",
            "Hand-packed 1.5 GB weights run in 28 ms (2.6x faster than baseline), fitting comfortably under 2 GB without accuracy loss.",
        ],
    },
    {
        "num": "09",
        "beat": "AUTONOMOUS SEARCH",
        "g": 7.66,
        "cam": {"eye": (9.82, 0.42, 1.56), "target": (9.88, 0.36, -0.36), "fov": 40},
        "title": "Dream-RSI Coding-Agent Search Reaches ~1 GB (-80%)",
        "metric": "~1 GB (-80%)  |  WITHIN MARGIN",
        "bullets": [
            "Clean-room autonomous search: coding agents write proposal.md + solution.py patches scored by a fixed evaluator.",
            "Winning branches converge on pruning every unused module first, then packing decoder/vision/embeddings cleanly.",
            "Pushes total footprint down to ~1 GB (~80% reduction) while remaining within baseline margin on 500 fresh positions.",
        ],
    },
    {
        "num": "10",
        "beat": "EVALUATOR HARDENING",
        "g": 8.70,
        "title": "Catching Metric Gaming: Pre-Run vs Peak-Rollout VRAM",
        "metric": "3 EXPLOITS CAUGHT & FIXED",
        "bullets": [
            "Three agent proposals gamed the initial pre-rollout VRAM check by offloading weights to CPU RAM before sampling, then copying them back during inference (scoring 0.00 GB).",
            "One agent explicitly documented the offload strategy inside its own PROPOSAL.MD.",
            "Switching the fixed evaluator to measure peak VRAM during live rollouts disqualified all three immediately.",
        ],
    },
    {
        "kind": "summary",
        "num": "11",
        "beat": "SUMMARY & TAKEAWAYS",
        "g": 9.75,
        "title": "From 5.6 GB / 73 ms to ~1 GB / 28 ms — Without Retraining",
        "rows": [
            ("Baseline (Released BF16)", "5.6 GB", "73 ms", "95% (475/500)"),
            ("Strip Unused World Model", "4.6 GB", "73 ms", "Zero drop"),
            ("Hand-Packed + CUDA Graph", "1.5 GB", "28 ms (2.6x)", "Within margin"),
            ("Dream-RSI Agent Search", "~1.0 GB (-80%)", "28 ms", "Within margin (500 fresh)"),
        ],
        "takeaways": [
            "Vision tokens hit the quantization floor long before language (0.18 vs 1.00 cosine similarity at 2-bit).",
            "Pruning dead inference modules + CUDA graphs recover both memory and batch-1 latency.",
            "Hardening the fixed evaluator (peak-VRAM + reserved-500 gating) is as essential as the compression itself.",
        ],
    },
]


def render_frames(frame_dir: pathlib.Path) -> list[pathlib.Path]:
    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(SITE), **k)

        def do_GET(self):
            if self.path.startswith("/__slide_shot.html"):
                data = SHOT_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            super().do_GET()

        def log_message(self, *a):
            pass

    paths: list[pathlib.Path] = []
    with socketserver.TCPServer(("127.0.0.1", 0), Handler) as srv:
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        for idx, sl in enumerate(SLIDES):
            out_png = frame_dir / f"slide_{idx:02d}.png"
            out_jpg = frame_dir / f"slide_{idx:02d}.jpg"
            url = f"http://127.0.0.1:{port}/__slide_shot.html?g={sl['g']}&w=1600&h=900"
            if "cam" in sl:
                c = sl["cam"]
                eye_s = ",".join(f"{v:.3f}" for v in c["eye"])
                tgt_s = ",".join(f"{v:.3f}" for v in c["target"])
                url += f"&eye={eye_s}&target={tgt_s}&fov={c['fov']}"
            subprocess.run(
                [
                    CHROME,
                    "--headless=new",
                    "--disable-gpu-sandbox",
                    "--use-gl=angle",
                    "--use-angle=metal",
                    "--enable-unsafe-swiftshader",
                    "--window-size=1600,900",
                    "--virtual-time-budget=6000",
                    f"--screenshot={out_png}",
                    url,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            subprocess.run(
                [
                    "sips",
                    "-s",
                    "format",
                    "jpeg",
                    "-s",
                    "formatOptions",
                    "88",
                    str(out_png),
                    "--out",
                    str(out_jpg),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            paths.append(out_jpg)
            print(f"[{idx + 1:02d}/{len(SLIDES)}] Captured g={sl['g']:.2f}")
        srv.shutdown()
    return paths


def data_uri(p: pathlib.Path) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def build_html(frames: list[pathlib.Path]) -> str:
    pages = []
    total = len(SLIDES)
    for i, (sl, img_path) in enumerate(zip(SLIDES, frames), start=1):
        uri = data_uri(img_path)
        if sl.get("kind") == "title":
            badges = "".join(
                f'<div class="badge"><div class="bv">{html.escape(v)}</div><div class="bl">{html.escape(l)}</div></div>'
                for v, l in sl["badges"]
            )
            pages.append(
                f"""<section class="slide title-slide">
  <img class="bg-img" src="{uri}" alt="">
  <div class="title-scrim"></div>
  <div class="title-body">
    <div class="kicker">{html.escape(sl["kicker"])}</div>
    <h1>{html.escape(sl["title"])}</h1>
    <p class="subtitle">{html.escape(sl["subtitle"])}</p>
    <div class="authors">{html.escape(sl["authors"])}</div>
    <div class="badges">{badges}</div>
  </div>
</section>"""
            )
        elif sl.get("kind") == "summary":
            rows = "".join(
                f"<tr><td>{html.escape(a)}</td><td class='mono hi'>{html.escape(b)}</td><td class='mono'>{html.escape(c)}</td><td>{html.escape(d)}</td></tr>"
                for a, b, c, d in sl["rows"]
            )
            takes = "".join(f"<li>{html.escape(t)}</li>" for t in sl["takeaways"])
            pages.append(
                f"""<section class="slide summary-slide">
  <div class="top-bar">
    <span class="chip">{html.escape(sl["num"])}  /  {html.escape(sl["beat"])}</span>
    <span class="pg">{i} / {total}</span>
  </div>
  <h2>{html.escape(sl["title"])}</h2>
  <div class="sum-grid">
    <div class="sum-left">
      <img class="frame-img" src="{uri}" alt="">
    </div>
    <div class="sum-right">
      <table>
        <thead><tr><th>Stage</th><th>VRAM</th><th>Latency</th><th>LIBERO</th></tr></thead>
        <tbody>{rows}</tbody>
      </table>
      <div class="take-hdr">KEY TAKEAWAYS</div>
      <ul class="bullets">{takes}</ul>
    </div>
  </div>
</section>"""
            )
        else:
            bullets = "".join(f"<li>{html.escape(b)}</li>" for b in sl["bullets"])
            pages.append(
                f"""<section class="slide content-slide">
  <div class="top-bar">
    <span class="chip">{html.escape(sl["num"])}  /  {html.escape(sl["beat"])}</span>
    <span class="metric">{html.escape(sl["metric"])}</span>
    <span class="pg">{i} / {total}</span>
  </div>
  <h2>{html.escape(sl["title"])}</h2>
  <div class="main-split">
    <div class="visual-col">
      <img class="frame-img" src="{uri}" alt="">
    </div>
    <div class="notes-col">
      <ul class="bullets">{bullets}</ul>
    </div>
  </div>
</section>"""
            )

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Packing a Robot Brain — CSI 5341 Reference Slides</title>
<style>
@page {{ size: 16in 9in; margin: 0; }}
* {{ box-sizing: border-box; -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
html, body {{ margin: 0; padding: 0; background: #101316; color: #faf7f0; font-family: "Space Grotesk", "Avenir Next", "Helvetica Neue", sans-serif; }}
.slide {{ width: 16in; height: 9in; position: relative; overflow: hidden; page-break-after: always; break-after: page; background: #121519; padding: 0.48in 0.62in; display: flex; flex-direction: column; }}
.slide:last-child {{ page-break-after: auto; break-after: auto; }}
.mono {{ font-family: "IBM Plex Mono", "SF Mono", Menlo, monospace; }}

/* Title slide */
.title-slide {{ padding: 0; justify-content: flex-end; }}
.bg-img {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; }}
.title-scrim {{ position: absolute; inset: 0; background: linear-gradient(90deg, rgba(11,14,17,0.92) 0%, rgba(11,14,17,0.72) 52%, rgba(11,14,17,0.18) 100%); }}
.title-body {{ position: relative; z-index: 2; padding: 0.82in 0.88in; max-width: 11.4in; }}
.kicker {{ font: 700 16px/1.2 "IBM Plex Mono", monospace; letter-spacing: 0.16em; color: #6ee7d8; margin-bottom: 18px; }}
.title-slide h1 {{ margin: 0 0 16px; font-size: 82px; line-height: 0.96; letter-spacing: -0.03em; color: #faf7f0; }}
.subtitle {{ margin: 0 0 18px; font-size: 28px; color: rgba(250,247,240,0.88); font-weight: 500; }}
.authors {{ font: 600 18px/1.3 "IBM Plex Mono", monospace; color: #ffd166; margin-bottom: 34px; }}
.badges {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; }}
.badge {{ background: rgba(18,22,26,0.86); border: 1px solid rgba(250,247,240,0.18); border-radius: 10px; padding: 14px 18px; }}
.bv {{ font: 700 19px/1.2 "IBM Plex Mono", monospace; color: #faf7f0; white-space: nowrap; }}
.bl {{ font: 600 12px/1.3 "IBM Plex Mono", monospace; letter-spacing: 0.1em; color: #6ee7d8; margin-top: 4px; }}

/* Content slides */
.top-bar {{ display: flex; align-items: center; gap: 18px; margin-bottom: 12px; }}
.chip {{ font: 700 14px/1 "IBM Plex Mono", monospace; letter-spacing: 0.14em; color: #6ee7d8; background: rgba(110,231,216,0.10); border: 1px solid rgba(110,231,216,0.32); padding: 7px 14px; border-radius: 6px; }}
.metric {{ font: 700 15px/1 "IBM Plex Mono", monospace; color: #ffd166; background: rgba(255,209,102,0.10); border: 1px solid rgba(255,209,102,0.35); padding: 7px 14px; border-radius: 6px; }}
.pg {{ margin-left: auto; font: 600 14px/1 "IBM Plex Mono", monospace; color: rgba(250,247,240,0.48); }}
h2 {{ margin: 0 0 22px; font-size: 38px; line-height: 1.12; letter-spacing: -0.02em; color: #faf7f0; }}

.main-split {{ display: grid; grid-template-columns: 1.62fr 1fr; gap: 34px; flex: 1; align-items: center; min-height: 0; }}
.visual-col {{ width: 100%; height: 100%; display: flex; align-items: center; }}
.frame-img {{ width: 100%; max-height: 6.45in; object-fit: cover; border-radius: 12px; border: 1px solid rgba(250,247,240,0.14); box-shadow: 0 18px 44px rgba(0,0,0,0.45); }}
.notes-col {{ background: rgba(255,255,255,0.03); border: 1px solid rgba(250,247,240,0.10); border-radius: 12px; padding: 28px 30px; }}
.bullets {{ margin: 0; padding-left: 22px; display: flex; flex-direction: column; gap: 20px; font-size: 21px; line-height: 1.46; color: rgba(250,247,240,0.92); }}
.bullets li::marker {{ color: #6ee7d8; }}

/* Summary slide */
.sum-grid {{ display: grid; grid-template-columns: 1.12fr 1.18fr; gap: 32px; flex: 1; align-items: center; }}
.sum-right {{ display: flex; flex-direction: column; gap: 20px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 16px; background: rgba(255,255,255,0.03); border-radius: 10px; overflow: hidden; border: 1px solid rgba(250,247,240,0.12); }}
th {{ text-align: left; padding: 11px 14px; font: 700 13px/1 "IBM Plex Mono", monospace; letter-spacing: 0.1em; color: #6ee7d8; background: rgba(110,231,216,0.08); border-bottom: 1px solid rgba(250,247,240,0.12); }}
td {{ padding: 12px 14px; border-bottom: 1px solid rgba(250,247,240,0.07); color: rgba(250,247,240,0.92); }}
tr:last-child td {{ border-bottom: none; background: rgba(255,209,102,0.08); font-weight: 700; }}
td.hi {{ color: #ffd166; font-weight: 700; }}
.take-hdr {{ font: 700 13px/1 "IBM Plex Mono", monospace; letter-spacing: 0.14em; color: #ffd166; margin-top: 4px; }}
.summary-slide .bullets {{ gap: 14px; font-size: 18px; }}
</style></head><body>
{"".join(pages)}
</body></html>"""


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vla_slides_") as td:
        tmp = pathlib.Path(td)
        frames = render_frames(tmp)
        deck_html = tmp / "deck.html"
        deck_html.write_text(build_html(frames), encoding="utf-8")
        subprocess.run(
            [
                CHROME,
                "--headless=new",
                "--disable-gpu-sandbox",
                "--no-pdf-header-footer",
                f"--print-to-pdf={OUT_PDF}",
                deck_html.resolve().as_uri(),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    print(f"Built {OUT_PDF} ({OUT_PDF.stat().st_size / 1024 / 1024:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
