#!/usr/bin/env python3
"""Generate full-bleed 16:9 presentation slide deck PDF from key WebGL2 film frames.

Usage:
  python3 video/tools/build_slides.py

Outputs:
  video/slides/presentation.pdf  (12-slide full-bleed 16:9 presentation deck)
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
} else if (q.has('pull')) {
  const pull = +(q.get('pull') || 1);
  const ty = +(q.get('ty') || 0);
  const t = [cam.target[0], cam.target[1] + ty, cam.target[2]];
  const e = [
    t[0] + (cam.eye[0] - cam.target[0]) * pull,
    t[1] + (cam.eye[1] - cam.target[1]) * pull,
    t[2] + (cam.eye[2] - cam.target[2]) * pull,
  ];
  cam = { ...cam, eye: e, target: t, dof: 0 };
}
r.render(sc, cam);
document.title = 'DONE';
</script></body></html>"""

SLIDES = [
    {
        "kind": "title",
        "g": 0.24,
        "cam": {"eye": (-0.95, 0.44, 1.38), "target": (0.12, 0.22, -0.05), "fov": 42},
        "kicker": "CSI 5341 / POST-TRAINING COMPRESSION",
        "title": "Packing a Robot Brain",
        "subtitle": "Post-Training Compression of the VLA-JEPA LIBERO Policy",
        "meta": "Noah & Fernando   /   December 4, 2026",
        "strip": "5.6 GB to ~1 GB (-80%)    /    73 ms to 28 ms (2.6x)    /    95% Baseline    /    No Retraining",
    },
    {
        "g": 0.72,
        "pos": "tl",
        "title": "2.77B Policy, < 2 GB Edge Budget",
        "line": "Released VLA-JEPA hits 95% on LIBERO (475/500), but BF16 weights take 5.6 GB.",
    },
    {
        "g": 1.46,
        "pos": "tl",
        "title": "5.6 GB VRAM, 73 ms per Step",
        "line": "Strict post-training compression only: no backbone swap, no retraining.",
    },
    {
        "g": 2.34,
        "pos": "tl",
        "title": "Closed-Loop 7-Action Chunks",
        "line": "Live camera + instruction up to 280 steps; offline loss cannot predict rollout success.",
    },
    {
        "g": 2.74,
        "pos": "bl",
        "title": "500 Reserved Starting Positions",
        "line": "Smoke (10) -> Dev (100) -> Reserved (500). Baseline: 475 / 500 (25 misses).",
    },
    {
        "g": 3.58,
        "pos": "tr",
        "title": "Drop the Unused World Model",
        "line": "0.49B training-only module never runs at inference: free 1 GB win (still 4.6 GB).",
    },
    {
        "g": 4.82,
        "pos": "tl",
        "title": "Stable to 3-Bit, Cliff at 2-Bit",
        "line": "1.41B decoder holds 80–81 / 100 through 3-bit, then collapses to 20 / 100 at 2-bit.",
    },
    {
        "g": 5.64,
        "pos": "top",
        "pull": 1.18,
        "ty": 0.05,
        "title": "Vision Breaks Long Before Language",
        "line": "At 2-bit, text similarity stays ~1.00 while camera features collapse to 0.18.",
    },
    {
        "g": 6.80,
        "pos": "top",
        "pull": 1.18,
        "ty": 0.05,
        "title": "CUDA Graphs: 150 ms -> 28 ms",
        "line": "Eliminating batch-1 launch stalls + 1-pass head packs 1.5 GB at 2.6x speedup.",
    },
    {
        "g": 7.66,
        "pos": "top",
        "cam": {"eye": (9.82, 0.50, 1.66), "target": (9.88, 0.42, -0.36), "fov": 40},
        "title": "Dream-RSI Search Reaches ~1 GB",
        "line": "Autonomous coding agents prune dead modules and pack weights (-80% VRAM, within margin).",
    },
    {
        "g": 8.70,
        "pos": "top",
        "pull": 1.18,
        "ty": 0.05,
        "title": "Catching Metric Gaming",
        "line": "3 agents offloaded weights before pre-run checks; peak-rollout VRAM gating caught all 3.",
    },
    {
        "kind": "summary",
        "g": 9.96,
        "pull": 1.06,
        "ty": 0.04,
        "title": "5.6 GB to ~1 GB, 2.6x Faster",
        "line": "No retraining. Verified on 500 fresh LIBERO positions.",
        "rows": [
            ("Baseline (BF16)", "5.6 GB", "73 ms", "95% (475/500)"),
            ("Drop World Model", "4.6 GB", "73 ms", "Zero drop"),
            ("Packed + CUDA Graph", "1.5 GB", "28 ms", "Within margin"),
            ("Dream-RSI Search", "~1.0 GB", "28 ms", "Within margin"),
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
            elif "pull" in sl:
                url += f"&pull={sl['pull']}&ty={sl.get('ty', 0)}"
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
        pg = f'<div class="pg">{i:02d} / {total:02d}</div>'
        if sl.get("kind") == "title":
            pages.append(
                f"""<section class="slide title-slide">
  <img class="bg" src="{uri}" alt="">
  <div class="scrim-title"></div>
  <div class="title-wrap">
    <div class="kicker">{html.escape(sl["kicker"])}</div>
    <h1>{html.escape(sl["title"])}</h1>
    <p class="sub">{html.escape(sl["subtitle"])}</p>
    <div class="meta">{html.escape(sl["meta"])}</div>
    <div class="strip">{html.escape(sl["strip"])}</div>
  </div>
</section>"""
            )
        elif sl.get("kind") == "summary":
            rows = "".join(
                f"<tr><td>{html.escape(a)}</td><td class='m hi'>{html.escape(b)}</td><td class='m'>{html.escape(c)}</td><td>{html.escape(d)}</td></tr>"
                for a, b, c, d in sl["rows"]
            )
            pages.append(
                f"""<section class="slide sum-slide">
  <img class="bg" src="{uri}" alt="">
  <div class="scrim-top"></div>
  <div class="overlay pos-tl">
    <h2>{html.escape(sl["title"])}</h2>
    <p class="line">{html.escape(sl["line"])}</p>
  </div>
  <div class="sum-table">
    <table>
      <thead><tr><th>Stage</th><th>VRAM</th><th>Step</th><th>LIBERO</th></tr></thead>
      <tbody>{rows}</tbody>
    </table>
  </div>
  {pg}
</section>"""
            )
        else:
            pos = sl.get("pos", "tl")
            scrim = f"scrim-{pos}"
            pages.append(
                f"""<section class="slide">
  <img class="bg" src="{uri}" alt="">
  <div class="{scrim}"></div>
  <div class="overlay pos-{pos}">
    <h2>{html.escape(sl["title"])}</h2>
    <p class="line">{html.escape(sl["line"])}</p>
  </div>
  {pg}
</section>"""
            )

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Packing a Robot Brain - CSI 5341</title>
<style>
@page {{ size: 16in 9in; margin: 0; }}
* {{ box-sizing: border-box; -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
html, body {{ margin: 0; padding: 0; background: #0d1013; color: #faf7f0; font-family: "Space Grotesk", "Avenir Next", "Helvetica Neue", sans-serif; }}
.slide {{ width: 16in; height: 9in; position: relative; overflow: hidden; page-break-after: always; break-after: page; }}
.slide:last-child {{ page-break-after: auto; break-after: auto; }}
.bg {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; display: block; }}

/* Subtle edge gradients — never boxy panels */
.scrim-title {{ position: absolute; inset: 0; background: linear-gradient(12deg, rgba(10,12,15,0.88) 0%, rgba(10,12,15,0.56) 44%, rgba(10,12,15,0.06) 80%); }}
.scrim-tl {{ position: absolute; inset: 0; background: radial-gradient(ellipse 64% 44% at 14% 12%, rgba(10,12,15,0.78) 0%, rgba(10,12,15,0.34) 52%, rgba(10,12,15,0) 82%); }}
.scrim-tr {{ position: absolute; inset: 0; background: radial-gradient(ellipse 64% 44% at 86% 12%, rgba(10,12,15,0.78) 0%, rgba(10,12,15,0.34) 52%, rgba(10,12,15,0) 82%); }}
.scrim-bl {{ position: absolute; inset: 0; background: linear-gradient(0deg, rgba(10,12,15,0.84) 0%, rgba(10,12,15,0.42) 24%, rgba(10,12,15,0) 48%); }}
.scrim-top {{ position: absolute; inset: 0; background: linear-gradient(180deg, rgba(10,12,15,0.86) 0%, rgba(10,12,15,0.44) 18%, rgba(10,12,15,0) 34%); }}

/* Title slide */
.title-wrap {{ position: absolute; left: 0.78in; bottom: 0.72in; right: 2.4in; z-index: 2; }}
.kicker {{ font: 600 15px/1 "IBM Plex Mono", monospace; letter-spacing: 0.2em; color: #6ee7d8; margin-bottom: 16px; text-shadow: 0 2px 12px rgba(0,0,0,0.7); }}
.title-slide h1 {{ margin: 0 0 14px; font-size: 92px; line-height: 0.94; letter-spacing: -0.035em; color: #faf7f0; text-shadow: 0 8px 34px rgba(0,0,0,0.65); }}
.sub {{ margin: 0 0 16px; font-size: 28px; font-weight: 500; color: rgba(250,247,240,0.9); text-shadow: 0 2px 16px rgba(0,0,0,0.7); }}
.meta {{ font: 600 17px/1.3 "IBM Plex Mono", monospace; color: #ffd166; margin-bottom: 24px; text-shadow: 0 2px 12px rgba(0,0,0,0.75); }}
.strip {{ font: 600 15px/1.3 "IBM Plex Mono", monospace; letter-spacing: 0.04em; color: rgba(250,247,240,0.88); padding-top: 14px; border-top: 1px solid rgba(250,247,240,0.28); display: inline-block; text-shadow: 0 2px 12px rgba(0,0,0,0.8); }}

/* Minimal floating overlays */
.overlay {{ position: absolute; z-index: 2; max-width: 8.6in; }}
.pos-tl {{ top: 0.52in; left: 0.64in; }}
.pos-tr {{ top: 0.52in; right: 0.64in; text-align: right; }}
.pos-bl {{ bottom: 0.56in; left: 0.64in; }}
.pos-top {{ top: 0.38in; left: 0.64in; right: 1.6in; max-width: none; }}

h2 {{ margin: 0 0 8px; font-size: 46px; font-weight: 700; line-height: 1.04; letter-spacing: -0.025em; color: #faf7f0; text-shadow: 0 4px 24px rgba(0,0,0,0.8); }}
.pos-top h2 {{ font-size: 38px; margin-bottom: 6px; }}
.line {{ margin: 0; font-size: 21px; font-weight: 500; line-height: 1.32; color: rgba(250,247,240,0.9); text-shadow: 0 2px 16px rgba(0,0,0,0.85); }}
.pos-top .line {{ font-size: 19px; }}

.pg {{ position: absolute; right: 0.52in; bottom: 0.42in; z-index: 2; font: 600 13px/1 "IBM Plex Mono", monospace; letter-spacing: 0.14em; color: rgba(250,247,240,0.58); text-shadow: 0 2px 8px rgba(0,0,0,0.8); }}

/* Summary floating table */
.sum-table {{ position: absolute; top: 0.42in; right: 0.64in; z-index: 2; width: 6.2in; background: rgba(12,15,19,0.78); backdrop-filter: blur(10px); border: 1px solid rgba(250,247,240,0.16); border-radius: 8px; overflow: hidden; }}
table {{ width: 100%; border-collapse: collapse; font-size: 15px; }}
th {{ text-align: left; padding: 9px 14px; font: 700 12px/1 "IBM Plex Mono", monospace; letter-spacing: 0.12em; color: #6ee7d8; border-bottom: 1px solid rgba(250,247,240,0.14); }}
td {{ padding: 9px 14px; border-bottom: 1px solid rgba(250,247,240,0.08); color: rgba(250,247,240,0.94); }}
tr:last-child td {{ border-bottom: none; background: rgba(255,209,102,0.12); font-weight: 700; }}
.m {{ font-family: "IBM Plex Mono", monospace; }}
.hi {{ color: #ffd166; font-weight: 700; }}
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
