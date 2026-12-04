#!/usr/bin/env python3
"""One-command headless-Chrome WebGL2 screenshot helper for video/site/.

Examples:
  python3 video/tools/snap.py --g 1.46 --out /tmp/beat2.png
  python3 video/tools/snap.py --qa 0.86 --out /tmp/qa_pills.png
  python3 video/tools/snap.py --qa 0.86 --eye -1.11,0.10,0.37 --target -1.17,0.06,0.28 --fov 26 --out /tmp/macro.png
"""

from __future__ import annotations

import argparse
import http.server
import pathlib
import socketserver
import subprocess
import threading

SITE = pathlib.Path(__file__).resolve().parent.parent / "site"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

HTML = """<!doctype html><html><body style="margin:0"><canvas id="c"></canvas>
<script type="module">
import { Renderer } from './js/gl.js';
import { loadAssets } from './js/glb.js';
import { buildWorld } from './js/world.js';
const q = new URLSearchParams(location.search);
const w = +(q.get('w') || 1280), h = +(q.get('h') || 720);
const cv = document.getElementById('c');
cv.width = w; cv.height = h; cv.style.width = w + 'px'; cv.style.height = h + 'px';
await loadAssets(['arm_base','arm_joint','arm_hand','bowl','plate','spool','monitor','pliers','studio_wall']);
const r = new Renderer(cv); r.still = true;
const sc = buildWorld();
let cam;
if (q.has('qa')) {
  const qa = +q.get('qa');
  sc.qaTick(qa, qa * (sc.qaDuration || 120), sc.qaCam);
  cam = sc.qaCam(qa);
} else {
  const g = +(q.get('g') || 0);
  sc.tick(g, g * 30, sc.cam);
  cam = sc.cam(g);
}
if (q.has('eye') && q.has('target')) {
  cam = {
    eye: q.get('eye').split(',').map(Number),
    target: q.get('target').split(',').map(Number),
    fov: +(q.get('fov') || 34),
  };
}
r.render(sc, cam);
document.title = 'DONE';
</script></body></html>"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--g", type=float, default=None, help="Global film progress 0..10")
    ap.add_argument("--qa", type=float, default=None, help="Q&A camera tour progress 0..1")
    ap.add_argument("--eye", default=None, help="Override camera eye as x,y,z")
    ap.add_argument("--target", default=None, help="Override camera target as x,y,z")
    ap.add_argument("--fov", type=float, default=34.0, help="Override camera FOV (deg)")
    ap.add_argument("--w", type=int, default=1280)
    ap.add_argument("--h", type=int, default=720)
    ap.add_argument("--out", required=True, help="Output PNG path")
    args = ap.parse_args()

    params = [f"w={args.w}", f"h={args.h}"]
    if args.qa is not None:
        params.append(f"qa={args.qa}")
    else:
        params.append(f"g={args.g or 0.0}")
    if args.eye and args.target:
        params.extend([f"eye={args.eye}", f"target={args.target}", f"fov={args.fov}"])
    query = "&".join(params)

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(SITE), **k)

        def do_GET(self):
            if self.path.startswith("/__snap.html"):
                data = HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            super().do_GET()

        def log_message(self, *a):
            pass

    out_path = pathlib.Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with socketserver.TCPServer(("127.0.0.1", 0), Handler) as srv:
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        subprocess.run(
            [
                CHROME,
                "--headless=new",
                "--disable-gpu-sandbox",
                "--use-gl=angle",
                "--use-angle=metal",
                "--enable-unsafe-swiftshader",
                f"--window-size={args.w},{args.h}",
                "--virtual-time-budget=6000",
                f"--screenshot={out_path}",
                f"http://127.0.0.1:{port}/__snap.html?{query}",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        srv.shutdown()
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
