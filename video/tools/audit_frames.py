#!/usr/bin/env python3
"""Headless Chrome visual screenshot & pop-in delta auditor for video/site/.

Examples:
  python3 video/tools/audit_frames.py --shots 1:0:0.55 2:1:0.67 2:1:0.88 10:0:0.65 --both
  python3 video/tools/audit_frames.py --scan 2:1 --steps 25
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


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(SITE), **kwargs)

    def log_message(self, format, *args):
        pass


def start_server():
    httpd = socketserver.TCPServer(("localhost", 0), QuietHandler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd, port


def capture(
    port: int, beat: int, act: int, u: float, w: int, h: int, out_path: pathlib.Path
) -> bool:
    qs = f"b={beat}&a={act}&u={u:.4f}"
    if (w, h) != (960, 540):
        qs += f"&w={w}&h={h}"
    url = f"http://localhost:{port}/shot.html?{qs}"
    cmd = [
        CHROME,
        "--headless=new",
        "--disable-gpu-sandbox",
        "--use-gl=angle",
        "--enable-webgl",
        "--ignore-gpu-blocklist",
        f"--window-size={w},{h}",
        "--virtual-time-budget=4500",
        f"--screenshot={out_path}",
        url,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return r.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/vla_audit", help="Output directory for PNGs")
    ap.add_argument("--shots", nargs="*", default=[], help="List of beat:act:u (e.g. 2:1:0.67)")
    ap.add_argument(
        "--both", action="store_true", help="Capture both 16:9 (960x540) and 4:3 (720x600)"
    )
    ap.add_argument(
        "--scan", nargs="*", default=[], help="Scan beat:act for 1-frame pixel-delta pop-ins"
    )
    ap.add_argument("--steps", type=int, default=20, help="Number of frames per act in --scan mode")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    httpd, port = start_server()
    try:
        for spec in args.shots:
            b, a, u = spec.split(":")
            beat, act, uf = int(b), int(a), float(u)
            sizes = [(960, 540, "16x9")]
            if args.both:
                sizes.append((720, 600, "4x3"))
            for w, h, tag in sizes:
                fn = out_dir / f"b{beat}_a{act}_u{round(uf * 100):02d}_{tag}.png"
                ok = capture(port, beat, act, uf, w, h, fn)
                print(
                    f"{'OK' if ok else 'FAIL'} {fn} ({fn.stat().st_size if fn.exists() else 0} bytes)"
                )

        if args.scan:
            try:
                import numpy as np
                from PIL import Image
            except ImportError:
                print("PIL/numpy not installed; skipping pixel delta calculation")
                return
            for spec in args.scan:
                b, a = [int(x) for x in spec.split(":")]
                us = [i / args.steps for i in range(args.steps + 1)]
                imgs = []
                for uf in us:
                    fn = out_dir / f"scan_b{b}_a{a}_u{round(uf * 100):03d}.png"
                    capture(port, b, a, uf, 480, 270, fn)
                    imgs.append(np.asarray(Image.open(fn).convert("RGB"), dtype=np.float32))
                deltas = [
                    float(np.mean(np.abs(imgs[i] - imgs[i - 1]))) for i in range(1, len(imgs))
                ]
                med = float(np.median(deltas)) if deltas else 0.0
                print(f"\nScan b={b} a={a}: median delta={med:.2f}")
                for i, d in enumerate(deltas, 1):
                    flag = " <-- SPIKE" if med > 0 and d > max(med * 2.5, med + 4.0) else ""
                    if flag:
                        print(f"  u={us[i - 1]:.2f}->{us[i]:.2f}: delta={d:.2f}{flag}")
    finally:
        httpd.shutdown()


if __name__ == "__main__":
    main()
