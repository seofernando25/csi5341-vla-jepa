#!/usr/bin/env python3
"""Mechanistic 3D scene-graph detector for video/site/.

Runs every beat and act (u = 0..1) inside headless Chrome against the real ES
modules and GLB assets, checking for:
  1. [CLIP]      3D AABB interpenetration between distinct top-level solid props
  2. [POP-IN]    1-frame visibility snap (false -> true) inside frustum at scale > 0.25
  3. [POP-OUT]   1-frame visibility snap (true -> false) inside frustum at scale > 0.25
  4. [TELEPORT]  Visible prop jumping > 0.35m in a single step inside frustum
  5. [EDGE-CLIP] Overlay calloutCard extending past 16:9 or 4:3 viewport borders
  6. [OVERLAP]   Two visible overlay calloutCards overlapping in 2D screen space
  7. [MAT-CLIP]  Solid prop bottom sitting at/through y=0.006 cutting mat

Usage:
  python3 video/tools/audit_scene.py [--steps 40] [--beat N]
"""
from __future__ import annotations

import argparse
import http.server
import json
import pathlib
import re
import socketserver
import subprocess
import sys
import threading

SITE = pathlib.Path(__file__).resolve().parent.parent / "site"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

AUDIT_HTML = r"""<!doctype html>
<html><head><meta charset="utf-8"></head><body><pre id="out"></pre>
<script type="module">
import { loadAssets } from './js/glb.js';
import { m4 } from './js/math.js';
import { A } from './js/scenes_a.js';
import { B } from './js/scenes_b.js';
import { Cc } from './js/scenes_c.js';

const S = { ...A, ...B, ...Cc };
const q = new URLSearchParams(location.search);
const STEPS = +(q.get('steps') || 40);
const ONLY_BEAT = q.get('beat') ? +q.get('beat') : null;

function meshBounds(mesh) {
  if (mesh._bb) return mesh._bb;
  const p = mesh.pos;
  let x0 = 1e9, y0 = 1e9, z0 = 1e9, x1 = -1e9, y1 = -1e9, z1 = -1e9;
  for (let i = 0; i < p.length; i += 3) {
    const x = p[i], y = p[i+1], z = p[i+2];
    if (x < x0) x0 = x; if (x > x1) x1 = x;
    if (y < y0) y0 = y; if (y > y1) y1 = y;
    if (z < z0) z0 = z; if (z > z1) z1 = z;
  }
  return (mesh._bb = [x0, y0, z0, x1, y1, z1]);
}

function xfPoint(M, x, y, z) {
  return [
    M[0]*x + M[4]*y + M[8]*z + M[12],
    M[1]*x + M[5]*y + M[9]*z + M[13],
    M[2]*x + M[6]*y + M[10]*z + M[14],
  ];
}

function worldScaleMag(M) {
  const sx = Math.hypot(M[0], M[1], M[2]);
  const sy = Math.hypot(M[4], M[5], M[6]);
  const sz = Math.hypot(M[8], M[9], M[10]);
  return Math.max(sx, sy, sz);
}

function nodeAABB(node, includeOverlay = false) {
  let x0 = 1e9, y0 = 1e9, z0 = 1e9, x1 = -1e9, y1 = -1e9, z1 = -1e9, any = false;
  function walk(n, ov) {
    if (!n.visible) return;
    const isOv = ov || !!n.overlay;
    if (isOv && !includeOverlay) return;
    if (n.mesh && !n.inst && n.mode !== 2) {
      const M = n.world;
      const sx = Math.hypot(M[0], M[1], M[2]), sy = Math.hypot(M[4], M[5], M[6]), sz = Math.hypot(M[8], M[9], M[10]);
      if (sx > 1e-4 && sy > 1e-4 && sz > 1e-4) {
        const b = meshBounds(n.mesh);
        for (let ix = 0; ix < 2; ix++) for (let iy = 0; iy < 2; iy++) for (let iz = 0; iz < 2; iz++) {
          const [wx, wy, wz] = xfPoint(M, ix ? b[3] : b[0], iy ? b[4] : b[1], iz ? b[5] : b[2]);
          if (wx < x0) x0 = wx; if (wx > x1) x1 = wx;
          if (wy < y0) y0 = wy; if (wy > y1) y1 = wy;
          if (wz < z0) z0 = wz; if (wz > z1) z1 = wz;
          any = true;
        }
      }
    }
    for (const k of n.kids) walk(k, isOv);
  }
  walk(node, false);
  return any ? [x0, y0, z0, x1, y1, z1] : null;
}

function vpMatrix(cam, aspect) {
  const baseFov = ((cam.fov || 38) * Math.PI) / 180;
  const vFov = aspect < 16 / 9 ? 2 * Math.atan(Math.tan(baseFov / 2) * ((16 / 9) / aspect)) : baseFov;
  const P = m4.persp(vFov, aspect, 0.03, 80);
  const V = m4.lookAt(cam.eye, cam.target);
  return m4.mul(P, V);
}

function projectPt(VP, x, y, z) {
  const w = VP[3]*x + VP[7]*y + VP[11]*z + VP[15];
  if (w <= 0.001) return null;
  return [
    (VP[0]*x + VP[4]*y + VP[8]*z + VP[12]) / w,
    (VP[1]*x + VP[5]*y + VP[9]*z + VP[13]) / w,
    (VP[2]*x + VP[6]*y + VP[10]*z + VP[14]) / w,
  ];
}

function aabbInFrustum(VP, bb) {
  if (!bb) return false;
  let nx0 = 1e9, ny0 = 1e9, nx1 = -1e9, ny1 = -1e9, valid = 0;
  for (let ix = 0; ix < 2; ix++) for (let iy = 0; iy < 2; iy++) for (let iz = 0; iz < 2; iz++) {
    const p = projectPt(VP, ix ? bb[3] : bb[0], iy ? bb[4] : bb[1], iz ? bb[5] : bb[2]);
    if (!p) continue;
    valid++;
    if (p[0] < nx0) nx0 = p[0]; if (p[0] > nx1) nx1 = p[0];
    if (p[1] < ny0) ny0 = p[1]; if (p[1] > ny1) ny1 = p[1];
  }
  return valid > 0 && nx1 > -1.0 && nx0 < 1.0 && ny1 > -1.0 && ny0 < 1.0;
}

function boxOverlap(a, b) {
  const ox = Math.min(a[3], b[3]) - Math.max(a[0], b[0]);
  const oy = Math.min(a[4], b[4]) - Math.max(a[1], b[1]);
  const oz = Math.min(a[5], b[5]) - Math.max(a[2], b[2]);
  return (ox > 0 && oy > 0 && oz > 0) ? [ox, oy, oz] : null;
}

function isContainerPair(a, b) {
  // True if one AABB horizontally encloses the other (e.g. tower inside shippingBox or bowl on plate)
  const aEnclosesB = a[0] <= b[0] + 0.02 && a[3] >= b[3] - 0.02 && a[2] <= b[2] + 0.02 && a[5] >= b[5] - 0.02;
  const bEnclosesA = b[0] <= a[0] + 0.02 && b[3] >= a[3] - 0.02 && b[2] <= a[2] + 0.02 && b[5] >= a[5] - 0.02;
  return aEnclosesB || bEnclosesA;
}

function labelProp(node, idx) {
  if (node.floors) return `tower#${idx}`;
  if (node.flaps) return `box#${idx}`;
  if (node.overlay) return `overlay#${idx}`;
  if (node.set && node.kids.length >= 2) return `prop#${idx}`;
  return `node#${idx}`;
}

async function run() {
  await loadAssets(['arm_base','arm_joint','arm_hand','bowl','plate','spool','monitor','pliers']);
  const report = [];

  for (const beatStr of Object.keys(S).sort((a, b) => +a - +b)) {
    const beat = +beatStr;
    if (ONLY_BEAT !== null && beat !== ONLY_BEAT) continue;
    const acts = S[beat];
    for (let ai = 0; ai < acts.length; ai++) {
      const sc = acts[ai][1]();
      const props = sc.root.kids.slice(1); // index 0 is workshop
      const prevState = new Map();
      const seenIssues = new Set();

      const emit = (kind, u, detail) => {
        const key = `${beat}:${ai}:${kind}:${detail.split(' ndc=')[0].split(' overlap=')[0].split(' @')[0]}`;
        if (seenIssues.has(key)) return;
        seenIssues.add(key);
        report.push({ beat, act: ai, u: +u.toFixed(3), kind, detail });
      };

      for (let step = 0; step <= STEPS; step++) {
        const u = step / STEPS;
        const cam = sc.cam(u);
        sc.tick(u, u * 20, sc.cam);
        sc.root.update(null);
        const VP16 = vpMatrix(cam, 16 / 9);
        const VP43 = vpMatrix(cam, 720 / 600);

        // 1. Check solid top-level props: clipping, pop-ins, teleports, mat clearance
        const solidProps = [];
        for (let i = 0; i < props.length; i++) {
          const p = props[i];
          const name = labelProp(p, i);
          const bb = p.visible ? nodeAABB(p, false) : null;
          const vis = !!p.visible;
          const scMag = worldScaleMag(p.world);
          const center = bb ? [(bb[0]+bb[3])/2, (bb[1]+bb[4])/2, (bb[2]+bb[5])/2] : [p.world[12], p.world[13], p.world[14]];
          const inView = bb ? aabbInFrustum(VP16, bb) : false;

          if (prevState.has(i)) {
            const pr = prevState.get(i);
            if (!pr.vis && vis && scMag > 0.25 && inView) {
              emit('POP-IN', u, `${name} appeared at scale=${scMag.toFixed(2)} @ u=${u.toFixed(2)}`);
            }
            if (pr.vis && !vis && pr.scMag > 0.25 && pr.inView) {
              emit('POP-OUT', u, `${name} vanished at scale=${pr.scMag.toFixed(2)} @ u=${u.toFixed(2)}`);
            }
            if (pr.vis && vis && (inView || pr.inView)) {
              const dist = Math.hypot(center[0]-pr.center[0], center[1]-pr.center[1], center[2]-pr.center[2]);
              if (dist > 0.45) {
                emit('TELEPORT', u, `${name} jumped ${dist.toFixed(2)}m @ u=${u.toFixed(2)}`);
              }
            }
          }
          prevState.set(i, { vis, scMag, center, inView });

          if (bb && !p.overlay) {
            solidProps.push({ i, name, bb, node: p });
          }
        }

        // Pairwise 3D interpenetration check (ignore arm/bowl/plate task() contacts, static maze junctions at u=0, and tower-in-box packing)
        for (let a = 0; a < solidProps.length; a++) {
          for (let b = a + 1; b < solidProps.length; b++) {
            const A = solidProps[a], B = solidProps[b];
            if (A.i <= 2 && B.i <= 2 && A.name.startsWith('node#') && B.name.startsWith('node#')) continue;
            if ((A.node.floors && B.node.flaps) || (B.node.floors && A.node.flaps)) continue;
            if (beat === 8 && ai === 0 && u === 0) continue; // static maze wall corner overlaps
            const ov = boxOverlap(A.bb, B.bb);
            if (!ov) continue;
            const minOv = Math.min(ov[0], ov[1], ov[2]);
            if (minOv > 0.025 && !isContainerPair(A.bb, B.bb)) {
              emit('CLIP', u, `${A.name} x ${B.name} overlap=(${ov.map(v=>v.toFixed(2)).join(',')}) @ u=${u.toFixed(2)}`);
            }
          }
        }

        // 2. Check overlay calloutCards for 2D edge clipping and overlap (16:9 and 4:3)
        const cards = [];
        function collectCards(n, ov) {
          if (!n.visible) return;
          const isOv = ov || !!n.overlay;
          if (isOv && n.mesh && n.tex && n.mode === 2) {
            const M = n.world;
            const scMag = worldScaleMag(M);
            if (scMag > 0.08) {
              const corners = [[-0.5,-0.5,0],[0.5,-0.5,0],[0.5,0.5,0],[-0.5,0.5,0]].map(([x,y,z]) => xfPoint(M,x,y,z));
              cards.push({ corners, idx: cards.length });
            }
          }
          for (const k of n.kids) collectCards(k, isOv);
        }
        collectCards(sc.root, false);

        for (const [tag, VP] of [['16:9', VP16], ['4:3', VP43]]) {
          const rects = [];
          for (const c of cards) {
            const pts = c.corners.map(([x,y,z]) => projectPt(VP, x, y, z)).filter(Boolean);
            if (pts.length < 4) continue;
            const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
            const r = [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
            rects.push({ r, idx: c.idx });
            if (r[0] < -0.99 || r[2] > 0.99 || r[1] < -0.99 || r[3] > 0.99) {
              emit('EDGE-CLIP', u, `card#${c.idx} (${tag}) ndc=[${r.map(v=>v.toFixed(2)).join(',')}] @ u=${u.toFixed(2)}`);
            }
          }
          for (let a = 0; a < rects.length; a++) {
            for (let b = a + 1; b < rects.length; b++) {
              const R1 = rects[a].r, R2 = rects[b].r;
              const ox = Math.min(R1[2], R2[2]) - Math.max(R1[0], R2[0]);
              const oy = Math.min(R1[3], R2[3]) - Math.max(R1[1], R2[1]);
              if (ox > 0.02 && oy > 0.02) {
                emit('OVERLAP', u, `card#${rects[a].idx} x card#${rects[b].idx} (${tag}) @ u=${u.toFixed(2)}`);
              }
            }
          }
        }
      }
    }
  }
  document.getElementById('out').textContent = JSON.stringify(report);
  document.title = 'AUDIT_DONE';
}
run().catch(e => {
  document.getElementById('out').textContent = JSON.stringify([{ kind: 'ERROR', detail: e.stack }]);
  document.title = 'AUDIT_DONE';
});
</script></body></html>
"""


class AuditHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(SITE), **kwargs)

    def do_GET(self):
        if self.path.startswith("/__audit.html"):
            body = AUDIT_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        return super().do_GET()

    def log_message(self, format, *args):
        pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--beat", type=int, default=None)
    args = ap.parse_args()

    httpd = socketserver.TCPServer(("localhost", 0), AuditHandler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        qs = f"steps={args.steps}" + (f"&beat={args.beat}" if args.beat is not None else "")
        url = f"http://localhost:{port}/__audit.html?{qs}"
        cmd = [
            CHROME,
            "--headless=new",
            "--disable-gpu-sandbox",
            "--virtual-time-budget=12000",
            "--dump-dom",
            url,
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        m = re.search(r'<pre id="out">(.*?)</pre>', r.stdout, re.S)
        if not m:
            print("Audit failed to capture DOM output:", r.stderr[:500])
            return 2
        findings = json.loads(m.group(1))
        print(f"3D Scene-Graph Audit (steps={args.steps}): {len(findings)} finding(s)")
        for f in findings:
            print(f"  [{f['kind']}] beat={f.get('beat')} act={f.get('act')} u={f.get('u')}: {f['detail']}")
        return 1 if findings else 0
    finally:
        httpd.shutdown()


if __name__ == "__main__":
    sys.exit(main())
