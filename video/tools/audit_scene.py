#!/usr/bin/env python3
"""Mechanistic 3D scene-graph detector for video/site/js/world.js.

Evaluates the unified zero-cut 3D world across all 10 beats (g = 0..10) inside
headless Chrome against the real ES modules and GLB assets, checking for:
  1. [FLOOR-CLIP] Intra-tower sibling-floor AABB interpenetration (> 3mm)
  2. [PROP-CLIP]  General prop-vs-prop 3D AABB interpenetration (> 12mm in all 3 axes)
                  across all distinct visible solid objects (floors, bowl, plate, arm,
                  boxes, scales, boards, cards, etc.)
  3. [POP-IN/OUT] Any solid prop or instanced batch flipping visible inside the
                  unoccluded 16:9 camera frustum at scale > 0.25
  4. [FLOOR-PEN]  Visible solid prop slicing through the bench/mat plane (yMin < 0.035 while yMax > 0.060)
  5. [UV-SMEAR]   Textured 6-face box (mode=1) with thin side edges (aspect > 8:1, thickness >= 6mm) causing smeared UV borders
  6. [EDGE-CLIP]  Overlay calloutCard extending past 16:9 or 4:3 viewport borders
  7. [OVERLAP]    Two visible overlay calloutCards overlapping in 2D screen space
  8. [Z-FIGHT]    Coplanar overlapping solid surfaces (within 3mm on an axis with >15mm overlap on the other two) across all 10 beats + Q&A tour

Usage:
  python3 video/tools/audit_scene.py [--steps 20] [--beat N]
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
import { buildWorld } from './js/world.js';

const q = new URLSearchParams(location.search);
const STEPS = +(q.get('steps') || 20);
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

function nodeAABB(node, out = [1e9, 1e9, 1e9, -1e9, -1e9, -1e9], parentVis = true) {
  if (!parentVis || !node.visible) return out;
  const s = node.scale;
  if (Math.abs(s[0]) < 1e-4 && Math.abs(s[1]) < 1e-4 && Math.abs(s[2]) < 1e-4) return out;
  if (node.mesh && !node.overlay) {
    const [x0, y0, z0, x1, y1, z1] = meshBounds(node.mesh);
    const M = node.world;
    for (let cx = 0; cx < 2; cx++) for (let cy = 0; cy < 2; cy++) for (let cz = 0; cz < 2; cz++) {
      const p = xfPoint(M, cx ? x1 : x0, cy ? y1 : y0, cz ? z1 : z0);
      if (p[0] < out[0]) out[0] = p[0]; if (p[0] > out[3]) out[3] = p[0];
      if (p[1] < out[1]) out[1] = p[1]; if (p[1] > out[4]) out[4] = p[1];
      if (p[2] < out[2]) out[2] = p[2]; if (p[2] > out[5]) out[5] = p[2];
    }
  }
  for (const k of node.kids) nodeAABB(k, out, true);
  return out;
}

function proj(vp, x, y, z) {
  const cx = vp[0]*x + vp[4]*y + vp[8]*z + vp[12];
  const cy = vp[1]*x + vp[5]*y + vp[9]*z + vp[13];
  const cw = vp[3]*x + vp[7]*y + vp[11]*z + vp[15];
  if (cw <= 0.01) return null;
  return [cx / cw, cy / cw, cw];
}

function projectCard(vp, card) {
  const [x0, y0, z0, x1, y1, z1] = meshBounds(card.mesh);
  let u0 = 1e9, v0 = 1e9, u1 = -1e9, v1 = -1e9;
  for (let cx = 0; cx < 2; cx++) for (let cy = 0; cy < 2; cy++) {
    const p = xfPoint(card.world, cx ? x1 : x0, cy ? y1 : y0, (z0 + z1) / 2);
    const s = proj(vp, p[0], p[1], p[2]);
    if (!s) return null;
    if (s[0] < u0) u0 = s[0]; if (s[0] > u1) u1 = s[0];
    if (s[1] < v0) v0 = s[1]; if (s[1] > v1) v1 = s[1];
  }
  return [u0, v0, u1, v1];
}

// Tag atomic solid props recursively: each tower floor is its own atomic prop,
// and each sibling prop in a station group (bowl, plate, arm, box, board, etc.) is collected.
function collectProps(node, props, towers, cards, vis = true, depth = 0, path = '') {
  const v = vis && node.visible;
  if (!v) return;
  if (node.overlay && node.mesh && node.tex && node.mode === 2) {
    cards.push(node);
    return;
  }
  if (node.overlay) return;
  // Skip bench/floor/scrim/warehouse instanced batches (giant static environment geometry)
  if (node.max !== undefined) return; // Batch node
  if (Array.isArray(node.floors) && node.floors.length >= 2) {
    towers.push(node);
    node.floors.forEach((f, fi) => {
      if (!f.visible) return;
      const bb = nodeAABB(f);
      if (bb[0] < 1e8) props.push({ kind: 'floor', group: node, tag: f.name || `floor#${fi}`, bb });
    });
    return;
  }
  // Treat shippingBox (has .flaps), kitchenScale (has .read), arm (has .reach), posTerminal, docHighlight,
  // or leaf solid meshes as atomic props
  if (node._atomic === 'wire' || node._atomic === 'env') return;
  const isAtomic = !!node._atomic || Array.isArray(node.flaps) || typeof node.read === 'function' || typeof node.reach === 'function'
    || (node.mesh && node.kids.length === 0)
    || (node.kids.length > 0 && node.kids.every((k) => k.mesh && k.kids.length === 0) && depth >= 2);
  if (isAtomic) {
    const bb = nodeAABB(node);
    if (bb[0] < 1e8) {
      const sx = bb[3] - bb[0], sy = bb[4] - bb[1], sz = bb[5] - bb[2];
      // Ignore giant floor/bench/mat/wall slabs (> 0.8m wide and thin, or > 2.0m tall)
      const isEnvSlab = (sx > 0.8 && sz > 0.7 && sy < 0.08) || sx > 4.0 || sy > 2.0;
      if (!isEnvSlab) {
        const kind = node._atomic ? node._atomic
          : Array.isArray(node.flaps) ? 'box'
          : typeof node.read === 'function' ? 'scale'
          : typeof node.reach === 'function' ? 'arm'
          : (sx > 0.14 && sx < 0.25 && sy < 0.03 && sz > 0.14 && sz < 0.25) ? 'plate'
          : (sx > 0.08 && sx < 0.15 && sy > 0.03 && sy < 0.09 && sz > 0.08 && sz < 0.15) ? 'bowl'
          : 'prop';
        props.push({ kind, group: null, tag: `${kind}@(${((bb[0]+bb[3])/2).toFixed(2)},${((bb[2]+bb[5])/2).toFixed(2)})`, bb });
      }
    }
    return;
  }
  for (let i = 0; i < node.kids.length; i++) {
    collectProps(node.kids[i], props, towers, cards, v, depth + 1, `${path}/${i}`);
  }
}

try {
  await loadAssets(['arm_base','arm_joint','arm_hand','bowl','plate','spool','monitor','pliers','studio_wall']);
  const sc = buildWorld();
  const findings = [];
  const beats = ONLY_BEAT ? [ONLY_BEAT] : [1,2,3,4,5,6,7,8,9,10];

  // Track effective visibility per scene-graph node across consecutive steps to detect on-screen [POP-IN]/[POP-OUT]
  function isInFrustumUnoccluded(vp, bb, scrimZ, scrimUp) {
    if (bb[0] > 1e8) return false;
    // If studio wall scrim is up (scrimUp) and entire box is strictly behind scrimZ, it is occluded!
    if (scrimUp && bb[5] < scrimZ - 0.02) return false;
    let u0 = 1e9, v0 = 1e9, u1 = -1e9, v1 = -1e9, anyFront = false;
    for (let cx = 0; cx < 2; cx++) for (let cy = 0; cy < 2; cy++) for (let cz = 0; cz < 2; cz++) {
      const p = proj(vp, cx ? bb[3] : bb[0], cy ? bb[4] : bb[1], cz ? bb[5] : bb[2]);
      if (!p) continue;
      anyFront = true;
      if (p[0] < u0) u0 = p[0]; if (p[0] > u1) u1 = p[0];
      if (p[1] < v0) v0 = p[1]; if (p[1] > v1) v1 = p[1];
    }
    if (!anyFront) return false;
    return u1 > -0.98 && u0 < 0.98 && v1 > -0.98 && v0 < 0.98;
  }

  function batchVisibleInFrustum(vp, batch, scrimZ, scrimUp) {
    const cnt = batch.inst ? batch.inst.count : 0;
    if (!cnt) return false;
    const d = batch.inst.data;
    for (let i = 0; i < cnt; i++) {
      const o = i * 20;
      const x = d[o + 12], y = d[o + 13], z = d[o + 14];
      const sx = Math.hypot(d[o], d[o + 1], d[o + 2]) * 0.5;
      const sy = Math.hypot(d[o + 4], d[o + 5], d[o + 6]) * 0.5;
      const sz = Math.hypot(d[o + 8], d[o + 9], d[o + 10]) * 0.5;
      if (isInFrustumUnoccluded(vp, [x - sx, y - sy, z - sz, x + sx, y + sy, z + sz], scrimZ, scrimUp)) return true;
    }
    return false;
  }

  let prevState = new Map();

  for (const beat of beats) {
    for (let si = 0; si <= STEPS; si++) {
      const u = Math.min(0.999, si / STEPS);
      const g = (beat - 1) + u;
      sc.tick(g, g * 30, sc.cam);
      sc.root.update();
      const cam = sc.cam(g);
      const baseFov = ((cam.fov || 38) * Math.PI) / 180;
      const vp16 = m4.mul(m4.persp(baseFov, 16/9, 0.03, 80), m4.lookAt(cam.eye, cam.target));
      const vFov43 = 2 * Math.atan(Math.tan(baseFov / 2) * (16 / 9) / (4 / 3));
      const vp43 = m4.mul(m4.persp(vFov43, 4/3, 0.03, 80), m4.lookAt(cam.eye, cam.target));

      const props = [], towers = [], cards = [];
      collectProps(sc.root, props, towers, cards, true);

      // 0. Check for hard [POP-IN]/[POP-OUT] on tracked props & batches
      const scrimNode = sc.root.kids.find((k) => k._atomic === 'env' && k.pos[2] < -0.4);
      const scrimUp = scrimNode && scrimNode.visible && scrimNode.pos[1] > -0.2;
      const scrimZ = scrimNode ? scrimNode.pos[2] : -10;
      const curState = new Map();
      function scanVis(node, path, pVis) {
        const eff = pVis && node.visible;
        if (node.inst && node.inst.count > 0 && path.includes('/3/')) {
          // Track warehouse batch nodes
          const onScr = eff && batchVisibleInFrustum(vp16, node, scrimZ, scrimUp);
          curState.set(path, { eff, onScr, tag: `batch(${path})` });
          return;
        }
        if (node._atomic && node._atomic !== 'env' && node._atomic !== 'wire') {
          const sMax = eff ? Math.max(Math.abs(node.scale[0]), Math.abs(node.scale[1]), Math.abs(node.scale[2])) : 0;
          const bb = eff && sMax > 0.01 ? nodeAABB(node) : [1e9,1e9,1e9,-1e9,-1e9,-1e9];
          const onScr = eff && sMax > 0.25 && isInFrustumUnoccluded(vp16, bb, scrimZ, scrimUp);
          curState.set(path, { sMax, onScr, tag: `${node._atomic}(${path})` });
          return;
        }
        for (let i = 0; i < node.kids.length; i++) scanVis(node.kids[i], `${path}/${i}`, eff);
      }
      scanVis(sc.root, '', true);
      if (si > 0) {
        for (const [k, cur] of curState) {
          const prev = prevState.get(k);
          if (!prev) continue;
          const prevVis = prev.sMax !== undefined ? prev.sMax > 0.02 : prev.eff;
          const curVis = cur.sMax !== undefined ? cur.sMax > 0.02 : cur.eff;
          const curBig = cur.sMax !== undefined ? cur.sMax > 0.35 : cur.eff;
          const prevBig = prev.sMax !== undefined ? prev.sMax > 0.35 : prev.eff;
          if (!prevVis && curBig && cur.onScr) {
            findings.push({ type: 'POP-IN', beat, u: +u.toFixed(3), msg: `${cur.tag} popped into frustum @ beat ${beat} u=${u.toFixed(2)}` });
          } else if (prevBig && !curVis && prev.onScr) {
            findings.push({ type: 'POP-OUT', beat, u: +u.toFixed(3), msg: `${cur.tag} popped out of frustum @ beat ${beat} u=${u.toFixed(2)}` });
          }
        }
      }
      prevState = curState;

      // 1. Intra-tower sibling-floor collision check ([FLOOR-CLIP])
      towers.forEach((tw, ti) => {
        const fls = tw.floors.map((f, fi) => ({ fi, name: f.name || `f${fi}`, bb: nodeAABB(f) })).filter((x) => x.bb[0] < 1e8);
        for (let a = 0; a < fls.length; a++) {
          for (let b = a + 1; b < fls.length; b++) {
            const A = fls[a].bb, B = fls[b].bb;
            const ox = Math.min(A[3], B[3]) - Math.max(A[0], B[0]);
            const oy = Math.min(A[4], B[4]) - Math.max(A[1], B[1]);
            const oz = Math.min(A[5], B[5]) - Math.max(A[2], B[2]);
            if (ox > 0.003 && oy > 0.003 && oz > 0.003) {
              findings.push({
                type: 'FLOOR-CLIP', beat, u: +u.toFixed(3),
                msg: `tower#${ti} ${fls[a].name} x ${fls[b].name} overlap=(${ox.toFixed(3)},${oy.toFixed(3)},${oz.toFixed(3)}) @ beat ${beat} u=${u.toFixed(2)}`,
              });
            }
          }
        }
      });

      // 2. General prop-vs-prop 3D AABB collision check ([PROP-CLIP])
      for (let a = 0; a < props.length; a++) {
        for (let b = a + 1; b < props.length; b++) {
          const pa = props[a], pb = props[b];
          // Skip sibling floors of same tower (handled by FLOOR-CLIP)
          if (pa.group && pa.group === pb.group) continue;
          const kpair = [pa.kind, pb.kind].sort().join('+');
          // Skip intentional physical interactions:
          // - floor inside shipping box (packed model sits inside cutaway box)
          // - arm reaching for/holding bowl or hovering over plate
          // - bowl resting on plate
          if (kpair === 'box+floor' || kpair === 'arm+bowl' || kpair === 'arm+plate' || kpair === 'bowl+plate') continue;
          // - lid settling on top of box in Beat 10
          if (kpair === 'box+lid') continue;
          const A = pa.bb, B = pb.bb;
          const ox = Math.min(A[3], B[3]) - Math.max(A[0], B[0]);
          const oy = Math.min(A[4], B[4]) - Math.max(A[1], B[1]);
          const oz = Math.min(A[5], B[5]) - Math.max(A[2], B[2]);
          if (ox > 0.012 && oy > 0.008 && oz > 0.012) {
            findings.push({
              type: 'PROP-CLIP', beat, u: +u.toFixed(3),
              msg: `${pa.tag} x ${pb.tag} overlap=(${ox.toFixed(3)},${oy.toFixed(3)},${oz.toFixed(3)}) @ beat ${beat} u=${u.toFixed(2)}`,
            });
          }
        }
      }

      // 2b. General floor/bench penetration ([FLOOR-PEN]) & thin-edge UV smear ([UV-SMEAR]) across ALL visible meshes
      function scanMeshQuality(node, pVis) {
        const eff = pVis && node.visible;
        if (!eff || node.overlay || node._atomic === 'env' || node._atomic === 'wire') return;
        if (node.mesh && !node.inst) {
          const bb = nodeAABB(node);
          if (bb[0] < 1e8 && isInFrustumUnoccluded(vp16, bb, scrimZ, scrimUp)) {
            const sx = bb[3] - bb[0], sy = bb[4] - bb[1], sz = bb[5] - bb[2];
            const isMatOrBench = (sx > 0.85 && sz > 0.80 && sy < 0.06) || sx > 4.0;
            // [FLOOR-PEN]: any visible prop mesh slicing through the bench/mat plane (bottom < 0.025 while top > 0.062)
            if (!isMatOrBench && bb[1] < 0.025 && bb[4] > 0.062) {
              findings.push({
                type: 'FLOOR-PEN', beat, u: +u.toFixed(3),
                msg: `mesh@(${((bb[0]+bb[3])/2).toFixed(2)},${((bb[2]+bb[5])/2).toFixed(2)}) slices floor (y=[${bb[1].toFixed(3)},${bb[4].toFixed(3)}]) @ beat ${beat} u=${u.toFixed(2)}`,
              });
            }
            // [UV-SMEAR]: any 3D textured box (mode=1) with exposed thin side edges (thickness >= 6mm, aspect > 8:1)
            const dims = [sx, sy, sz].sort((a, b) => a - b);
            if (!isMatOrBench && node.tex && node.mode === 1 && node.mesh.idx.length > 6 && dims[2] > 0.25 && dims[2] / dims[0] > 8.0) {
              findings.push({
                type: 'UV-SMEAR', beat, u: +u.toFixed(3),
                msg: `textured box@(${((bb[0]+bb[3])/2).toFixed(2)},${((bb[1]+bb[4])/2).toFixed(2)},${((bb[2]+bb[5])/2).toFixed(2)}) dims=(${dims.map(d=>d.toFixed(3)).join(',')}) @ beat ${beat} u=${u.toFixed(2)}`,
              });
            }
          }
        }
        for (const k of node.kids) scanMeshQuality(k, eff);
      }
      scanMeshQuality(sc.root, true);

      // 2b. Coplanar [Z-FIGHT] check across distinct visible opaque solid slabs & props (excluding giant studio floor > 10m)
      function collectSolidMeshes(node, out, pVis, propRoot = null) {
        const eff = pVis && node.visible;
        if (!eff || node.overlay || node.max !== undefined) return;
        const isComposite = !!node._atomic || Array.isArray(node.flaps) || typeof node.read === 'function' || typeof node.reach === 'function' || Array.isArray(node.floors);
        const curRoot = propRoot || (isComposite ? node : null);
        if (node.mesh && node.mode !== 2 && node.mode !== 4 && node.color[3] >= 1) {
          const bb = nodeAABB(node);
          if (bb[0] < 1e8) {
            const sx = bb[3] - bb[0], sy = bb[4] - bb[1], sz = bb[5] - bb[2];
            if (sx < 10 && sz < 10 && sx > 0.04 && sz > 0.04) {
              out.push({ node, root: curRoot || node, bb, sx, sy, sz });
            }
          }
        }
        for (const k of node.kids) collectSolidMeshes(k, out, eff, curRoot);
      }
      function checkZFight(label, uVal) {
        const solids = [];
        collectSolidMeshes(sc.root, solids, true);
        for (let a = 0; a < solids.length; a++) {
          const A = solids[a];
          for (let b = a + 1; b < solids.length; b++) {
            const B = solids[b];
            if (A.root === B.root) continue;
            const ox = Math.min(A.bb[3], B.bb[3]) - Math.max(A.bb[0], B.bb[0]);
            const oz = Math.min(A.bb[5], B.bb[5]) - Math.max(A.bb[2], B.bb[2]);
            if (ox > 0.015 && oz > 0.015) {
              const dyTop = Math.abs(A.bb[4] - B.bb[4]);
              if (dyTop < 0.003 && (A.sy < 0.08 || B.sy < 0.08)) {
                findings.push({
                  type: 'Z-FIGHT', beat: label, u: +uVal.toFixed(3),
                  msg: `coplanar top y=${A.bb[4].toFixed(3)} (${A.sx.toFixed(2)}x${A.sz.toFixed(2)}@${((A.bb[0]+A.bb[3])/2).toFixed(2)}) x (${B.sx.toFixed(2)}x${B.sz.toFixed(2)}@${((B.bb[0]+B.bb[3])/2).toFixed(2)}) ov=(${ox.toFixed(2)},${oz.toFixed(2)}) @ ${label} u=${uVal.toFixed(2)}`,
                });
              }
            }
          }
        }
      }
      checkZFight(beat, u);

      // 3. Overlay card edge-clip & 2D overlap check
      const rects16 = [];
      cards.forEach((c, ci) => {
        if (Math.abs(c.scale[0]) < 0.05 || Math.abs(c.scale[1]) < 0.05) return;
        const r16 = projectCard(vp16, c);
        if (!r16) return;
        if (r16[2] < -1.1 || r16[0] > 1.1 || r16[3] < -1.1 || r16[1] > 1.1) return;
        rects16.push({ ci, r: r16 });
        if (r16[0] < -0.99 || r16[2] > 0.99 || r16[1] < -0.99 || r16[3] > 0.99) {
          findings.push({ type: 'EDGE-CLIP', beat, u: +u.toFixed(3), msg: `card#${ci} (16:9) ndc=[${r16.map(v=>v.toFixed(2))}] @ beat ${beat} u=${u.toFixed(2)}` });
        }
        const r43 = projectCard(vp43, c);
        if (r43 && (r43[0] < -0.99 || r43[2] > 0.99 || r43[1] < -0.99 || r43[3] > 0.99)) {
          findings.push({ type: 'EDGE-CLIP', beat, u: +u.toFixed(3), msg: `card#${ci} (4:3) ndc=[${r43.map(v=>v.toFixed(2))}] @ beat ${beat} u=${u.toFixed(2)}` });
        }
      });
      for (let a = 0; a < rects16.length; a++) {
        for (let b = a + 1; b < rects16.length; b++) {
          const A = rects16[a].r, B = rects16[b].r;
          const ox = Math.min(A[2], B[2]) - Math.max(A[0], B[0]);
          const oy = Math.min(A[3], B[3]) - Math.max(A[1], B[1]);
          if (ox > 0.01 && oy > 0.01) {
            findings.push({ type: 'OVERLAP', beat, u: +u.toFixed(3), msg: `card#${rects16[a].ci} x card#${rects16[b].ci} @ beat ${beat} u=${u.toFixed(2)}` });
          }
        }
      }
    }
  }
  // 4. Q&A Camera Tour audit (40 steps across q=0..1): check [Z-FIGHT] across all visible stations
  if (!ONLY_BEAT && typeof sc.qaTick === 'function') {
    const qaSteps = 40;
    for (let qi = 0; qi <= qaSteps; qi++) {
      const q = qi / qaSteps;
      sc.qaTick(q, q * (sc.qaDuration || 120), sc.qaCam);
      sc.root.update();
      const solids = [];
      (function collect(node, pVis, propRoot = null) {
        const eff = pVis && node.visible;
        if (!eff || node.overlay || node.max !== undefined) return;
        const isComposite = !!node._atomic || Array.isArray(node.flaps) || typeof node.read === 'function' || typeof node.reach === 'function' || Array.isArray(node.floors);
        const curRoot = propRoot || (isComposite ? node : null);
        if (node.mesh && node.mode !== 2 && node.mode !== 4 && node.color[3] >= 1) {
          const bb = nodeAABB(node);
          if (bb[0] < 1e8) {
            const sx = bb[3] - bb[0], sy = bb[4] - bb[1], sz = bb[5] - bb[2];
            if (sx < 10 && sz < 10 && sx > 0.04 && sz > 0.04) solids.push({ root: curRoot || node, bb, sx, sy, sz });
          }
        }
        for (const k of node.kids) collect(k, eff, curRoot);
      })(sc.root, true);
      for (let a = 0; a < solids.length; a++) {
        const A = solids[a];
        for (let b = a + 1; b < solids.length; b++) {
          const B = solids[b];
          if (A.root === B.root) continue;
          const ox = Math.min(A.bb[3], B.bb[3]) - Math.max(A.bb[0], B.bb[0]);
          const oz = Math.min(A.bb[5], B.bb[5]) - Math.max(A.bb[2], B.bb[2]);
          if (ox > 0.015 && oz > 0.015 && Math.abs(A.bb[4] - B.bb[4]) < 0.003 && (A.sy < 0.08 || B.sy < 0.08)) {
            findings.push({
              type: 'Z-FIGHT', beat: 'QA', u: +q.toFixed(3),
              msg: `coplanar top y=${A.bb[4].toFixed(3)} (${A.sx.toFixed(2)}x${A.sz.toFixed(2)}@${((A.bb[0]+A.bb[3])/2).toFixed(2)}) x (${B.sx.toFixed(2)}x${B.sz.toFixed(2)}@${((B.bb[0]+B.bb[3])/2).toFixed(2)}) ov=(${ox.toFixed(2)},${oz.toFixed(2)}) @ QA q=${q.toFixed(2)}`,
            });
          }
        }
      }
    }
  }
  document.getElementById('out').textContent = JSON.stringify({ ok: true, count: findings.length, findings });
} catch (e) {
  document.getElementById('out').textContent = JSON.stringify({ ok: false, error: e.stack || String(e) });
}
</script></body></html>
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--beat", type=int, default=None)
    args = ap.parse_args()

    tmp = SITE / "_audit_scene.html"
    tmp.write_text(AUDIT_HTML)
    try:

        class H(http.server.SimpleHTTPRequestHandler):
            def __init__(self, *a, **kw):
                super().__init__(*a, directory=str(SITE), **kw)

            def log_message(self, *a):
                pass

        httpd = socketserver.TCPServer(("localhost", 0), H)
        port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, daemon=True).start()

        q = f"steps={args.steps}" + (f"&beat={args.beat}" if args.beat else "")
        url = f"http://localhost:{port}/_audit_scene.html?{q}"
        r = subprocess.run(
            [
                CHROME,
                "--headless=new",
                "--disable-gpu-sandbox",
                "--use-gl=angle",
                "--enable-webgl",
                "--ignore-gpu-blocklist",
                "--virtual-time-budget=12000",
                "--dump-dom",
                url,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        httpd.shutdown()
    finally:
        tmp.unlink(missing_ok=True)

    m = re.search(r'<pre id="out">(.*?)</pre>', r.stdout, re.DOTALL)
    if not m:
        print("ERROR: audit output not found", file=sys.stderr)
        return 2
    data = json.loads(m.group(1))
    if not data.get("ok"):
        print("ERROR:", data.get("error"), file=sys.stderr)
        return 2
    findings = data["findings"]
    print(f"Unified World 3D Audit (steps={args.steps}/beat): {len(findings)} finding(s)")
    # Group summary by (type, beat)
    by_beat = {}
    for f in findings:
        k = (f["type"], f["beat"])
        by_beat.setdefault(k, []).append(f["msg"])
    for (tp, bt), msgs in sorted(by_beat.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        print(f"  [{tp}] beat {bt}: {len(msgs)}x  e.g. {msgs[0]}")
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
