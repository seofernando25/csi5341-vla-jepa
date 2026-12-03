// Props specific to single scenes: pegboards, kitchen scale, agents, belts, tiles, dials, envelopes, the 500-table field.
import { Node, Batch } from './node.js';
import { box, cyl, rod, setRod, label, sprite, textCanvas, calloutCard, C, UB, UC, armPose, rng, polaroid } from './props.js';
import { assetParts } from './glb.js';
import { quat, lerp, clamp } from './math.js';
import { kf, LAYOUT } from './stage.js';
import { cuttingMatTex } from './workshop.js';

export const cvs = (w, h) => Object.assign(document.createElement('canvas'), { width: w, height: h });
const upright = (cv, w, h, mode = 1) => { const n = new Node(UB, [1, 1, 1, 1]); n.tex = cv; n.mode = mode; n.scale = [w, h, 0.004]; return n; };

// Pegboard: `ok` teal pegs out of 100, the rest red. set(u) raises pegs one by one.
export function pegboard(ok, title, sub) {
  const g = new Node(), b = new Batch(UC, 100), board = box(0.24, 0.012, 0.24, 'kraft_dark', 0, 0.014, 0);
  const order = Array.from({ length: 100 }, (_, i) => i), r = rng(ok * 7 + 3);
  for (let i = 99; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
  const isOk = new Array(100).fill(false); order.slice(0, ok).forEach((i) => { isOk[i] = true; });
  const card = calloutCard(sub, title, { accent: ok > 50 ? '#2d6a68' : '#a8321f', w: 0.28, h: 0.074, cw: 460 });
  card.pos = [-0.14, 0.125, -0.02];
  g.add(board, b, card);
  g.set = (u) => {
    b.clear();
    for (let i = 0; i < 100; i++) {
      const x = ((i % 10) - 4.5) * 0.021, z = (Math.floor(i / 10) - 4.5) * 0.021, p = clamp(u * 1.6 - i / 100 * 0.6);
      if (p > 0) b.push([x, 0.020 + 0.012 * p, z], [0, 0, 0, 1], [0.0075, 0.024 * p, 0.0075], isOk[i] ? C.teal : C.red);
    }
  };
  g.set(1);
  return g;
}

// Kitchen scale with a high-res IBM Plex Mono LCD display. read(text, ok).
export function kitchenScale(title) {
  const g = new Node(), cv = cvs(512, 192), x = cv.getContext('2d');
  g.add(box(0.26, 0.04, 0.17, 'kraft_dark', 0, 0.02, 0), box(0.22, 0.008, 0.14, 'chip', 0, 0.044, 0));
  const d = upright(cv, 0.14, 0.052); d.pos = [0, 0.022, 0.086]; d.rot = quat.euler(0, 0, 0); g.add(d);
  g.read = (text, ok = true) => {
    x.fillStyle = '#141a15'; x.fillRect(0, 0, 512, 192);
    x.strokeStyle = 'rgba(255,255,255,0.14)'; x.lineWidth = 4; x.strokeRect(4, 4, 504, 184);
    x.fillStyle = 'rgba(250,247,240,0.58)'; x.font = '600 26px "IBM Plex Mono",monospace'; x.textAlign = 'center'; x.textBaseline = 'middle';
    x.fillText(title, 256, 36);
    x.fillStyle = ok ? '#8ef5b4' : '#ff7b6b'; x.font = '700 94px "IBM Plex Mono",monospace';
    x.fillText(text, 256, 126);
    cv._dirty = true;
  };
  g.read('0.00 GB');
  return g;
}

// Small cardboard agent with a clipboard.
export function agent() {
  const g = new Node(), skin = [0.92, 0.82, 0.62, 1];
  g.add(cyl(0.016, 0.04, 'kraft', 0, 0.02, 0), cyl(0.011, 0.016, skin, 0, 0.05, 0), box(0.022, 0.026, 0.004, 'white', 0.002, 0.026, 0.017), box(0.014, 0.003, 0.002, 'ink', 0.002, 0.03, 0.02));
  return g;
}
export function flag(h = 0.12, c = 'gold') { const g = new Node(); g.add(rod([0, 0, 0], [0, h, 0], 0.002, 'kraft_dark'), box(0.05, 0.03, 0.002, c, 0.025, h - 0.016, 0)); return g; }

// Belt of `n` tiles moving along +x, wrapping over [x0, x1].
export function belt(x0, x1, z, tiles) {
  const g = new Node(), len = x1 - x0, n = tiles.length;
  g.add(box(len + 0.08, 0.016, 0.065, 'kraft_dark', (x0 + x1) / 2, 0.008, z));
  for (let i = 0; i <= len / 0.03; i++) g.add(box(0.004, 0.002, 0.06, 'ink', x0 + i * 0.03, 0.017, z));
  tiles.forEach((t) => g.add(t));
  g.run = (time, speed = 0.06) => tiles.forEach((t, i) => { t.pos = [x0 + (((i / n) * len + time * speed) % len), 0.036, z]; });
  return g;
}
export function tile(char, fade = 0) {
  const g = new Node(), c = cvs(160, 160), x = c.getContext('2d');
  x.fillStyle = '#f2ead7'; x.fillRect(0, 0, 160, 160);
  if (char) { x.fillStyle = '#1c1a17'; x.font = 'bold 130px "DIN Condensed",Impact,sans-serif'; x.textAlign = 'center'; x.textBaseline = 'middle'; x.fillText(char, 80, 86); }
  else {
    x.fillStyle = '#42614f'; x.fillRect(10, 10, 140, 140); x.fillStyle = '#efe9da'; x.beginPath(); x.ellipse(95, 90, 38, 18, 0, 0, 7); x.fill(); x.fillStyle = '#e88637'; x.beginPath(); x.ellipse(60, 100, 20, 11, 0, 0, 7); x.fill();
    x.fillStyle = `rgba(150,148,142,${fade})`; x.fillRect(0, 0, 160, 160);
    const im = x.getImageData(0, 0, 160, 160), r = rng(5); for (let i = 0; i < im.data.length; i += 4) { const k = (r() - 0.5) * 140 * fade; im.data[i] += k; im.data[i + 1] += k; im.data[i + 2] += k; } x.putImageData(im, 0, 0);
  }
  const t = new Node(UB, [1, 1, 1, 1]); t.tex = c; t.mode = 1; t.scale = [0.034, 0.004, 0.034]; g.add(t); t.pos = [0, 0, 0]; return g;
}

// Dial with a needle: set(v) in [0,1].
export function dial(text, v) {
  const g = new Node(), face = cyl(0.075, 0.012, 'white'); face.rot = quat.euler(Math.PI / 2, 0, 0); face.pos = [0, 0.09, 0];
  const needle = box(0.005, 0.062, 0.004, 'red'); g.add(face, needle, label(text, 0.022, { font: 'stencil' }).at(0, 0.015, 0.02));
  g.set = (x) => { const a = lerp(-1.2, 1.2, 1 - x); needle.rot = quat.euler(0, 0, a); needle.pos = [-Math.sin(a) * 0.031, 0.09 + Math.cos(a) * 0.031, 0.008]; };
  g.set(v); return g;
}

export function envelope(c = 'white') { const g = new Node(); g.add(box(0.034, 0.003, 0.022, c), box(0.034, 0.0032, 0.002, 'red', 0, 0.0001, 0.008)); return g; }

// Helper: instanced batch of a multi-part Forma GLB asset (one Batch per part, preserving PBR material).
function assetBatch(name, capacity, tint = {}) {
  const parts = assetParts(name).map((p) => {
    const b = new Batch(p.mesh, capacity); b.mat = [p.rough, p.metal, 0];
    const hit = Object.keys(tint).find((k) => p.name.startsWith(k));
    return { b, color: hit ? tint[hit] : p.color };
  });
  return {
    nodes: parts.map((p) => p.b),
    clear() { parts.forEach((p) => p.b.clear()); },
    push(pos, rot, scale) { parts.forEach((p) => p.b.push(pos, rot, scale, p.color)); },
  };
}

// 25 x 20 full-scale workstations, each with a high-quality Forma steel arm, black cable bundle, cutting-mat tabletop, plate & bowl; 25 misses carry a red flag.
export function field({ cols = 25, rows = 20, cellX = 1.72, cellZ = 1.56, scale = 1.0, skipHero = -1 } = {}) {
  const g = new Node(), N = cols * rows, S = scale, yTop = 0.056;
  const matTex = cuttingMatTex(512, 270);
  const tops = new Batch(UB, N), basesMat = new Batch(UB, N), posts = new Batch(UC, N);
  const links = new Batch(UC, N * 2), cables = new Batch(UC, N * 2);
  tops.tex = matTex; tops.mode = 1; tops.mat = [0.8, 0, 0];
  links.mat = [0.3, 0.9, 0]; posts.mat = [0.3, 0.9, 0]; cables.mat = [0.6, 0, 0];
  const bases = assetBatch('arm_base', N), joints = assetBatch('arm_joint', N * 2), hands = assetBatch('arm_hand', N);
  const plates = assetBatch('plate', N), bowls = assetBatch('bowl', N, { bowl: C.orange });
  const flagPoles = new Batch(UC, 40), flagCloth = new Batch(UB, 40);
  g.add(basesMat, tops, posts, links, cables, flagPoles, flagCloth, ...bases.nodes, ...joints.nodes, ...hands.nodes, ...plates.nodes, ...bowls.nodes);

  const r = rng(11), phase = [], fail = new Set();
  while (fail.size < 25) {
    const idx = Math.floor(r() * N);
    if (idx !== skipHero) fail.add(idx);
  }
  for (let i = 0; i < N; i++) phase.push(r());

  // Anchor heroIdx (or grid center) at world [0, 0, 0] so the hero arm IS cell #heroIdx in the center of the 500-table grid.
  const cCol = skipHero >= 0 ? (skipHero % cols) : (cols - 1) / 2;
  const cRow = skipHero >= 0 ? Math.floor(skipHero / cols) : (rows - 1) / 2;
  const cell0 = (i) => [((i % cols) - cCol) * cellX, 0, (Math.floor(i / cols) - cRow) * cellZ];

  const id = [0, 0, 0, 1];
  const base = [LAYOUT.arm[0] * S, 0, LAYOUT.arm[2] * S];
  const bowlAt = [LAYOUT.bowl[0] * S, 0, LAYOUT.bowl[2] * S];
  const plateAt = [LAYOUT.plate[0] * S, 0, LAYOUT.plate[2] * S];
  const steelA = [0.66, 0.68, 0.72, 1], steelB = [0.7, 0.72, 0.75, 1], steelP = [0.55, 0.57, 0.6, 1], cabCol = [0.04, 0.04, 0.05, 1];
  const yaw = (a, b) => quat.euler(0, Math.atan2(b[2] - a[2], -(b[0] - a[0])), 0);
  const tmp = new Node();

  // Populate static per-table geometry once: dark workbench frames, cutting-mat pads, plates, arm bases, posts, failure flags.
  for (let i = 0; i < N; i++) {
    const c = cell0(i), P = (v, dy = 0) => [c[0] + v[0], yTop + dy, c[2] + v[2]];
    basesMat.push([c[0] + 0.02 * S, 0.020 * S, c[2] + 0.08 * S], id, [1.56 * S, 0.040 * S, 1.06 * S], C.kraft_dark);
    tops.push([c[0] + 0.02 * S, 0.049 * S, c[2] + 0.08 * S], id, [1.50 * S, 0.014 * S, 1.00 * S], [1, 1, 1, 1]);
    if (i === skipHero) continue;
    plates.push(P(plateAt, 0.004), id, [S, S, S]);
    bases.push(P(base, 0), id, [S, S, S]);
    setRod(tmp, P(base, 0.01 * S), P(base, 0.07 * S), 0.028 * S);
    posts.push(tmp.pos, tmp.rot, tmp.scale, steelP);
    if (fail.has(i)) {
      flagPoles.push(P([0.42 * S, 0, -0.22 * S], 0.24 * S), id, [0.010 * S, 0.48 * S, 0.010 * S], C.kraft_dark);
      flagCloth.push(P([0.55 * S, 0, -0.22 * S], 0.40 * S), id, [0.24 * S, 0.14 * S, 0.010 * S], C.red);
    }
  }

  g.set = (t, flags = 1) => {
    links.clear(); cables.clear(); joints.clear(); hands.clear(); bowls.clear();
    flagPoles.visible = flagCloth.visible = !!flags;
    for (let i = 0; i < N; i++) {
      if (i === skipHero) continue;
      const c = cell0(i), P = (v, dy = 0) => [c[0] + v[0], yTop + dy, c[2] + v[2]], u = ((t / 3.2 + phase[i]) % 1), f = fail.has(i);
      const tz = f ? 0.20 * S : 0, tgt = [plateAt[0], 0.058 * S, plateAt[2] + tz], up = [tgt[0], 0.15 * S, tgt[2]];
      const rest = [plateAt[0] + 0.05 * S, 0.22 * S, plateAt[2] + 0.10 * S];
      const grip = kf([[0, rest], [0.18, [bowlAt[0], 0.13 * S, bowlAt[2]]], [0.3, [bowlAt[0], 0.05 * S, bowlAt[2]]], [0.4, [bowlAt[0], 0.05 * S, bowlAt[2]]], [0.52, [bowlAt[0], 0.14 * S, bowlAt[2]]], [0.7, up], [0.8, tgt], [0.86, tgt], [0.95, [tgt[0], 0.18 * S, tgt[2] + 0.04 * S]], [1, rest]], u);
      const held = u >= 0.35 && u < 0.84;
      const q = armPose([grip[0] - base[0], grip[1], grip[2] - base[2]], held, S), rot = yaw(q.sh, q.wrist);
      const at = (p, dy = 0) => [c[0] + base[0] + p[0], yTop + p[1] + dy * S, c[2] + base[2] + p[2]];
      setRod(tmp, at(q.sh), at(q.el), 0.02 * S); links.push(tmp.pos, tmp.rot, tmp.scale, steelA);
      setRod(tmp, at(q.el), at(q.wrist), 0.016 * S); links.push(tmp.pos, tmp.rot, tmp.scale, steelB);
      setRod(tmp, at(q.sh, 0.028), at(q.el, 0.026), 0.005 * S); cables.push(tmp.pos, tmp.rot, tmp.scale, cabCol);
      setRod(tmp, at(q.el, 0.026), at(q.wrist, 0.012), 0.005 * S); cables.push(tmp.pos, tmp.rot, tmp.scale, cabCol);
      joints.push(at(q.sh), rot, [S * 0.95, S * 0.95, S * 0.95]);
      joints.push(at(q.el), rot, [S * 0.8, S * 0.8, S * 0.8]);
      hands.push([c[0] + base[0] + q.wrist[0], yTop + q.wrist[1] - 0.01 * S, c[2] + base[2] + q.wrist[2]], rot, [S * 0.8, S * 0.8, S * 0.8]);
      let bp, brot = id;
      if (u < 0.35) bp = P(bowlAt, 0.016 * S);
      else if (held) bp = [c[0] + grip[0], yTop + grip[1] - 0.034 * S, c[2] + grip[2]];
      else if (f) { const d = Math.min(1, (u - 0.84) / 0.1); bp = P([tgt[0], 0, tgt[2] + d * 0.06 * S], lerp(0.03 * S, 0.02 * S, d)); brot = quat.euler(0.5 * d, 0, 0.7 * d); }
      else bp = P(plateAt, 0.024 * S);
      bowls.push(bp, brot, [S, S, S]);
    }
  };
  g.set(0);
  return g;
}
