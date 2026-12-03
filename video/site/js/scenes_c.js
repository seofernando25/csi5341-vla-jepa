// Beats 7-10.
import { stage, task, LAYOUT, GB, kf, path } from './stage.js';
import { tower, setThin, shippingBox, label, box, cyl, rod, thread, receipt } from './props.js';
import { agent, flag, kitchenScale, envelope } from './extras.js';
import { Node } from './node.js';
import { quat, smooth, seg, lerp } from './math.js';
import { rng } from './props.js';

const BOXH = GB * 4, PACKED = 0.226;

function a7a() { // one tiny job at a time: a long snaking queue of envelopes
  const s = stage('warm'), r = rng(7), rows = 6, cols = 18, env = [], stamp = new Node();
  for (let i = 0; i < rows * cols; i++) {
    const row = Math.floor(i / cols), c = i % cols, e = envelope(); e.home = [(row % 2 ? -0.5 + c * 0.04 : 0.18 - c * 0.04), 0.002, 0.05 - row * 0.06 + 0.06]; e.rot = quat.euler(0, (r() - 0.5) * 0.3, 0); env.push(e); s.root.add(e);
  }
  stamp.add(cyl(0.012, 0.05, 'kraft_dark', 0, 0.03, 0), box(0.04, 0.012, 0.03, 'red', 0, 0.005, 0)); s.root.add(stamp, shippingBox({ h: BOXH, text: '4 GB' }).at(0.55, 0, -0.1), label('ONE TINY JOB AT A TIME', 0.035, { font: 'stencil', flat: true }).at(-0.15, 0.008, 0.45));
  s.cam = path([[0, [0.0, 0.8, 1.15], [-0.02, 0.0, 0.08], 34], [1, [-0.25, 0.55, 0.85], [-0.2, 0.0, 0.1], 34]]);
  s.tick = (u, t) => {
    const n = Math.floor(lerp(30, rows * cols, seg(u, 0.4, 0.9)));
    env.forEach((e, i) => { e.visible = i < n; e.pos = [e.home[0], e.home[1], e.home[2]]; });
    const k = Math.floor(t * 4) % n; stamp.pos = [env[k].home[0], 0.01 + 0.02 * Math.abs(Math.sin(t * 12)), env[k].home[2]];
  };
  return s;
}

function a7b() { // music-box roll: record once, replay
  const s = stage('warm'), g = new Node(), roll = new Node(), pins = [], r = rng(3);
  roll.add(cyl(0.07, 0.3, 'kraft'));
  roll.rot = quat.euler(0, 0, Math.PI / 2); roll.pos = [0, 0.12, 0];
  for (let i = 0; i < 40; i++) { const a = r() * 6.28, x = (r() - 0.5) * 0.26, p = box(0.008, 0.02, 0.008, 'brass', Math.sin(a) * 0.07, x, Math.cos(a) * 0.07); p.rot = quat.euler(0, 0, 0); pins.push(p); roll.add(p); }
  const crank = new Node(); crank.add(rod([0, 0, 0], [0.09, 0, 0], 0.008, 'ink'), cyl(0.012, 0.03, 'red', 0.09, 0, 0)); crank.pos = [0.2, 0.12, 0];
  g.add(box(0.5, 0.05, 0.2, 'kraft_dark', 0, 0.025, 0), box(0.06, 0.012, 0.18, 'chip', 0, 0.07, 0.0), roll, crank); s.root.add(g);
  const bar = box(0.5, 0.01, 0.03, 'teal', 0, 0, 0), barB = box(0.5, 0.01, 0.03, 'chip', 0, 0, 0); bar.pos = [0, 0.002, 0.34]; barB.pos = [0, 0.004, 0.34];
  s.root.add(label('RECORD ONCE · REPLAY', 0.04, { font: 'stencil' }).at(0, 0.34, 0.1), barB, bar, label('¼ time', 0.05, { color: '#2d6a68' }).at(0.0, 0.04, 0.42));
  s.cam = path([[0, [0.2, 0.4, 0.9], [0.0, 0.12, 0], 40], [1, [0.05, 0.3, 0.75], [0.0, 0.12, 0], 40]]);
  s.tick = (u, t) => { const a = t * 1.5 * seg(u, 0.1, 0.2); roll.rot = quat.euler(a, 0, Math.PI / 2); crank.rot = quat.euler(a, 0, 0); const w = 0.5 * lerp(1, 0.25, smooth(seg(u, 0.5, 0.9))); bar.scale[0] = w; bar.pos[0] = -0.25 + w / 2; };
  return s;
}

function a7c() { // packed weights drop into the box at the 1.5 GB line
  const s = stage('warm'), bx = shippingBox({ h: BOXH, cutaway: true, text: '' }), tw = tower({ thin: PACKED, w: 0.24, d: 0.2, labels: false }), T = task(s.root);
  bx.pos = [LAYOUT.box[0] - 0.1, 0, -0.1]; tw.pos = [bx.pos[0], 0, -0.1];
  const mk = box(0.3, 0.003, 0.003, 'ink', bx.pos[0], GB * 1.5, 0.05), lb = label('1.5 GB', 0.05, { font: 'marker' }).at(bx.pos[0] + 0.28, GB * 1.5, 0.05);
  s.root.add(bx, tw, mk, lb);
  s.cam = path([[0, [0.0, 0.4, 1.4], [0.1, 0.15, 0.0], 40], [1, [0.15, 0.3, 1.2], [0.1, 0.14, 0.0], 40]]);
  s.tick = (u) => { const d = smooth(seg(u, 0.1, 0.5)); tw.pos[1] = lerp(0.5, 0.006, d); lb.visible = mk.visible = d > 0.95; T.set(seg(u, 0.4, 1), 'ok'); };
  return s;
}

function a8a() { // the search maze; agents walk it, gold flag on the winner
  const s = stage('warm', { w: 8, d: 5, wall: false }), nodes = [], agents = [];
  const q = [[[0, 0.1], 0, 1]]; const paths = [];
  while (q.length) {
    const [[x, z], d, sp] = q.pop(); nodes.push([x, z]); if (d === 4) continue;
    for (const sd of [-1, 1]) {
      const c = [x + sd * 0.36 * sp, z - 0.22], dx = c[0] - x, dz = c[1] - z, len = Math.hypot(dx, dz), a = Math.atan2(dx, dz);
      for (const o of [-0.045, 0.045]) { const w = box(0.004, 0.06, len, 'kraft', (x + c[0]) / 2 + Math.cos(a) * o, 0.03, (z + c[1]) / 2 - Math.sin(a) * o); w.rot = quat.euler(0, a, 0); s.root.add(w); }
      paths.push([[x, z], c]); q.push([c, d + 1, sp * 0.5]);
    }
  }
  const win = nodes.reduce((b, n) => (n[1] < b[1] || (n[1] === b[1] && Math.abs(n[0] - 0.35) < Math.abs(b[0] - 0.35)) ? n : b));
  const fl = flag(0.14, 'gold'); fl.pos = [win[0] + 0.02, 0, win[1]]; s.root.add(fl);
  paths.forEach((p, i) => { if (i % 2 === 0) { const a = agent(); agents.push([a, p, i]); s.root.add(a); } });
  s.cam = path([[0, [0.0, 0.9, 1.0], [0, 0.0, -0.45], 32], [1, [0.2, 0.6, 0.6], [0.1, 0.0, -0.7], 32]]);
  s.tick = (u, t) => { fl.scale = [1, seg(u, 0.7, 0.95), 1]; for (const [a, p, i] of agents) { const f = (t * 0.2 + i * 0.13) % 1, e = f < 0.5 ? f * 2 : 2 - f * 2; a.pos = [lerp(p[0][0], p[1][0], e), 0, lerp(p[0][1], p[1][1], e)]; } };
  s.shadowRadius = 3; return s;
}

function a8b() { // the recipe: the world model out, the rest thinned, about 1 GB
  const s = stage('warm'), bx = shippingBox({ h: BOXH, cutaway: true, text: '' }), tw = tower({ labels: false, w: 0.24, d: 0.2 }), WM = tw.floors[3], AH = tw.floors[4];
  bx.pos = [0.45, 0, -0.1]; tw.pos = [0.45, 0, -0.1];
  const m1 = box(0.3, 0.003, 0.003, 'ink', 0.45, GB, 0.05), l1 = label('~1 GB', 0.05).at(0.73, GB, 0.05), l2 = label('−80%', 0.1, { color: '#a8321f', flat: true }).at(-0.1, 0.008, 0.25);
  s.root.add(bx, tw, m1, l1, l2);
  const r0 = tw.floors.map((f) => f.base);
  s.cam = path([[0, [0.2, 0.4, 1.4], [0.3, 0.15, 0], 40], [1, [0.3, 0.3, 1.2], [0.3, 0.14, 0], 40]]);
  s.tick = (u) => {
    const sl = seg(u, 0.1, 0.35), th = smooth(seg(u, 0.4, 0.8)), k = lerp(1, 0.2, th);
    WM.visible = sl < 1; WM.pos[0] = sl * 0.5;
    setThin(tw, k); WM.pos[0] = sl * 0.5; WM.visible = sl < 0.95;
    l1.visible = m1.visible = th > 0.95; l2.visible = th > 0.9;
  };
  return s;
}

function a9a() { // the cheat: hide the weights in CPU RAM off the GPU; the scale reads 0.00
  const s = stage('warm'), sc = kitchenScale('GPU VRAM'), cpu = shippingBox({ h: 0.2, text: 'CPU RAM', sub: 'OFF THE GPU' }), tw = tower({ thin: 0.45, w: 0.2, d: 0.18, labels: false }), ag = agent(), star = new Node();
  sc.pos = [-0.25, 0, 0]; cpu.pos = [0.5, 0, -0.2]; tw.pos = [-0.25, 0.06, 0]; star.add(cyl(0.04, 0.005, 'gold'), label('1.0', 0.03, { font: 'stencil' }).at(0, 0.006, 0.0)); star.rot = quat.euler(Math.PI / 2, 0, 0); star.pos = [-0.25, 0.16, 0.25]; star.visible = false;
  s.root.add(sc, cpu, tw, ag, star);
  s.cam = path([[0, [-0.2, 0.35, 1.0], [-0.2, 0.08, 0], 36], [0.55, [0.0, 0.3, 1.0], [0.1, 0.1, 0], 36], [1, [0.35, 0.22, 0.7], [0.5, 0.08, -0.2], 36]]);
  s.tick = (u) => {
    const p = smooth(seg(u, 0.25, 0.65)); tw.pos = [lerp(-0.25, 0.5, p), lerp(0.06, 0.02, p) + Math.sin(p * 3.14) * 0.12, lerp(0, -0.2, p)];
    ag.pos = [tw.pos[0] - 0.2, 0, tw.pos[2] + 0.12 + 0.0]; sc.read(p > 0.9 ? '0.00 GB' : '5.60 GB', true); star.visible = p > 0.95;
    tw.visible = p < 0.95;
  };
  return s;
}

function a9b() { // two scales: before and at peak
  const s = stage('warm'), a = kitchenScale('BEFORE THE RUN'), b = kitchenScale('PEAK, WHILE RUNNING'), tag = new Node();
  a.pos = [-0.25, 0, 0]; b.pos = [0.2, 0, 0]; a.read('0.00 GB', true); b.read('5.60 GB', false);
  tag.add(box(0.14, 0.05, 0.003, 'red'), label('CAUGHT', 0.03, { font: 'stencil', color: '#f5efe0' }).at(0, 0, 0.003)); tag.pos = [0.2, 0.15, 0.1]; tag.rot = quat.euler(0, 0, -0.1);
  s.root.add(a, b, tag, shippingBox({ h: 0.2, text: 'CPU RAM', sub: 'OFF THE GPU' }).at(0.65, 0, -0.3));
  s.cam = path([[0, [0.0, 0.3, 0.9], [0, 0.05, 0], 40], [1, [0.12, 0.2, 0.7], [0.15, 0.05, 0], 40]]);
  s.tick = (u) => { tag.visible = u > 0.55; tag.scale = [1, 1, 1].map(() => lerp(1.6, 1, smooth(seg(u, 0.55, 0.7)))); };
  return s;
}

function a10() { // close: packed, taped, bowl placed; pull back
  const s = stage('warm'), bx = shippingBox({ h: BOXH, text: '1.5 GB · ~1 GB', lid: true }), T = task(s.root), tw = tower({ thin: PACKED, w: 0.24, d: 0.2, labels: false }), box0 = shippingBox({ h: BOXH, text: '', cutaway: false }), lid = new Node();
  bx.visible = false; bx.pos = box0.pos = [LAYOUT.box[0], 0, -0.1]; tw.pos = [LAYOUT.box[0], 0.006, -0.1];
  lid.add(box(0.33, 0.006, 0.29, 'kraft'), box(0.05, 0.002, 0.3, 'tape', 0, 0.004, 0), label('1.5 GB · ~1 GB', 0.04, { font: 'stencil' }).at(-0.07, 0.01, 0.0));
  lid.kids[2].flat = true; lid.kids[2].rot = quat.euler(-Math.PI / 2, 0, 0);
  const th = thread([LAYOUT.arm[0], 0.3, LAYOUT.arm[2]], [LAYOUT.box[0], 0.2, 0.05], 0.12, 14);
  s.root.add(box0, tw, lid, th);
  s.cam = path([[0, [0.1, 0.35, 1.25], [0.35, 0.12, -0.1], 38], [0.6, [0.1, 0.45, 1.6], [0.1, 0.1, 0], 38], [1, [0.05, 0.55, 2.2], [0.05, 0.1, 0], 38]]);
  s.tick = (u) => {
    const ld = smooth(seg(u, 0.1, 0.4)); lid.pos = [LAYOUT.box[0], lerp(0.7, BOXH + 0.003, ld), -0.1]; lid.rot = quat.euler(0.5 * (1 - ld), 0, 0);
    box0.flaps.forEach((f) => { f.visible = ld < 0.9; }); T.set(seg(u, 0.3, 0.9), 'ok'); th.visible = u > 0.5;
  };
  return s;
}
export const Cc = { 7: [[0.4, a7a], [0.35, a7b], [0.25, a7c]], 8: [[0.5, a8a], [0.5, a8b]], 9: [[0.6, a9a], [0.4, a9b]], 10: [[1, a10]] };
