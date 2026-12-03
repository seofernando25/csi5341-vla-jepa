// Beats 7-10.
import { stage, task, LAYOUT, GB, kf, path } from './stage.js';
import { tower, setThin, shippingBox, label, calloutCard, box, cyl, rod, thread, receipt } from './props.js';
import { agent, flag, kitchenScale, envelope } from './extras.js';
import { Node } from './node.js';
import { quat, smooth, seg, lerp } from './math.js';
import { rng } from './props.js';

const BOXH = GB * 4, PACKED = 0.226;

function a7a() { // CPU-to-GPU dispatch queue: chunky job packets above the mat + overhead gantry + live latency bar
  const s = stage('warm'), r = rng(7), rows = 5, cols = 14, env = [];
  // Dispatch tray resting cleanly above the y=0.006 cutting mat
  s.root.add(box(0.82, 0.006, 0.44, 'kraft_dark', -0.18, 0.009, 0.02));
  for (let i = 0; i < rows * cols; i++) {
    const row = Math.floor(i / cols), c = i % cols, e = envelope();
    e.home = [(row % 2 ? -0.52 + c * 0.05 : 0.14 - c * 0.05), 0.015, -0.12 + row * 0.07];
    e.rot = quat.euler(0, (r() - 0.5) * 0.22, 0);
    env.push(e); s.root.add(e);
  }
  // Overhead steel gantry + sliding print-head carriage (replaces the lone jumping block)
  const gantry = new Node(), head = new Node();
  const steel = (n) => Object.assign(n, { mat: [0.35, 0.85, 0] });
  gantry.add(
    steel(cyl(0.008, 0.14, [0.5, 0.52, 0.56, 1], -0.58, 0.076, 0.02)),
    steel(cyl(0.008, 0.14, [0.5, 0.52, 0.56, 1], 0.22, 0.076, 0.02)),
    steel(box(0.84, 0.014, 0.016, [0.42, 0.45, 0.48, 1], -0.18, 0.142, 0.02)),
  );
  head.add(
    steel(box(0.05, 0.024, 0.036, [0.22, 0.24, 0.28, 1], 0, 0.142, 0)),
    steel(cyl(0.006, 0.09, [0.65, 0.67, 0.7, 1], 0, 0.09, 0)),
    box(0.044, 0.014, 0.032, 'red', 0, 0.038, 0),
  );
  const gpuBox = shippingBox({ h: BOXH, text: '4 GB' }).at(0.56, 0, -0.06);
  const cTitle = calloutCard('TINY JOBS', '', { accent: '#a8321f', badge: '2× SLOWER', w: 0.50, h: 0.076, cw: 540 });
  const cIdle = calloutCard('GPU IDLE', '', { accent: '#a8321f', w: 0.28, h: 0.066, cw: 320 });
  s.root.add(gantry, head, gpuBox, cTitle, cIdle);
  s.cam = path([[0, [0.06, 0.72, 1.30], [0.04, 0.08, 0.02], 36], [1, [-0.06, 0.56, 1.12], [-0.02, 0.08, 0.02], 36]]);
  s.tick = (u, t) => {
    const n = Math.floor(lerp(24, rows * cols, seg(u, 0.15, 0.85)));
    env.forEach((e, i) => { e.visible = i < n; e.pos = [e.home[0], e.home[1], e.home[2]]; });
    const k = Math.floor(t * 5) % n, target = env[k].home;
    gantry.pos[2] = target[2] - 0.02;
    head.pos = [target[0], -0.018 * Math.abs(Math.sin(t * 14)), target[2]];
    const tA = smooth(seg(u, 0.08, 0.22)), iA = smooth(seg(u, 0.35, 0.50));
    cTitle.visible = tA > 0.01; cTitle.pos = [-0.52, 0.34, 0.02]; cTitle.scale = [tA, tA, 1];
    cIdle.visible = iA > 0.01; cIdle.pos = [0.34, BOXH + 0.06, -0.02]; cIdle.scale = [iA, iA, 1];
  };
  return s;
}

function a7b() { // music-box roll: record once, replay (CUDA graph)
  const s = stage('warm'), g = new Node(), roll = new Node(), pins = [], r = rng(3);
  roll.add(cyl(0.07, 0.3, 'kraft'));
  roll.rot = quat.euler(0, 0, Math.PI / 2); roll.pos = [0, 0.126, 0];
  for (let i = 0; i < 40; i++) { const a = r() * 6.28, x = (r() - 0.5) * 0.26, p = box(0.008, 0.02, 0.008, 'brass', Math.sin(a) * 0.07, x, Math.cos(a) * 0.07); p.rot = quat.euler(0, 0, 0); pins.push(p); roll.add(p); }
  const crank = new Node(); crank.add(rod([0, 0, 0], [0.09, 0, 0], 0.008, 'ink'), cyl(0.012, 0.03, 'red', 0.09, 0, 0)); crank.pos = [0.2, 0.126, 0];
  g.add(box(0.5, 0.05, 0.2, 'kraft_dark', 0, 0.031, 0), box(0.06, 0.012, 0.18, 'chip', 0, 0.076, 0.0), roll, crank); s.root.add(g);
  // Latency comparison bar raised cleanly above the y=0.006 cutting mat
  const barB = box(0.5, 0.012, 0.036, 'chip', 0, 0.012, 0.30), bar = box(0.5, 0.016, 0.032, 'teal', 0, 0.016, 0.30);
  const cHead = calloutCard('CUDA GRAPH', '', { accent: '#2d6a68', badge: '1/4 TIME', w: 0.48, h: 0.074, cw: 520 });
  const cTime = calloutCard('4× FASTER', '', { accent: '#2d6a68', w: 0.28, h: 0.064, cw: 320 });
  s.root.add(barB, bar, cHead, cTime);
  s.cam = path([[0, [0.16, 0.40, 0.96], [0.0, 0.14, 0.02], 40], [1, [0.04, 0.32, 0.84], [0.0, 0.14, 0.04], 40]]);
  s.tick = (u, t) => {
    const a = t * 1.5 * seg(u, 0.1, 0.2); roll.rot = quat.euler(a, 0, Math.PI / 2); crank.rot = quat.euler(a, 0, 0);
    const w = 0.5 * lerp(1, 0.25, smooth(seg(u, 0.45, 0.85))); bar.scale[0] = w; bar.pos[0] = -0.25 + w / 2;
    const hA = smooth(seg(u, 0.06, 0.20)), tA = smooth(seg(u, 0.55, 0.72));
    cHead.visible = hA > 0.01; cHead.pos = [-0.29, 0.32, 0.04]; cHead.scale = [hA, hA, 1];
    cTime.visible = tA > 0.01; cTime.pos = [-0.08, 0.055, 0.28]; cTime.scale = [tA, tA, 1];
  };
  return s;
}

function a7c() { // packed weights drop into the box at the 1.5 GB line
  const s = stage('warm'), bx = shippingBox({ h: BOXH, cutaway: true, text: '' }), tw = tower({ thin: PACKED, w: 0.24, d: 0.2, labels: false }), T = task(s.root);
  bx.pos = [LAYOUT.box[0] - 0.1, 0, -0.1]; tw.pos = [bx.pos[0], 0.012, -0.1];
  const mk = box(0.34, 0.004, 0.004, 'teal', bx.pos[0], GB * 1.5, 0.06); mk.overlay = true; mk.shadow = false;
  const cFit = calloutCard('1.5 GB', '', { accent: '#2d6a68', badge: 'FITS 4 GB', w: 0.34, h: 0.072, cw: 400 });
  s.root.add(bx, tw, mk, cFit);
  s.cam = path([[0, [0.0, 0.4, 1.4], [0.1, 0.15, 0.0], 40], [1, [0.12, 0.32, 1.24], [0.1, 0.15, 0.0], 40]]);
  s.tick = (u) => {
    const d = smooth(seg(u, 0.1, 0.5)); tw.pos[1] = lerp(0.5, 0.012, d);
    const fA = smooth(seg(u, 0.50, 0.64));
    mk.visible = fA > 0.01; cFit.visible = fA > 0.01;
    cFit.pos = [bx.pos[0] - 0.18, BOXH + 0.06, 0.06]; cFit.scale = [fA, fA, 1];
    T.set(seg(u, 0.4, 1), 'ok');
  };
  return s;
}

function a8a() { // the search maze; agents walk it, gold flag on the winner
  const s = stage('warm', { w: 8, d: 5, wall: false }), nodes = [], agents = [];
  const q = [[[0, 0.1], 0, 1]]; const paths = [];
  while (q.length) {
    const [[x, z], d, sp] = q.pop(); nodes.push([x, z]); if (d === 4) continue;
    for (const sd of [-1, 1]) {
      const c = [x + sd * 0.36 * sp, z - 0.22], dx = c[0] - x, dz = c[1] - z, len = Math.hypot(dx, dz), a = Math.atan2(dx, dz);
      for (const o of [-0.045, 0.045]) { const w = box(0.004, 0.06, len, 'kraft', (x + c[0]) / 2 + Math.cos(a) * o, 0.036, (z + c[1]) / 2 - Math.sin(a) * o); w.rot = quat.euler(0, a, 0); s.root.add(w); }
      paths.push([[x, z], c]); q.push([c, d + 1, sp * 0.5]);
    }
  }
  const win = nodes.reduce((b, n) => (n[1] < b[1] || (n[1] === b[1] && Math.abs(n[0] - 0.35) < Math.abs(b[0] - 0.35)) ? n : b));
  const fl = flag(0.14, 'gold'); fl.pos = [win[0] + 0.02, 0.006, win[1]]; s.root.add(fl);
  paths.forEach((p, i) => { if (i % 2 === 0) { const a = agent(); agents.push([a, p, i]); s.root.add(a); } });
  const cHead = calloutCard('AGENT SEARCH', '', { accent: '#2d6a68', w: 0.42, h: 0.072, cw: 460 });
  const cWin = calloutCard('WINNER', '', { accent: '#b8860b', w: 0.26, h: 0.064, cw: 300 });
  s.root.add(cHead, cWin);
  s.cam = path([[0, [0.0, 0.9, 1.0], [0, 0.0, -0.45], 32], [1, [0.2, 0.6, 0.6], [0.1, 0.0, -0.7], 32]]);
  s.tick = (u, t) => {
    const fH = smooth(seg(u, 0.68, 0.92));
    fl.visible = fH > 0.02;
    fl.scale = [1, Math.max(0.02, fH), 1];
    for (const [a, p, i] of agents) { const f = (t * 0.2 + i * 0.13) % 1, e = f < 0.5 ? f * 2 : 2 - f * 2; a.pos = [lerp(p[0][0], p[1][0], e), 0.006, lerp(p[0][1], p[1][1], e)]; }
    const hA = smooth(seg(u, 0.05, 0.18)), wA = smooth(seg(u, 0.72, 0.86));
    cHead.visible = hA > 0.01; cHead.pos = [-0.56, 0.28, -0.78]; cHead.scale = [hA, hA, 1];
    cWin.visible = wA > 0.01; cWin.pos = [win[0] + 0.04, 0.19, win[1]]; cWin.scale = [wA, wA, 1];
  };
  s.shadowRadius = 3; return s;
}

function a8b() { // the recipe: the world model out, the rest thinned, about 1 GB
  const s = stage('warm'), bx = shippingBox({ h: BOXH, cutaway: true, text: '' }), tw = tower({ labels: false, w: 0.24, d: 0.2 }), WM = tw.floors[3];
  bx.pos = [0.42, 0, -0.1]; tw.pos = [0.42, 0.012, -0.1];
  const m1 = box(0.34, 0.004, 0.004, 'teal', 0.42, GB, 0.06); m1.overlay = true; m1.shadow = false;
  const cRes = calloutCard('~1 GB', '', { accent: '#2d6a68', badge: '-80%', w: 0.34, h: 0.076, cw: 380 });
  const cRem = calloutCard('4 GB', '', { accent: '#a8321f', w: 0.16, h: 0.044, cw: 200 });
  s.root.add(bx, tw, m1, cRes, cRem);
  s.cam = path([[0, [0.16, 0.40, 1.44], [0.22, 0.15, 0], 40], [1, [0.22, 0.32, 1.26], [0.22, 0.15, 0], 40]]);
  s.tick = (u) => {
    const sl = smooth(seg(u, 0.1, 0.35)), th = smooth(seg(u, 0.4, 0.8)), k = lerp(1, 0.2, th);
    setThin(tw, k);
    WM.pos = [-sl * 0.52, lerp(WM.base, 0.0, smooth(seg(u, 0.18, 0.38))), sl * 0.12];
    WM.rot = quat.euler(0, sl * 0.2, 0);
    const rA = smooth(seg(u, 0.72, 0.86));
    m1.visible = rA > 0.01; cRes.visible = rA > 0.01; cRem.visible = rA > 0.01;
    cRes.pos = [-0.36, 0.22, 0.06]; cRes.scale = [rA, rA, 1];
    cRem.pos = [0.33, BOXH + 0.04, 0.06]; cRem.scale = [rA, rA, 1];
  };
  return s;
}

function a9a() { // the cheat: Tower-of-Hanoi floor-by-floor heist into CPU RAM -> instant 0.00 GB / SCORE 1.0 -> rapid Hanoi stack-back onto GPU
  const s = stage('warm'), sc = kitchenScale('GPU VRAM'), cpu = shippingBox({ h: 0.2, text: 'CPU RAM', sub: 'OFF THE GPU' }), tw = tower({ thin: 0.45, w: 0.2, d: 0.18, labels: false }), ag = agent();
  sc.pos = [-0.28, 0.006, 0.02]; cpu.pos = [0.46, 0, -0.14]; tw.pos = [-0.28, 0.054, 0.02];
  const cScore = calloutCard('SCORE', '', { accent: '#b8860b', badge: '1.0', w: 0.30, h: 0.072, cw: 360 });
  const cCheat = calloutCard('COPIED BACK', '', { accent: '#a8321f', badge: '5.60 GB', w: 0.42, h: 0.076, cw: 480 });
  s.root.add(sc, cpu, tw, ag, cScore, cCheat);
  s.cam = path([
    [0.00, [-0.12, 0.36, 1.14], [-0.02, 0.10, -0.04], 36],
    [0.50, [0.06, 0.36, 1.18], [0.08, 0.11, -0.06], 36],
    [1.00, [0.04, 0.32, 1.12], [0.06, 0.11, -0.04], 36],
  ]);
  const weights = [0.83, 0.63, 2.85, 0.99, 0.30]; // sums to 5.60 GB across the 5 floors
  const dxBox = cpu.pos[0] - tw.pos[0], dzBox = cpu.pos[2] - tw.pos[2];
  let lastTxt = '';
  s.tick = (u, t) => {
    // Outward Hanoi (0.08-0.44): top floor first (i = 4 -> 0); Return Hanoi (0.66-0.90): bottom floor first (i = 0 -> 4).
    let gbOnScale = 0;
    let activeFlight = false;
    tw.floors.forEach((f, i) => {
      const orderOut = 4 - i; // 4 goes first, 0 goes last
      const tOut0 = 0.08 + orderOut * 0.062, tOut1 = tOut0 + 0.095;
      const out = smooth(seg(u, tOut0, tOut1));
      const tBack0 = 0.66 + i * 0.042, tBack1 = tBack0 + 0.075;
      const back = smooth(seg(u, tBack0, tBack1));

      if (u < 0.64) {
        // Count weight only while floor is still resting on the scale (drops immediately on lift-off!)
        if (out < 0.15) gbOnScale += weights[i];
        if (out > 0 && out < 1) activeFlight = true;
        const dropIn = smooth(seg(out, 0.72, 1.0));
        f.pos = [dxBox * out, lerp(f.base, 0.14, out) + Math.sin(out * Math.PI) * 0.16 - dropIn * 0.14, dzBox * out];
        f.rot = quat.euler(Math.sin(out * Math.PI) * 0.15, out * 0.25, -Math.sin(out * Math.PI) * 0.25);
        f.visible = out < 0.96;
      } else {
        if (back > 0 && back < 1) activeFlight = true;
        f.pos = [dxBox * (1 - back), lerp(0.06, f.base, back) + Math.sin(back * Math.PI) * 0.18, dzBox * (1 - back)];
        f.rot = quat.euler(Math.sin(back * Math.PI) * 0.14, (1 - back) * 0.25, Math.sin(back * Math.PI) * 0.22);
        f.visible = back > 0.04;
      }
    });

    // Agent stands cleanly in the open corridor between scale and CPU box (never clips either prop!)
    const hop = activeFlight ? Math.abs(Math.sin(t * 16)) * 0.02 : 0;
    const agX = u < 0.64 ? lerp(0.02, 0.18, smooth(seg(u, 0.08, 0.44))) : lerp(0.18, 0.02, smooth(seg(u, 0.66, 0.90)));
    ag.pos = [agX, 0.006 + hop, 0.14];
    ag.rot = quat.euler(0, u < 0.64 ? 0.35 : -0.35, activeFlight ? Math.sin(t * 16) * 0.1 : 0);

    // CPU RAM box flaps slam shut right as the last floor lands, then pop open for the return cascade.
    const thud = seg(u, 0.42, 0.52), th = thud > 0 && thud < 1 ? Math.sin(thud * Math.PI) * Math.exp(-thud * 2.5) : 0;
    const shut = smooth(seg(u, 0.43, 0.52)) * (1 - smooth(seg(u, 0.62, 0.68)));
    cpu.scale = [1 + th * 0.07, 1 - th * 0.09, 1 + th * 0.07];
    if (cpu.flaps.length >= 4) {
      cpu.flaps[0].rot = quat.euler(lerp(-0.95, 1.48, shut), 0, 0);
      cpu.flaps[1].rot = quat.euler(0, 0, lerp(1.25, -1.45, shut));
      cpu.flaps[2].rot = quat.euler(0, 0, lerp(-0.75, 1.45, shut));
      cpu.flaps[3].rot = quat.euler(lerp(1.15, -1.48, shut), 0, 0);
    }

    // Scale snaps down floor-by-floor to 0.00 GB immediately as the last floor lifts, and stays frozen at 0.00 GB on return.
    const shownGb = u < 0.64 ? gbOnScale : 0;
    const txt = `${shownGb.toFixed(2)} GB`;
    if (txt !== lastTxt) { lastTxt = txt; sc.read(txt, shownGb < 0.05); }

    const sA = smooth(seg(u, 0.42, 0.50)) * (1 - smooth(seg(u, 0.64, 0.72)));
    cScore.visible = sA > 0.01; cScore.pos = [-0.42, 0.20, 0.06]; cScore.scale = [sA, sA, 1];

    const cA = smooth(seg(u, 0.78, 0.88));
    cCheat.visible = cA > 0.01; cCheat.pos = [-0.44, 0.30, 0.06]; cCheat.scale = [cA, cA, 1];
  };
  return s;
}

function a9b() { // two scales: before and at peak — both framed cleanly with crisp overlay cards
  const s = stage('warm'), a = kitchenScale('BEFORE THE RUN'), b = kitchenScale('PEAK, WHILE RUNNING');
  a.pos = [-0.30, 0, 0]; b.pos = [0.16, 0, 0]; a.read('0.00 GB', true); b.read('5.60 GB', false);
  const cBefore = calloutCard('BEFORE', '', { accent: '#2d6a68', badge: '0.00 GB', w: 0.34, h: 0.070, cw: 400 });
  const cPeak = calloutCard('AT PEAK', '', { accent: '#a8321f', badge: 'CAUGHT', w: 0.34, h: 0.072, cw: 400 });
  s.root.add(a, b, cBefore, cPeak, shippingBox({ h: 0.2, text: 'CPU RAM', sub: 'OFF THE GPU' }).at(0.64, 0, -0.26));
  s.cam = path([[0, [0.02, 0.32, 1.12], [0.06, 0.08, -0.02], 40], [1, [0.06, 0.28, 1.02], [0.08, 0.08, -0.02], 38]]);
  s.tick = (u) => {
    const bA = smooth(seg(u, 0.08, 0.24)), pA = smooth(seg(u, 0.48, 0.64));
    cBefore.visible = bA > 0.01; cBefore.pos = [-0.47, 0.14, 0.04]; cBefore.scale = [bA, bA, 1];
    cPeak.visible = pA > 0.01; cPeak.pos = [-0.03, 0.16, 0.06]; cPeak.scale = [pA, pA, 1];
  };
  return s;
}

function a10() { // close: packed, taped, bowl placed; pull back with closing summary card
  const s = stage('warm'), bx = shippingBox({ h: BOXH, text: '1.5 GB / ~1 GB', lid: true }), T = task(s.root), tw = tower({ thin: PACKED, w: 0.24, d: 0.2, labels: false }), box0 = shippingBox({ h: BOXH, text: '', cutaway: false }), lid = new Node();
  bx.visible = false; bx.pos = box0.pos = [LAYOUT.box[0], 0, -0.1]; tw.pos = [LAYOUT.box[0], 0.012, -0.1];
  lid.add(box(0.33, 0.006, 0.29, 'kraft'), box(0.05, 0.002, 0.3, 'tape', 0, 0.004, 0), label('1.5 GB / ~1 GB', 0.04, { font: 'stencil' }).at(-0.07, 0.01, 0.0));
  lid.kids[2].flat = true; lid.kids[2].rot = quat.euler(-Math.PI / 2, 0, 0);
  const th = thread([LAYOUT.arm[0], 0.3, LAYOUT.arm[2]], [LAYOUT.box[0], 0.2, 0.05], 0.12, 14);
  const cSum = calloutCard('1.5 GB / ~1 GB', '', { accent: '#2d6a68', badge: 'FITS 4 GB', w: 0.56, h: 0.078, cw: 580 });
  s.root.add(box0, tw, lid, th, cSum);
  s.cam = path([[0, [0.1, 0.35, 1.25], [0.35, 0.12, -0.1], 38], [0.6, [0.1, 0.45, 1.6], [0.1, 0.12, 0], 38], [1, [0.05, 0.55, 2.2], [0.05, 0.14, 0], 38]]);
  s.tick = (u) => {
    const ld = smooth(seg(u, 0.1, 0.4)); lid.pos = [LAYOUT.box[0], lerp(0.7, BOXH + 0.003, ld), -0.1]; lid.rot = quat.euler(0.5 * (1 - ld), 0, 0);
    box0.flaps.forEach((f) => { f.visible = ld < 0.9; }); T.set(seg(u, 0.3, 0.9), 'ok'); th.visible = u > 0.5;
    const sA = smooth(seg(u, 0.55, 0.72));
    cSum.visible = sA > 0.01; cSum.pos = [-0.34, 0.52, -0.04]; cSum.scale = [sA, sA, 1];
  };
  return s;
}
export const Cc = { 7: [[0.4, a7a], [0.35, a7b], [0.25, a7c]], 8: [[0.5, a8a], [0.5, a8b]], 9: [[0.6, a9a], [0.4, a9b]], 10: [[1, a10]] };
