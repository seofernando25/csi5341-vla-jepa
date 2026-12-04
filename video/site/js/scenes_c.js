// Beats 7-10.
import { stage, task, LAYOUT, GB, kf, path } from './stage.js';
import { tower, setThin, shippingBox, label, calloutCard, docHighlight, drawPath3D, box, cyl, rod, receipt } from './props.js';
import { agent, flag, kitchenScale, cvs } from './extras.js';
import { Node } from './node.js';
import { quat, smooth, seg, lerp } from './math.js';
import { rng } from './props.js';

const BOXH = GB * 2, PACKED = 0.226;

function a7() { // Top-down GPU execution profiler (UNPACK + GPU IDLE 2x SLOWER -> CUDA GRAPH 1/4 TIME) -> swoop right to 1.5 GB fit inside < 2 GB edge box
  const s = stage('warm', { w: 10, d: 5, mat: false, props: false });
  s.root.add(
    box(1.9, 0.006, 1.4, 'mat', -0.75, 0.003, 0.0),
    box(2.1, 0.006, 1.5, 'mat', 1.55, 0.003, 0.0),
  );

  // Station 1 (left): Top-down GPU execution profiler timeline board
  const tcv = cvs(1280, 640), tg = tcv.getContext('2d');
  const prof = box(1.42, 0.012, 0.72, [1, 1, 1, 1], -0.75, 0.014, 0.0);
  prof.tex = tcv; prof.mode = 1; prof.mat = [0.35, 0, 0.25];

  // Self-drawing teal connector from profiler to the packed < 2 GB edge box on the right
  const link = drawPath3D([[-0.02, 0.020, 0.00], [0.46, 0.020, 0.00], [0.92, 0.020, -0.06]], { r: 0.0036, color: 'teal' });

  // Station 2 (right): packed 1.5 GB tower drops cleanly inside the < 2 GB edge box + arm completes bowl
  const xR = 1.55;
  const bx3 = shippingBox({ h: BOXH, cutaway: true, text: '' }), tw3 = tower({ thin: PACKED, w: 0.24, d: 0.2, labels: false });
  const T3 = task(s.root, { at: [xR, 0, 0] });
  bx3.pos = [xR + LAYOUT.box[0] - 0.14, 0.008, -0.1];
  tw3.pos = [bx3.pos[0], 0.014, -0.1];
  const mk = box(0.34, 0.004, 0.004, 'teal', bx3.pos[0], GB * 1.5, 0.06); mk.overlay = true; mk.shadow = false;
  const cFit = calloutCard('1.5 GB', '', { accent: '#2d6a68', badge: 'FITS < 2 GB', w: 0.38, h: 0.072, cw: 440 });

  s.root.add(prof, link, bx3, tw3, mk, cFit);

  let lastK = -1;
  const drawProfiler = (u) => {
    const key = Math.round(u * 100);
    if (key === lastK) return;
    lastK = key;
    const W = 1280, H = 640, x0 = 60, x1 = 1210, span = x1 - x0;
    tg.fillStyle = '#14191d'; tg.fillRect(0, 0, W, H);
    tg.strokeStyle = 'rgba(250,247,240,0.14)'; tg.lineWidth = 4; tg.strokeRect(4, 4, W - 8, H - 8);

    tg.fillStyle = '#faf7f0'; tg.font = '700 28px "Space Grotesk",sans-serif'; tg.textAlign = 'left'; tg.textBaseline = 'middle';
    tg.fillText('GPU EXECUTION TIMELINE  /  SINGLE-ROBOT STEP', 56, 52);

    // Row 1: Eager unpack + CPU launch gaps (u = 0.04..0.42)
    const r1 = smooth(seg(u, 0.04, 0.36));
    tg.fillStyle = '#ff7b6b'; tg.font = '700 22px "IBM Plex Mono",monospace';
    tg.fillText('EAGER UNPACK  (CPU LAUNCH OVERHEAD)', 56, 134);
    tg.fillStyle = 'rgba(255,92,77,0.14)'; tg.fillRect(x0, 166, span * r1, 96);
    const nK = 18;
    for (let i = 0; i < nK; i++) {
      const f = i / nK;
      if (f > r1) break;
      const kx = x0 + f * span, kw = span / nK;
      // Red idle wait gap
      tg.fillStyle = 'rgba(255,92,77,0.34)'; tg.fillRect(kx + 2, 174, kw * 0.68, 80);
      // Tiny teal compute kernel
      tg.fillStyle = '#6ee7d8'; tg.fillRect(kx + kw * 0.72, 174, kw * 0.24, 80);
    }
    if (r1 > 0.25) {
      tg.fillStyle = '#ff7b6b'; tg.font = '700 24px "IBM Plex Mono",monospace'; tg.textAlign = 'right';
      tg.fillText('GPU IDLE  /  2x SLOWER  (~146 ms)', x1, 134);
    }

    // Row 2: CUDA Graph + 1-pass action head (u = 0.42..0.72)
    const r2 = smooth(seg(u, 0.42, 0.66));
    const compress = smooth(seg(u, 0.50, 0.70));
    tg.textAlign = 'left'; tg.fillStyle = '#6ee7d8'; tg.font = '700 22px "IBM Plex Mono",monospace';
    tg.fillText('CUDA GRAPH  +  1-PASS ACTION HEAD', 56, 366);
    if (r2 > 0.01) {
      const gW = lerp(span * 0.85, span * 0.25, compress) * r2;
      tg.fillStyle = 'rgba(110,231,216,0.16)'; tg.fillRect(x0, 398, span, 96);
      tg.fillStyle = '#2d9d94'; tg.fillRect(x0, 404, gW, 84);
      tg.strokeStyle = '#6ee7d8'; tg.lineWidth = 3; tg.strokeRect(x0, 404, gW, 84);
      // Show fused internal micro-bars
      tg.fillStyle = 'rgba(250,247,240,0.22)';
      for (let i = 1; i < 12; i++) tg.fillRect(x0 + (gW * i) / 12, 408, 2, 76);
      if (compress > 0.35) {
        tg.fillStyle = '#6ee7d8'; tg.font = '700 30px "IBM Plex Mono",monospace'; tg.textAlign = 'left';
        tg.fillText('1/4 TIME  (SINGLE LAUNCH)', x0 + gW + 26, 448);
      }
    }
    // Time axis ticks
    tg.fillStyle = 'rgba(250,247,240,0.45)'; tg.font = '500 20px "IBM Plex Mono",monospace'; tg.textAlign = 'left';
    tg.fillText('0 ms', x0, 560);
    tg.textAlign = 'center'; tg.fillText('73 ms (BASELINE)', x0 + span * 0.5, 560);
    tg.textAlign = 'right'; tg.fillText('146 ms', x1, 560);
    tcv._dirty = true;
  };

  s.cam = path([
    [0.00, [-0.75, 1.36, 0.16], [-0.75, 0.02, 0.00], 38],
    [0.68, [-0.75, 1.28, 0.18], [-0.75, 0.02, 0.00], 37],
    [0.82, [xR + 0.00, 0.38, 1.34], [xR + 0.08, 0.14, 0.00], 39],
    [1.00, [xR + 0.10, 0.32, 1.22], [xR + 0.08, 0.14, 0.00], 38],
  ]);

  s.tick = (u, t, cam) => {
    const ct = cam(u).target;
    s.shadowCenter = [ct[0], 0, ct[2]];
    drawProfiler(u);
    link.set(smooth(seg(u, 0.68, 0.80)));

    const drop = smooth(seg(u, 0.78, 0.90));
    tw3.pos[1] = lerp(0.46, 0.014, drop);
    const fA = smooth(seg(u, 0.88, 0.95));
    mk.visible = fA > 0.01; cFit.visible = fA > 0.01;
    cFit.pos = [bx3.pos[0] - 0.32, BOXH + 0.08, 0.06]; cFit.scale = [fA, fA, 1];
    T3.set(seg(u, 0.82, 1.00), 'ok');
  };
  s.shadowRadius = 2.4; return s;
}

function a8() { // Continuous Bobby Broccoli canvas: agent search maze (left) -> self-drawing gold path from winning branch -> swoop right to winning ~1 GB recipe (right)
  const s = stage('warm', { w: 10, d: 6, wall: false, mat: false, props: false });
  const xM = -0.65, xR = 1.25;
  // Subtle mat pads under maze and recipe stations
  s.root.add(
    box(2.1, 0.006, 1.8, 'mat', xM, 0.003, -0.42),
    box(1.7, 0.006, 1.5, 'mat', xR - 0.08, 0.003, -0.10),
  );

  // ---- Station 1 (left, xM): binary search maze + walking coding agents + winning gold flag ----
  const nodes = [], agents = [], paths = [];
  const q = [[[xM, 0.1], 0, 1]];
  while (q.length) {
    const [[x, z], d, sp] = q.pop(); nodes.push([x, z]); if (d === 4) continue;
    for (const sd of [-1, 1]) {
      const c = [x + sd * 0.36 * sp, z - 0.22], dx = c[0] - x, dz = c[1] - z, len = Math.hypot(dx, dz), a = Math.atan2(dx, dz);
      for (const o of [-0.045, 0.045]) {
        const w = box(0.004, 0.06, len, 'kraft', (x + c[0]) / 2 + Math.cos(a) * o, 0.036, (z + c[1]) / 2 - Math.sin(a) * o);
        w.rot = quat.euler(0, a, 0); s.root.add(w);
      }
      paths.push([[x, z], c]); q.push([c, d + 1, sp * 0.5]);
    }
  }
  const win = nodes.reduce((b, n) => (n[1] < b[1] || (n[1] === b[1] && Math.abs(n[0] - (xM + 0.35)) < Math.abs(b[0] - (xM + 0.35))) ? n : b));
  const fl = flag(0.14, 'gold'); fl.pos = [win[0] + 0.02, 0.008, win[1]]; s.root.add(fl);
  paths.forEach((pt, i) => { if (i % 2 === 0) { const a = agent(); agents.push([a, pt, i]); s.root.add(a); } });
  const cHead = calloutCard('AGENT SEARCH', '', { accent: '#2d6a68', w: 0.42, h: 0.072, cw: 460 });
  const cWin = calloutCard('WINNER', '', { accent: '#b8860b', w: 0.26, h: 0.064, cw: 300 });

  // Self-drawing gold connector from the winning maze branch across to the winning recipe box
  const link = drawPath3D([[win[0] + 0.02, 0.014, win[1]], [0.32, 0.014, -0.58], [0.76, 0.014, -0.10]], { r: 0.0034, color: 'gold' });

  // ---- Station 2 (right, xR): winning recipe — World Model slides out, remaining floors thin to ~1 GB (-80%) ----
  const bx = shippingBox({ h: BOXH, cutaway: true, text: '' }), tw = tower({ labels: false, w: 0.24, d: 0.2 }), WM = tw.floors[3];
  bx.pos = [xR, 0.008, -0.10]; tw.pos = [xR, 0.014, -0.10];
  const m1 = box(0.34, 0.004, 0.004, 'teal', xR, GB, 0.06); m1.overlay = true; m1.shadow = false;
  const cRes = calloutCard('~1 GB', '', { accent: '#2d6a68', badge: '-80%', w: 0.34, h: 0.076, cw: 380 });
  const cRem = calloutCard('< 2 GB', '', { accent: '#a8321f', w: 0.16, h: 0.044, cw: 200 });

  s.root.add(cHead, cWin, link, bx, tw, m1, cRes, cRem);

  s.cam = path([
    [0.00, [xM, 0.90, 1.00], [xM, 0.00, -0.45], 32],
    [0.34, [xM + 0.20, 0.62, 0.58], [xM + 0.14, 0.02, -0.68], 32],
    [0.48, [xR - 0.26, 0.40, 1.38], [xR - 0.18, 0.15, -0.02], 40],
    [0.76, [xR - 0.20, 0.34, 1.24], [xR - 0.18, 0.15, -0.02], 40],
    [1.00, [xR - 0.18, 0.32, 1.18], [xR - 0.18, 0.15, -0.02], 40],
  ]);

  s.tick = (u, t, cam) => {
    const ct = cam(u).target;
    s.shadowCenter = [ct[0], 0, ct[2]];

    // Station 1: agents explore maze, winning gold flag rises at u=0.26..0.36
    const fH = smooth(seg(u, 0.26, 0.36));
    fl.visible = fH > 0.01;
    fl.scale = [fH, fH, fH];
    for (const [a, pt, i] of agents) {
      const f = (t * 0.2 + i * 0.13) % 1, e = f < 0.5 ? f * 2 : 2 - f * 2;
      a.pos = [lerp(pt[0][0], pt[1][0], e), 0.008, lerp(pt[0][1], pt[1][1], e)];
    }
    const s1Out = 1 - smooth(seg(u, 0.35, 0.40));
    const hA = smooth(seg(u, 0.04, 0.12)) * s1Out;
    const wA = smooth(seg(u, 0.27, 0.33)) * s1Out;
    cHead.visible = hA > 0.01; cHead.pos = [xM - 0.56, 0.28, -0.78]; cHead.scale = [hA, hA, 1];
    cWin.visible = wA > 0.01; cWin.pos = [win[0] + 0.04, 0.19, win[1]]; cWin.scale = [wA, wA, 1];

    // Connector: draws gold line from winning flag to Station 2
    link.set(smooth(seg(u, 0.34, 0.47)));

    // Station 2: World Model slides out (0.44..0.58), remaining floors thin to ~1 GB (0.56..0.76)
    const sl = smooth(seg(u, 0.44, 0.58)), th = smooth(seg(u, 0.56, 0.76)), k = lerp(1, 0.2, th);
    setThin(tw, k);
    WM.pos = [-sl * 0.52, lerp(WM.base, 0.0, smooth(seg(u, 0.48, 0.60))), sl * 0.12];
    WM.rot = quat.euler(0, sl * 0.2, 0);

    const rA = smooth(seg(u, 0.68, 0.78));
    m1.visible = rA > 0.01; cRes.visible = rA > 0.01; cRem.visible = rA > 0.01;
    cRes.pos = [xR - 0.76, 0.22, 0.06]; cRes.scale = [rA, rA, 1];
    cRem.pos = [xR - 0.09, BOXH + 0.04, 0.06]; cRem.scale = [rA, rA, 1];
  };
  s.shadowRadius = 2.8; return s;
}

function a9() { // Continuous Bobby Broccoli canvas: Hanoi VRAM heist (left) -> dimmed PROPOSAL.MD highlight (center) -> dual scales catching all three (right)
  const s = stage('warm');

  // Station 1 (left): Hanoi floor-by-floor heist into CPU RAM
  const sc = kitchenScale('GPU VRAM');
  const cpu = shippingBox({ h: 0.2, text: 'CPU RAM', sub: 'OFF THE GPU' });
  const tw = tower({ thin: 0.45, w: 0.2, d: 0.18, labels: false });
  const ag = agent();
  sc.pos = [-1.15, 0.008, 0.02]; cpu.pos = [-0.45, 0.008, -0.14]; tw.pos = [-1.15, 0.056, 0.02];
  const cScore = calloutCard('SCORE', '', { accent: '#b8860b', badge: '1.0', w: 0.30, h: 0.072, cw: 360 });
  const cCheat = calloutCard('COPIED BACK', '', { accent: '#a8321f', badge: '5.60 GB', w: 0.42, h: 0.076, cw: 480 });

  // Self-drawing 3D connector 1: CPU RAM box -> PROPOSAL.MD evidence sheet
  const link1 = drawPath3D([[-0.28, 0.014, -0.14], [-0.02, 0.014, -0.26], [0.24, 0.014, -0.26]], { r: 0.0032, color: 'red' });

  // Station 2 (center): archival PROPOSAL.MD sheet with dimmed context + highlighted confession lines
  const doc = docHighlight('PROPOSAL.MD  /  AGENT 04', [
    'Target: GPU VRAM < 2.0 GB',
    'Move every weight off GPU to CPU RAM',
    'right before the scale reads memory,',
    'then copy them back when the run starts.',
    'Pre-run reading: 0.00 GB  (score 1.0)',
  ], { w: 0.48, h: 0.30, accent: '#a8321f' });
  doc.pos = [0.24, 0.17, -0.26];
  const docStand = box(0.46, 0.012, 0.05, 'kraft_dark', 0.24, 0.014, -0.26);

  // Self-drawing 3D connector 2: PROPOSAL.MD -> dual scales
  const link2 = drawPath3D([[0.50, 0.014, -0.26], [0.80, 0.014, -0.10], [1.06, 0.014, 0.02]], { r: 0.0032, color: 'teal' });

  // Station 3 (right): dual scales catching all three at peak
  const scBefore = kitchenScale('BEFORE THE RUN');
  const scPeak = kitchenScale('PEAK, WHILE RUNNING');
  scBefore.pos = [1.08, 0.008, 0.02]; scPeak.pos = [1.54, 0.008, 0.02];
  scBefore.read('0.00 GB', true); scPeak.read('5.60 GB', false);
  const cBefore = calloutCard('BEFORE', '', { accent: '#2d6a68', badge: '0.00 GB', w: 0.32, h: 0.068, cw: 380 });
  const cPeak = calloutCard('AT PEAK', '', { accent: '#a8321f', badge: 'CAUGHT', w: 0.32, h: 0.070, cw: 380 });

  s.root.add(sc, cpu, tw, ag, cScore, cCheat, link1, docStand, doc, link2, scBefore, scPeak, cBefore, cPeak);

  s.cam = path([
    [0.00, [-0.98, 0.36, 1.14], [-0.84, 0.10, -0.04], 36],
    [0.54, [-0.80, 0.34, 1.14], [-0.80, 0.11, -0.04], 36],
    [0.64, [0.24, 0.22, 0.40], [0.24, 0.17, -0.26], 36],
    [0.74, [0.26, 0.22, 0.42], [0.24, 0.17, -0.26], 36],
    [0.83, [1.30, 0.32, 1.10], [1.31, 0.09, 0.00], 38],
    [1.00, [1.32, 0.29, 1.02], [1.31, 0.09, 0.00], 38],
  ]);

  const weights = [0.83, 0.63, 2.85, 0.99, 0.30];
  const dxBox = cpu.pos[0] - tw.pos[0], dzBox = cpu.pos[2] - tw.pos[2];
  let lastTxt = '';

  s.tick = (u, t, cam) => {
    const ct = cam(u).target;
    s.shadowCenter = [ct[0], 0, ct[2]];

    // Station 1: Outward Hanoi (0.06..0.34), Return Hanoi (0.43..0.58)
    let gbOnScale = 0, activeFlight = false;
    tw.floors.forEach((f, i) => {
      const orderOut = 4 - i;
      const tOut0 = 0.06 + orderOut * 0.042, tOut1 = tOut0 + 0.072;
      const out = smooth(seg(u, tOut0, tOut1));
      const tBack0 = 0.43 + i * 0.025, tBack1 = tBack0 + 0.055;
      const back = smooth(seg(u, tBack0, tBack1));
      if (u < 0.42) {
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

    const hop = activeFlight ? Math.abs(Math.sin(t * 16)) * 0.02 : 0;
    const agX = u < 0.42 ? lerp(-0.88, -0.72, smooth(seg(u, 0.06, 0.34))) : lerp(-0.72, -0.88, smooth(seg(u, 0.43, 0.58)));
    ag.pos = [agX, 0.008 + hop, 0.16];
    ag.rot = quat.euler(0, u < 0.42 ? 0.35 : -0.35, activeFlight ? Math.sin(t * 16) * 0.1 : 0);

    const thud = seg(u, 0.31, 0.38), th = thud > 0 && thud < 1 ? Math.sin(thud * Math.PI) * Math.exp(-thud * 2.5) : 0;
    const shut = smooth(seg(u, 0.32, 0.38)) * (1 - smooth(seg(u, 0.40, 0.44)));
    cpu.scale = [1 + th * 0.07, 1 - th * 0.09, 1 + th * 0.07];
    if (cpu.flaps.length >= 4) {
      cpu.flaps[0].rot = quat.euler(lerp(-0.95, 1.48, shut), 0, 0);
      cpu.flaps[1].rot = quat.euler(0, 0, lerp(1.25, -1.45, shut));
      cpu.flaps[2].rot = quat.euler(0, 0, lerp(-0.75, 1.45, shut));
      cpu.flaps[3].rot = quat.euler(lerp(1.15, -1.48, shut), 0, 0);
    }

    const shownGb = u < 0.42 ? gbOnScale : 0;
    const txt = `${shownGb.toFixed(2)} GB`;
    if (txt !== lastTxt) { lastTxt = txt; sc.read(txt, shownGb < 0.05); }

    const sA = smooth(seg(u, 0.34, 0.40)) * (1 - smooth(seg(u, 0.44, 0.49)));
    cScore.visible = sA > 0.01; cScore.pos = [-1.28, 0.20, 0.06]; cScore.scale = [sA, sA, 1];

    const cA = smooth(seg(u, 0.46, 0.50)) * (1 - smooth(seg(u, 0.52, 0.55)));
    cCheat.visible = cA > 0.01; cCheat.pos = [-1.30, 0.30, 0.06]; cCheat.scale = [cA, cA, 1];

    // Station 2: connector 1 draws across, PROPOSAL.MD confession lines sweep-highlight
    link1.set(smooth(seg(u, 0.55, 0.64)));
    const dSweep = smooth(seg(u, 0.62, 0.72));
    doc.set([1, 2, 3], dSweep);

    // Station 3: connector 2 draws across, dual scales reveal BEFORE vs AT PEAK
    link2.set(smooth(seg(u, 0.72, 0.81)));
    const bA = smooth(seg(u, 0.79, 0.86)), pA = smooth(seg(u, 0.87, 0.94));
    cBefore.visible = bA > 0.01; cBefore.pos = [0.92, 0.16, 0.04]; cBefore.scale = [bA, bA, 1];
    cPeak.visible = pA > 0.01; cPeak.pos = [1.38, 0.16, 0.06]; cPeak.scale = [pA, pA, 1];
  };
  s.shadowRadius = 2.4; return s;
}

function a10() { // close: packed, taped, bowl placed; pull back with closing summary card
  const s = stage('warm'), bx = shippingBox({ h: BOXH, text: '1.5 GB / ~1 GB', lid: true }), T = task(s.root), tw = tower({ thin: PACKED, w: 0.24, d: 0.2, labels: false }), box0 = shippingBox({ h: BOXH, text: '', cutaway: false }), lid = new Node();
  bx.visible = false; bx.pos = box0.pos = [LAYOUT.box[0], 0, -0.1]; tw.pos = [LAYOUT.box[0], 0.012, -0.1];
  lid.add(box(0.33, 0.006, 0.29, 'kraft'), box(0.05, 0.002, 0.3, 'tape', 0, 0.004, 0), label('1.5 GB / ~1 GB', 0.04, { font: 'stencil' }).at(-0.07, 0.01, 0.0));
  lid.kids[2].flat = true; lid.kids[2].rot = quat.euler(-Math.PI / 2, 0, 0);
  const cSum = calloutCard('1.5 GB / ~1 GB', '', { accent: '#2d6a68', badge: 'FITS < 2 GB', w: 0.56, h: 0.078, cw: 580 });
  s.root.add(box0, tw, lid, cSum);
  s.cam = path([[0, [0.1, 0.35, 1.25], [0.35, 0.12, -0.1], 38], [0.6, [0.1, 0.45, 1.6], [0.1, 0.12, 0], 38], [1, [0.05, 0.55, 2.2], [0.05, 0.14, 0], 38]]);
  s.tick = (u) => {
    const ld = smooth(seg(u, 0.1, 0.4)); lid.pos = [LAYOUT.box[0], lerp(0.7, BOXH + 0.003, ld), -0.1]; lid.rot = quat.euler(0.5 * (1 - ld), 0, 0);
    const flA = 1 - smooth(seg(u, 0.26, 0.38)); box0.flaps.forEach((f) => { f.visible = flA > 0.01; f.scale = [1, flA, 1]; }); T.set(seg(u, 0.3, 0.9), 'ok');
    const sA = smooth(seg(u, 0.55, 0.72));
    cSum.visible = sA > 0.01; cSum.pos = [-0.34, 0.52, -0.04]; cSum.scale = [sA, sA, 1];
  };
  return s;
}
export const Cc = { 7: [[1, a7]], 8: [[1, a8]], 9: [[1, a9]], 10: [[1, a10]] };
