// Beats 1-3. Each act builder returns {root, cam(u), tick(u, t), ...lighting}. u in [0,1] over the act, t in seconds.
import { stage, task, LAYOUT, GB, kf, path, still } from './stage.js';
import { tower, setThin, shippingBox, thread, receipt, receiptCanvas, moveCard, polaroid, label, box, cyl, rod, setRod, C, UP, textCanvas, sprite, FLOORS, floorH } from './props.js';
import { pegboard, field, cvs } from './extras.js';
import { Node } from './node.js';
import { quat, smooth, seg, lerp, clamp } from './math.js';

const BOXH = GB * 4;

function a1() {
  const s = stage('warm'), T = task(s.root), tw = tower(), bx = shippingBox({ h: BOXH, text: '4 GB' }), th = thread([-0.62, 0.2, 0.05], [LAYOUT.tower[0] - 0.13, 0.18, -0.1], 0.12);
  const home = [LAYOUT.tower[0], 0, LAYOUT.tower[2]];
  const dx = LAYOUT.box[0] - home[0], dz = LAYOUT.box[2] - home[2], liftH = BOXH + 0.08, n = tw.floors.length;
  tw.pos = [...home]; bx.pos = [...LAYOUT.box];
  s.root.add(tw, bx, th);
  s.cam = path([[0, [-0.2, 0.1, 0.55], [-0.34, 0.05, 0.28], 30], [0.4, [-0.12, 0.2, 0.7], [-0.3, 0.07, 0.22], 34], [0.62, [0.15, 0.4, 1.5], [0.25, 0.15, -0.05], 38], [1, [0.46, 0.48, 1.68], [0.52, 0.23, -0.05], 40]]);
  s.tick = (u) => {
    T.set(clamp(u / 0.5));
    th.visible = u > 0.4 && u < 0.76;
    let thud = 0;
    tw.floors.forEach((f, i) => {
      const k = n - 1 - i;
      const tUp = 0.75 + k * 0.011, tAc = 0.805 + k * 0.011, tDn = 0.895 + i * 0.011, tLand = tDn + 0.028;
      const up = seg(u, tUp, tAc);
      const across = seg(u, tAc, tAc + 0.062);
      const rawDn = clamp((u - tDn) / 0.028);
      const down = rawDn * rawDn; // gravity-accelerated drop
      const post = u > tLand ? clamp((u - tLand) / 0.04) : 0;
      const bounce = post > 0 ? Math.abs(Math.sin(post * Math.PI * 2)) * Math.exp(-post * 4.5) * 0.013 : 0;
      const sq = post > 0 ? Math.sin(post * Math.PI * 2.5) * Math.exp(-post * 5.5) : 0;
      const ant = u > tUp - 0.018 && u < tUp ? Math.sin(((u - (tUp - 0.018)) / 0.018) * Math.PI) : 0;
      const arc = Math.sin(across * Math.PI);
      const yOff = liftH * up + 0.036 * arc - (liftH - 0.006) * down + bounce;
      const zArc = (i - 2) * 0.008 * arc;
      const roll = -0.13 * arc + 0.045 * ant + sq * 0.035 * (i % 2 ? 1 : -1);
      const yaw = (i - 2) * 0.04 * arc;
      f.pos = [dx * across, f.base + yOff, dz * across + zArc];
      f.rot = quat.euler(0, yaw, roll);
      const sXZ = 1 + Math.max(0, sq) * 0.055 - Math.max(0, -sq) * 0.02 + ant * 0.03;
      const sY = 1 - Math.max(0, sq) * 0.09 + Math.max(0, -sq) * 0.03 - ant * 0.05;
      f.scale = [sXZ, sY, sXZ];
      if (post > 0) thud += Math.sin(post * Math.PI) * Math.exp(-post * 4.5) * (0.55 + f.b * 0.4);
    });
    // Box reacts: flaps flare open to receive the stack, recoil on each thump, then try to close and bonk off the overflow.
    const flare = seg(u, 0.78, 0.85) * (1 - seg(u, 0.955, 0.972));
    const bonkT = clamp((u - 0.968) / 0.032);
    const bonk = bonkT > 0 ? Math.sin(bonkT * Math.PI) * Math.exp(-bonkT * 1.4) : 0;
    const flutter = thud * 0.14;
    bx.scale = [1 + thud * 0.035, 1 - thud * 0.045, 1 + thud * 0.035];
    bx.flaps[0].rot = quat.euler(-0.84 - flare * 0.35 - flutter + bonk * 0.35, 0, 0);
    bx.flaps[1].rot = quat.euler(0, 0, 1.2 + flare * 0.28 + flutter - bonk * 1.02);
    bx.flaps[2].rot = quat.euler(0, 0, -0.6 - flare * 0.55 - flutter + bonk * 0.45);
    if (bx.flaps[3]) bx.flaps[3].rot = quat.euler(1.08 + flare * 0.28 + flutter - bonk * 0.35, 0, 0);
  };
  s.shadowRadius = 2.2; return s;
}

function a2a() { // receipt printer with curved cloth-like thermal paper
  const s = stage('warm'), pr = new Node();
  const rcTex = receiptCanvas('THE BILL', [['WEIGHTS', '5.6 GB'], ['PER 7-ACTION', '73 ms'], '-', ['CARD HAS', '4 GB'], ['OVER BY', '+1.6 GB']]);
  const rcW = 0.16, rcH = (rcW * rcTex.height) / rcTex.width, N = 24;
  pr.add(box(0.24, 0.26, 0.13, 'kraft_dark', 0, 0.13, 0), box(0.25, 0.012, 0.14, 'chip', 0, 0.266, 0), box(0.168, 0.012, 0.02, 'ink', 0, 0.25, 0.066), label('PRINT', 0.018, { font: 'stencil' }).at(0, 0.026, 0.066));
  const paper = new Node(); paper.pos = [0, 0.248, 0.069];
  const strips = Array.from({ length: N }, () => {
    const st = new Node(UP, [1, 1, 1, 1]); st.tex = rcTex; st.mode = 2; st.shadow = true;
    paper.add(st); return st;
  });
  s.root.add(pr, paper);
  s.cam = path([[0, [0.25, 0.3, 0.9], [0, 0.2, 0.05], 36], [1, [0.06, 0.15, 0.64], [0, 0.13, 0.08], 34]]);
  s.tick = (u, t) => {
    const raw = seg(u, 0.1, 0.84);
    const active = raw > 0 && raw < 1;
    // Subtle mechanical line-feed stepping + printer chatter while printing.
    const step = active ? Math.sin(raw * Math.PI * 18) * 0.0035 * (1 - raw) : 0;
    const p = clamp(raw + step);
    const chat = active ? Math.sin(t * 42) * 0.0007 : 0;
    pr.pos[0] = chat;
    paper.pos = [chat, 0.248, 0.069];
    const vis = p > 0.004;
    paper.visible = vis;
    if (!vis) return;
    const L = rcH * p, ds = L / N;
    const flutterAmp = active ? 0.055 : 0.022;
    let y = 0, z = 0;
    for (let i = 0; i < N; i++) {
      const f = (i + 0.5) / N;
      const sway = Math.sin(t * 3.6 - f * 2.8) * flutterAmp * f * f;
      const th = 0.44 * Math.exp(-f * 4.5) + 0.24 * f * f * p + sway;
      const dy = -ds * Math.cos(th), dz = ds * Math.sin(th);
      const st = strips[i];
      st.pos = [0, y + dy * 0.5, z + dz * 0.5];
      st.rot = quat.euler(-th, 0, 0);
      st.scale = [rcW, ds * 1.05, 1];
      const vTop = 1 - (i / N) * p, vBot = 1 - ((i + 1) / N) * p;
      st.uv = [0, vBot, 1, vTop - vBot];
      y += dy; z += dz;
    }
  };
  return s;
}

function a2b() { // smaller backbone, dropped bowl, 82 vs 31
  const s = stage('warm'), T = task(s.root), big = tower(), small = tower({ thin: 0.55 }), p1 = pegboard(82, 'ORIGINAL', '82 / 100'), p2 = pegboard(31, 'SMALLER BACKBONE', '31 / 100');
  big.pos = [0.2, 0, -0.1]; small.pos = [0.2, 0, -0.1]; p1.pos = [0.0, 0, -0.55]; p2.pos = [0.55, 0, -0.55];
  s.root.add(big, small, p1, p2);
  s.cam = path([[0, [-0.1, 0.4, 1.3], [-0.1, 0.1, 0.1], 36], [0.5, [0.0, 0.4, 1.3], [0.1, 0.12, 0.0], 36], [0.78, [0.25, 0.55, 1.1], [0.27, 0.05, -0.5], 38], [1, [0.3, 0.5, 0.95], [0.27, 0.04, -0.52], 36]]);
  s.tick = (u) => {
    const sw = seg(u, 0.03, 0.15), back = seg(u, 0.5, 0.58);
    small.pos[0] = lerp(1.1, 0.2, sw); big.pos[0] = lerp(0.2, 1.1, sw) + (1 - back) * 0 ; small.visible = back < 1; big.visible = true;
    big.pos[0] = u < 0.5 ? lerp(0.2, 1.2, sw) : lerp(1.2, 0.2, back); small.pos[0] = u < 0.5 ? lerp(1.2, 0.2, sw) : lerp(0.2, 1.2, back);
    T.set(clamp((u - 0.12) / 0.38), 'drop');
    p1.visible = p2.visible = u > 0.55; p1.set(seg(u, 0.58, 0.8)); p2.set(seg(u, 0.72, 0.95));
  };
  s.shadowRadius = 2; return s;
}

function a3a() { // image + instruction in, seven moves out, step counter
  const s = stage('warm'), tw = tower(), pol = polaroid(0.14), strip = box(0.26, 0.012, 0.045, 'white'), stl = label('PUT THE BOWL ON THE PLATE', 0.022, { font: 'mono', flat: true });
  strip.add(stl.at(0, 0.0075, 0).size(0.6, 1, 0.6)); const T = task(s.root, { at: [0, 0, 0] });
  tw.pos = [0.12, 0, -0.1]; s.root.add(tw, pol, strip);
  const cards = Array.from({ length: 7 }, (_, i) => moveCard(i, [Math.cos(i * 0.9), Math.sin(i * 1.3), 0.4 + 0.1 * i % 1.1]));
  cards.forEach((c) => s.root.add(c));
  const ctr = cvs(256, 120), cx = ctr.getContext('2d'), cn = box(0.2, 0.12, 0.04, 'kraft_dark'), cd = new Node(cn.mesh, [1, 1, 1, 1]); cd.tex = ctr; cd.mode = 1; cd.scale = [0.17, 0.08, 0.004]; cd.pos = [0, 0.065, 0.021];
  cn.pos = [0.62, 0.06, 0.15]; cn.add(cd); s.root.add(cn);
  let last = -1;
  const draw = (n) => { if (n === last) return; last = n; cx.fillStyle = '#26301f'; cx.fillRect(0, 0, 256, 120); cx.fillStyle = '#e8d9a0'; cx.font = 'bold 74px "Courier New",monospace'; cx.textAlign = 'center'; cx.textBaseline = 'middle'; cx.fillText(String(n).padStart(3, '0'), 128, 48); cx.font = '20px monospace'; cx.fillText('STEP  /  280', 128, 100); ctr._dirty = true; };
  s.cam = path([[0, [0.0, 0.35, 1.35], [0.0, 0.17, 0.0], 38], [1, [0.2, 0.45, 1.35], [0.25, 0.15, 0.05], 38]]);
  s.tick = (u) => {
    const pin = seg(u, 0.05, 0.3);
    // Polaroid camera frame feeds into VISION (bottom white floor); text instruction feeds into EMBEDDINGS (2nd floor).
    pol.pos = [lerp(-0.30, 0.02, pin), lerp(0.18, 0.036, pin), lerp(0.22, 0.01, pin)]; pol.scale = [0.14 * 300 / 360 * (1 - 0.15 * pin), 0.14 * (1 - 0.15 * pin), 0.003]; pol.visible = pin < 1;
    const sin = seg(u, 0.12, 0.35); strip.pos = [lerp(-0.45, 0.02, sin), lerp(0.14, 0.092, sin), lerp(0.26, 0.01, sin)]; strip.visible = sin < 1;
    cards.forEach((c, i) => {
      const a = seg(u, 0.38 + i * 0.035, 0.46 + i * 0.035), x = 0.3 + i * 0.075;
      c.visible = a > 0; c.pos = [lerp(0.12, x, a), lerp(0.4, 0.052, a) + Math.sin(a * Math.PI) * 0.15, lerp(-0.1, 0.28, a)]; c.rot = quat.euler(0, 0, (1 - a) * 0.4);
    });
    T.set((u * 3) % 1);
    draw(Math.round(280 * seg(u, 0.55, 1)));
  };
  s.shadowRadius = 2; return s;
}

function a3b() { // 500 tables
  const s = stage('warm', { w: 12, d: 9, mat: false, props: false }), f = field();
  s.root.add(f); s.fog = 0.006;
  s.cam = path([[0, [-1.9, 0.14, 1.0], [-1.95, 0.03, 0.75], 28], [0.32, [-1.35, 0.55, 1.55], [-1.5, 0.02, 0.45], 34], [0.7, [-0.1, 1.9, 2.6], [-0.1, 0, 0.15], 38], [1, [0.2, 2.7, 3.0], [0.05, 0, 0.12], 40]]);
  s.tick = (u, t, cam) => { f.set(t); const c = cam(u).target; s.shadowCenter = [c[0], 0, c[2]]; s.shadowRadius = lerp(1.2, 5.5, seg(u, 0.1, 0.8)); };
  return s;
}
export const A = { 1: [[1, a1]], 2: [[0.45, a2a], [0.55, a2b]], 3: [[0.5, a3a], [0.5, a3b]] };
