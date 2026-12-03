// Beats 1-3. Each act builder returns {root, cam(u), tick(u, t), ...lighting}. u in [0,1] over the act, t in seconds.
import { stage, task, LAYOUT, GB, kf, path, still } from './stage.js';
import { tower, setThin, shippingBox, calloutCard, drawPath3D, receipt, receiptCanvas, moveCard, polaroid, label, box, cyl, rod, setRod, C, UP, textCanvas, sprite, FLOORS, floorH } from './props.js';
import { pegboard, field, cvs } from './extras.js';
import { cuttingMatTex, pegboardTex } from './workshop.js';
import { Node } from './node.js';
import { quat, smooth, seg, lerp, clamp } from './math.js';

const BOXH = GB * 4;

function a1() {
  const s = stage('warm'), T = task(s.root), tw = tower(), bx = shippingBox({ h: BOXH, text: '4 GB' });
  const cModel = calloutCard('VLA-JEPA', '', { accent: '#2d6a68', badge: '2.77B', w: 0.42, h: 0.072, cw: 460 });
  const cBench = calloutCard('95%', '', { accent: '#2d6a68', badge: '475 / 500', w: 0.36, h: 0.072, cw: 420 });
  const home = [LAYOUT.tower[0], 0, LAYOUT.tower[2]];
  const dx = LAYOUT.box[0] - home[0], dz = LAYOUT.box[2] - home[2], liftH = BOXH + 0.08, n = tw.floors.length;
  tw.pos = [...home]; bx.pos = [...LAYOUT.box];
  s.root.add(tw, bx, cModel, cBench);
  s.cam = path([[0, [-0.2, 0.1, 0.55], [-0.34, 0.05, 0.28], 30], [0.4, [-0.12, 0.2, 0.7], [-0.3, 0.07, 0.22], 34], [0.62, [0.15, 0.4, 1.5], [0.25, 0.15, -0.05], 38], [1, [0.46, 0.48, 1.68], [0.52, 0.23, -0.05], 40]]);
  s.tick = (u) => {
    T.set(clamp(u / 0.62));
    const mA = smooth(seg(u, 0.52, 0.59)) * (1 - smooth(seg(u, 0.69, 0.75)));
    cModel.visible = mA > 0.01; cModel.pos = [LAYOUT.tower[0] - 0.18, 0.44, LAYOUT.tower[2]]; cModel.scale = [mA, mA, 1];
    const bA = smooth(seg(u, 0.52, 0.60)) * (1 - smooth(seg(u, 0.70, 0.75)));
    cBench.visible = bA > 0.01; cBench.pos = [-0.26, 0.32, 0.10]; cBench.scale = [bA, bA, 1];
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

function a2() { // Continuous Bobby Broccoli canvas: thermal receipt on left -> self-drawing line -> swoop right to backbone swap, pegboards, and NO RETRAINING rule
  const s = stage('warm');
  // Station 1 (left): thermal receipt printer
  const prX = -1.28, prZ = 0.05;
  const pr = new Node(); pr.pos = [prX, 0.008, prZ];
  const rcTex = receiptCanvas('THE BILL', [['WEIGHTS', '5.6 GB'], ['PER 7-ACTION', '73 ms'], '-', ['CARD HAS', '4 GB'], ['OVER BY', '+1.6 GB']]);
  const rcW = 0.16, rcH = (rcW * rcTex.height) / rcTex.width, N = 24;
  pr.add(box(0.24, 0.26, 0.13, 'kraft_dark', 0, 0.13, 0), box(0.25, 0.012, 0.14, 'chip', 0, 0.266, 0), box(0.168, 0.012, 0.02, 'ink', 0, 0.25, 0.066), label('PRINT', 0.018, { font: 'stencil' }).at(0, 0.026, 0.066));
  const paper = new Node(); paper.pos = [prX, 0.256, prZ + 0.069];
  const strips = Array.from({ length: N }, () => {
    const st = new Node(UP, [1, 1, 1, 1]); st.tex = rcTex; st.mode = 2; st.shadow = true;
    paper.add(st); return st;
  });

  // Self-drawing 3D connector from receipt station across the cutting mat to the arm/tower station
  const link = drawPath3D([[-1.12, 0.014, 0.05], [-0.82, 0.014, 0.05], [-0.62, 0.014, -0.06]], { r: 0.0032, color: 'orange' });

  // Station 2 (right): robot arm, original vs smaller backbone, pegboards, and rule callout
  const T = task(s.root), big = tower(), small = tower({ thin: 0.55 });
  const p1 = pegboard(82, 'ORIGINAL', '82 / 100'), p2 = pegboard(31, 'SMALLER', '31 / 100');
  const cRule = calloutCard('NO RETRAINING', 'PACK ORIGINAL WEIGHTS', { accent: '#2d6a68', w: 0.42, h: 0.080, cw: 500 });
  big.pos = [0.25, 0.008, -0.10]; small.pos = [1.48, 0.008, 0.24];
  p1.pos = [-0.30, 0, -0.95]; p2.pos = [0.06, 0, -0.95];
  s.root.add(pr, paper, link, big, small, p1, p2, cRule);

  s.cam = path([
    [0.00, [prX + 0.24, 0.30, 0.92], [prX, 0.19, prZ + 0.03], 36],
    [0.32, [prX + 0.08, 0.17, 0.68], [prX, 0.14, prZ + 0.05], 34],
    [0.45, [-0.10, 0.40, 1.30], [-0.10, 0.10, 0.10], 36],
    [0.64, [-0.04, 0.48, 1.36], [-0.04, 0.10, -0.18], 37],
    [0.78, [-0.06, 0.54, 1.32], [-0.08, 0.08, -0.32], 37],
    [0.90, [0.08, 0.42, 1.24], [0.16, 0.18, -0.08], 36],
    [1.00, [0.12, 0.40, 1.18], [0.18, 0.19, -0.08], 36],
  ]);

  s.tick = (u, t, cam) => {
    const ct = cam(u).target;
    s.shadowCenter = [ct[0], 0, ct[2]];

    // 1. Receipt printer runs during u = 0.04..0.34, then stays printed on the left
    const raw = seg(u, 0.04, 0.34);
    const active = raw > 0 && raw < 1;
    const step = active ? Math.sin(raw * Math.PI * 18) * 0.0035 * (1 - raw) : 0;
    const p = clamp(raw + step);
    const chat = active ? Math.sin(t * 42) * 0.0007 : 0;
    pr.pos[0] = prX + chat;
    paper.pos = [prX + chat, 0.256, prZ + 0.069];
    const vis = p > 0.004;
    paper.visible = vis;
    if (vis) {
      const L = rcH * p, ds = L / N;
      const flutterAmp = active ? 0.055 : 0.020;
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
    }

    // 2. Self-drawing connector guides the camera swoop right
    link.set(smooth(seg(u, 0.32, 0.46)));

    // 3. Backbone swap (u = 0.45..0.58) -> pegboards (0.58..0.80) -> clear & reclaim original (0.78..0.94)
    const sw = smooth(seg(u, 0.43, 0.60));
    const smOut = smooth(seg(u, 0.76, 0.92));
    const bgIn = smooth(seg(u, 0.80, 0.96));
    if (u < 0.76) {
      big.pos = [lerp(0.25, 1.42, sw), 0.008, lerp(-0.10, -0.34, Math.sin(sw * Math.PI * 0.5))];
      small.pos = [lerp(1.42, 0.25, sw), 0.008, lerp(0.24, -0.10, sw)];
    } else {
      small.pos = [lerp(0.25, 1.46, smOut), 0.008, lerp(-0.10, 0.30, Math.sin(smOut * Math.PI * 0.5))];
      big.pos = [lerp(1.42, 0.22, bgIn), 0.008, lerp(-0.34, -0.10, bgIn)];
    }
    small.visible = smOut < 0.99; big.visible = true;
    T.set(clamp((u - 0.49) / 0.22), 'drop');

    const pA = smooth(seg(u, 0.58, 0.65)) * (1 - smooth(seg(u, 0.78, 0.85)));
    p1.visible = p2.visible = pA > 0.005;
    p1.scale = [pA, pA, pA]; p2.scale = [pA, pA, pA];
    p1.pos = [-0.30, 0, lerp(-0.95, -0.44, pA)];
    p2.pos = [0.06, 0, lerp(-0.95, -0.44, pA)];
    p1.set(seg(u, 0.62, 0.72)); p2.set(seg(u, 0.68, 0.78));

    const rA = smooth(seg(u, 0.88, 0.95));
    cRule.visible = rA > 0.01;
    cRule.pos = [-0.46, 0.26, -0.02];
    cRule.scale = [rA, rA, 1];
  };
  s.shadowRadius = 2.4; return s;
}

function a3() { // Truman Show reveal: cozy 3-wall studio flat encloses hero table -> walls tip flat on cue (1:20) -> camera zooms up & back over 500 tables
  const s = stage('warm', { w: 12, d: 11, mat: false, props: false });
  const zH = 3.55;

  // Real cutting-mat texture pad under the hero table so 1:05-1:19 matches the Beats 1-2 workshop identically
  const heroMat = box(2.20, 0.006, 1.12, [1, 1, 1, 1], 0.10, 0.003, zH);
  heroMat.tex = cuttingMatTex(1024, 540); heroMat.mode = 1; heroMat.mat = [0.8, 0, 0];
  s.root.add(heroMat);

  // Helper: hinged cardboard studio flat with dark pegboard front + raw kraft cross-bracing on the back
  const wallTex = pegboardTex(1024, 384);
  const studioFlat = (W, H, notes = []) => {
    const piv = new Node();
    const front = box(W, H, 0.010, [1, 1, 1, 1], 0, H / 2, 0.005);
    front.tex = wallTex; front.mode = 1; front.mat = [0.9, 0, 0]; front.shadow = true;
    const back = box(W, H, 0.008, 'kraft_dark', 0, H / 2, -0.004);
    // Wooden studio-flat framing battens on the back (visible once the wall falls flat)
    const railT = box(W, 0.045, 0.016, 'kraft', 0, H - 0.025, -0.014);
    const railB = box(W, 0.045, 0.016, 'kraft', 0, 0.025, -0.014);
    const railM = box(W, 0.036, 0.014, 'kraft', 0, H * 0.5, -0.013);
    const stileL = box(0.045, H, 0.016, 'kraft', -W / 2 + 0.025, H / 2, -0.014);
    const stileR = box(0.045, H, 0.016, 'kraft', W / 2 - 0.025, H / 2, -0.014);
    const stileC = box(0.036, H, 0.014, 'kraft', 0, H / 2, -0.013);
    piv.add(front, back, railT, railB, railM, stileL, stileR, stileC);
    for (const [nx, ny, colHex] of notes) {
      const st = box(0.095, 0.095, 0.002, colHex, nx, ny, 0.012);
      st.shadow = false;
      piv.add(st);
    }
    return piv;
  };

  // Back flat at z = 3.02 (H = 0.96 -> when tipped flat to -z, lands cleanly at z = 2.06, 7 cm clear of 500-table grid at z = 1.99)
  const backWall = studioFlat(2.64, 0.96, [[-0.68, 0.58, [0.96, 0.83, 0.37, 1]], [-0.46, 0.48, [0.95, 0.65, 0.72, 1]], [0.58, 0.56, [0.62, 0.85, 0.80, 1]]]);
  backWall.pos = [0.10, 0.010, 3.02];
  // Left & right side flats enclose the camera edges during 1:05-1:19, then fall outward to the sides
  const leftWall = studioFlat(1.06, 0.96);
  leftWall.pos = [-1.22, 0.010, 3.55];
  const rightWall = studioFlat(1.06, 0.96);
  rightWall.pos = [1.42, 0.010, 3.55];

  const tw = tower(), pol = polaroid(0.13);
  const tcv = cvs(420, 128), tx = tcv.getContext('2d');
  tx.fillStyle = '#f5f1e6'; tx.fillRect(0, 0, 420, 128);
  tx.strokeStyle = '#8c643c'; tx.lineWidth = 8; tx.strokeRect(8, 8, 404, 112);
  tx.fillStyle = '#8c643c'; tx.font = '700 22px "IBM Plex Mono",monospace'; tx.textAlign = 'center'; tx.textBaseline = 'middle';
  tx.fillText('INSTRUCTION', 210, 36);
  tx.fillStyle = '#1c1a17'; tx.font = '700 30px "Space Grotesk",sans-serif';
  tx.fillText('PUT BOWL ON PLATE', 210, 82);
  const ticket = new Node(box(1, 1, 1, 'white').mesh, [1, 1, 1, 1]);
  ticket.tex = tcv; ticket.mode = 1;

  const T = task(s.root, { at: [0, 0, zH] });
  tw.pos = [0.20, 0.008, zH - 0.10];
  const cards = Array.from({ length: 7 }, (_, i) => moveCard(i, [Math.cos(i * 0.9), Math.sin(i * 1.3), 0.4 + 0.1 * i % 1.1]));
  const ctr = cvs(256, 120), cx = ctr.getContext('2d'), cn = box(0.2, 0.12, 0.04, 'kraft_dark'), cd = new Node(cn.mesh, [1, 1, 1, 1]);
  cd.tex = ctr; cd.mode = 1; cd.scale = [0.17, 0.08, 0.004]; cd.pos = [0, 0.065, 0.021];
  cn.pos = [0.64, 0.068, zH + 0.15]; cn.add(cd);

  // 500-table instanced field hidden behind the studio flat until the walls drop at 1:20
  const f = field();
  const cBar = calloutCard('500 POSITIONS', '', { accent: '#a8321f', badge: '25 MISSES', w: 0.85, h: 0.155, cw: 620 });

  s.root.add(backWall, leftWall, rightWall, tw, pol, ticket, ...cards, cn, f, cBar);
  s.fog = 0.005;

  let last = -1;
  const draw = (n) => {
    if (n === last) return; last = n;
    cx.fillStyle = '#26301f'; cx.fillRect(0, 0, 256, 120);
    cx.fillStyle = '#e8d9a0'; cx.font = 'bold 74px "Courier New",monospace'; cx.textAlign = 'center'; cx.textBaseline = 'middle';
    cx.fillText(String(n).padStart(3, '0'), 128, 48);
    cx.font = '20px monospace'; cx.fillText('STEP  /  280', 128, 100);
    ctr._dirty = true;
  };

  // Gravity fall with damped cardboard thud bounce (returns 0..1 tilt factor)
  const dropCurve = (u, t0, t1) => {
    const raw = clamp((u - t0) / (t1 - t0));
    if (raw <= 0) return 0;
    if (raw < 1) return raw * raw;
    const post = clamp((u - t1) / 0.055);
    const bounce = post < 1 ? Math.abs(Math.sin(post * Math.PI * 2)) * Math.exp(-post * 5.0) * 0.075 : 0;
    return 1 - bounce;
  };

  s.cam = path([
    [0.00, [0.02, 0.34, zH + 1.32], [0.06, 0.16, zH - 0.02], 37],
    [0.41, [0.16, 0.38, zH + 1.28], [0.18, 0.16, zH - 0.02], 37],
    [0.54, [0.12, 0.92, zH + 0.92], [0.04, 0.10, 1.40], 39],
    [0.74, [-0.06, 2.05, 3.35], [-0.02, 0.02, 0.35], 40],
    [1.00, [0.18, 2.80, 3.45], [0.04, 0.00, 0.18], 40],
  ]);

  s.tick = (u, t, cam) => {
    const ct = cam(u).target;
    s.shadowCenter = [ct[0], 0, ct[2]];
    s.shadowRadius = lerp(2.1, 5.8, smooth(seg(u, 0.44, 0.88)));

    // 1. Hero closed-loop demo inside the sealed studio set (u = 0.00..0.43)
    const pIn = smooth(seg(u, 0.06, 0.10)), pFly = smooth(seg(u, 0.09, 0.19)), pOut = 1 - smooth(seg(u, 0.17, 0.20));
    const pS = pIn * pOut;
    pol.visible = pS > 0.01;
    pol.pos = [lerp(-0.18, 0.12, pFly), lerp(0.14, 0.042, pFly) + Math.sin(pFly * Math.PI) * 0.035, zH + lerp(0.16, -0.02, pFly)];
    pol.scale = [0.13 * 300 / 360 * pS, 0.13 * pS, 0.003];

    const tIn = smooth(seg(u, 0.10, 0.14)), tFly = smooth(seg(u, 0.13, 0.23)), tOut = 1 - smooth(seg(u, 0.21, 0.24));
    const tS = tIn * tOut;
    ticket.visible = tS > 0.01;
    ticket.pos = [lerp(-0.16, 0.12, tFly), lerp(0.24, 0.098, tFly) + Math.sin(tFly * Math.PI) * 0.025, zH + lerp(0.08, -0.02, tFly)];
    ticket.scale = [0.23 * tS, 0.07 * tS, 0.004];

    cards.forEach((c, i) => {
      const a = smooth(seg(u, 0.20 + i * 0.016, 0.26 + i * 0.016)), x = 0.26 + i * 0.075;
      const cS = smooth(seg(u, 0.20 + i * 0.016, 0.22 + i * 0.016));
      c.visible = cS > 0.01;
      c.pos = [lerp(0.20, x, a), lerp(0.36, 0.056, a) + Math.sin(a * Math.PI) * 0.14, zH + lerp(-0.10, 0.28, a)];
      c.rot = quat.euler(0, 0, (1 - a) * 0.35);
      c.scale = [0.075 * cS, (0.075 * 340) / 240 * cS, 0.004];
    });
    T.set((u * 4.5) % 1);
    draw(Math.round(280 * seg(u, 0.26, 0.42)));

    // 2. Truman Show wall drop at 1:20 (u = 0.42..0.54): back wall tips backward, side walls tip outward
    const bFall = dropCurve(u, 0.42, 0.50);
    const lFall = dropCurve(u, 0.44, 0.52);
    const rFall = dropCurve(u, 0.45, 0.53);
    backWall.rot = quat.euler(-bFall * (Math.PI / 2), 0, 0);
    // Side walls are oriented along Z (rotate Y +-90deg first, then tip backward along their local -Z = world -X/+X)
    leftWall.rot = quat.mul(quat.euler(0, Math.PI / 2, 0), quat.euler(-lFall * (Math.PI / 2), 0, 0));
    rightWall.rot = quat.mul(quat.euler(0, -Math.PI / 2, 0), quat.euler(-rFall * (Math.PI / 2), 0, 0));

    // 3. 500-table scale reveal behind the fallen studio flats
    f.set(t, u > 0.58 ? 1 : 0);

    const bA = smooth(seg(u, 0.66, 0.76));
    cBar.visible = bA > 0.01;
    cBar.pos = [-0.55, 0.52, 0.20];
    cBar.scale = [bA, bA, 1];
  };
  return s;
}

export const A = { 1: [[1, a1]], 2: [[1, a2]], 3: [[1, a3]] };
