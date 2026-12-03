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
    // Cohesive, juicy stack hoist: crouch anticipation -> whole stack arcs cleanly over the rim -> heavy gravity slam -> accordion squash + double flap bonk.
    const ant = u > 0.745 && u < 0.775 ? Math.sin(((u - 0.745) / 0.030) * Math.PI) : 0;
    const up = smooth(seg(u, 0.770, 0.822));
    const across = smooth(seg(u, 0.786, 0.858));
    const rawDn = clamp((u - 0.858) / 0.032);
    const down = rawDn * rawDn; // gravity-accelerated slam into the box
    const tLand = 0.890;
    const arc = Math.sin(across * Math.PI);
    const launchStretch = u > 0.770 && u < 0.805 ? Math.sin(((u - 0.770) / 0.035) * Math.PI) : 0;
    let thud = 0;

    // Accumulate compressed floor heights so the stack stays tightly seated (zero gaps or mid-air floating).
    let yAcc = 0;
    tw.floors.forEach((f, i) => {
      const lag = i * 0.004;
      const post = u > tLand + lag ? clamp((u - (tLand + lag)) / 0.055) : 0;
      const bounce = post > 0 ? Math.abs(Math.sin(post * Math.PI * 2.0)) * Math.exp(-post * 5.0) * (0.011 + i * 0.002) : 0;
      const sq = post > 0 ? Math.sin(post * Math.PI * 2.5) * Math.exp(-post * 5.2) : 0;

      // Subtle cohesive squash/stretch that ripples up the stack on anticipation, launch, and impact
      const sY = 1 - ant * 0.08 + launchStretch * 0.045 - sq * (0.11 - i * 0.010);
      const sXZ = 1 + ant * 0.045 - launchStretch * 0.02 + sq * (0.065 - i * 0.006);

      // Tiny inertial shear on upper floors during the swing so it reads like a heavy physical stack
      const shearX = -0.012 * arc * (i / (n - 1));
      const yOff = 0.008 + liftH * up + 0.022 * arc - (liftH - 0.004) * down + bounce;
      const roll = -0.10 * arc + 0.035 * ant + sq * 0.028 * (i % 2 ? 1 : -1);

      f.pos = [dx * across + shearX, yAcc + yOff, dz * across];
      f.rot = quat.euler(0, 0, roll);
      f.scale = [sXZ, sY, sXZ];
      yAcc += (f.h + 0.004) * sY;
      if (post > 0) thud += Math.sin(post * Math.PI) * Math.exp(-post * 4.5) * (0.35 + f.b * 0.35);
    });

    // Box reacts: flaps flare open to receive the stack, recoil heavily on slam, then try to close twice and bonk off the overflowing top.
    const flare = smooth(seg(u, 0.77, 0.83)) * (1 - smooth(seg(u, 0.895, 0.915)));
    const b1 = clamp((u - 0.912) / 0.038);
    const b2 = clamp((u - 0.956) / 0.038);
    const bonk = (b1 > 0 && b1 < 1 ? Math.sin(b1 * Math.PI) * Math.exp(-b1 * 1.2) : 0)
      + (b2 > 0 && b2 < 1 ? Math.sin(b2 * Math.PI) * Math.exp(-b2 * 1.4) * 0.82 : 0);
    const flutter = Math.min(1.2, thud) * 0.18;
    bx.scale = [1 + Math.min(1.2, thud) * 0.055, 1 - Math.min(1.2, thud) * 0.065, 1 + Math.min(1.2, thud) * 0.055];
    bx.flaps[0].rot = quat.euler(-0.84 - flare * 0.36 - flutter + bonk * 0.42, 0, 0);
    bx.flaps[1].rot = quat.euler(0, 0, 1.2 + flare * 0.30 + flutter - bonk * 1.08);
    bx.flaps[2].rot = quat.euler(0, 0, -0.6 - flare * 0.56 - flutter + bonk * 0.52);
    if (bx.flaps[3]) bx.flaps[3].rot = quat.euler(1.08 + flare * 0.30 + flutter - bonk * 0.42, 0, 0);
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
    [0.90, [0.08, 0.38, 1.24], [0.10, 0.18, -0.06], 37],
    [1.00, [0.06, 0.36, 1.24], [0.06, 0.17, -0.04], 37],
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
      big.pos = [lerp(1.42, 0.20, bgIn), 0.008, lerp(-0.34, -0.10, bgIn)];
    }
    small.visible = smOut < 0.99; big.visible = true;
    T.set(clamp((u - 0.49) / 0.22), 'drop');

    const pA = smooth(seg(u, 0.58, 0.65)) * (1 - smooth(seg(u, 0.78, 0.85)));
    p1.visible = p2.visible = pA > 0.005;
    p1.scale = [pA, pA, pA]; p2.scale = [pA, pA, pA];
    p1.pos = [-0.30, 0, lerp(-0.95, -0.44, pA)];
    p2.pos = [0.06, 0, lerp(-0.95, -0.44, pA)];
    p1.set(seg(u, 0.62, 0.72)); p2.set(seg(u, 0.68, 0.78));

    const rA = smooth(seg(u, 0.86, 0.92)) * (1 - smooth(seg(u, 0.95, 1.00)));
    cRule.visible = rA > 0.01;
    cRule.pos = [-0.46, 0.26, -0.02];
    cRule.scale = [rA, rA, 1];
  };
  s.shadowRadius = 2.4; return s;
}

function a3() { // Seamless match-cut from Beat 2 -> studio backdrop lowers into floor -> 500-table warehouse reveal -> dive back onto hero tower (match-cut to Beat 4)
  const s = stage('warm', { w: 56, d: 42, wall: false, mat: false, props: false });

  // Single wide dark-slate pegboard studio backdrop parked cleanly in the aisle (z = -0.82) behind row 10.
  // At u=0 (fov 37, z=1.24) neighboring columns are outside the frustum, so no fake side walls are needed.
  const scrim = new Node();
  const scrimFace = box(7.2, 2.8, 0.014, [1, 1, 1, 1], 0, 1.4, 0);
  scrimFace.tex = pegboardTex(2048, 640); scrimFace.mode = 1; scrimFace.mat = [0.9, 0, 0]; scrimFace.shadow = false;
  scrim.add(scrimFace);
  scrim.pos = [0.06, 0.0, -0.82];

  // Full 1:1 500-table warehouse centered on hero cell #262 (row 10, col 12)
  const heroIdx = 10 * 25 + 12;
  const f = field({ cols: 25, rows: 20, cellX: 1.72, cellZ: 1.56, scale: 1.0, skipHero: heroIdx });

  // Hero claw, bowl, plate, and model tower sit flush on cell #262's cutting mat (y = 0.056)
  const heroGrp = new Node(); heroGrp.pos = [0, 0.056, 0];
  const T = task(heroGrp, { at: [0, 0, 0] });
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

  tw.pos = [0.20, 0.0, -0.10];
  const cards = Array.from({ length: 7 }, (_, i) => moveCard(i, [Math.cos(i * 0.9), Math.sin(i * 1.3), 0.4 + 0.1 * i % 1.1]));
  const ctr = cvs(256, 120), cx = ctr.getContext('2d'), cn = box(0.2, 0.12, 0.04, 'kraft_dark'), cd = new Node(cn.mesh, [1, 1, 1, 1]);
  cd.tex = ctr; cd.mode = 1; cd.scale = [0.17, 0.08, 0.004]; cd.pos = [0, 0.065, 0.021];
  cn.pos = [0.58, 0.060, 0.15]; cn.add(cd);
  heroGrp.add(tw, pol, ticket, ...cards, cn);

  const cBar = calloutCard('500 POSITIONS', '', { accent: '#a8321f', badge: '25 MISSES', w: 5.8, h: 1.05, cw: 620 });

  s.root.add(f, heroGrp, scrim, cBar);
  s.fog = 0.0004;

  let last = -1;
  const draw = (n) => {
    if (n === last) return; last = n;
    cx.fillStyle = '#26301f'; cx.fillRect(0, 0, 256, 120);
    cx.fillStyle = '#e8d9a0'; cx.font = 'bold 74px "Courier New",monospace'; cx.textAlign = 'center'; cx.textBaseline = 'middle';
    cx.fillText(String(n).padStart(3, '0'), 128, 48);
    cx.font = '20px monospace'; cx.fillText('STEP  /  280', 128, 100);
    ctr._dirty = true;
  };

  // u=0.00 matches Beat 2's ending pose (+0.050 y-offset for cell #262 mat); u=1.00 matches Beat 4's opening tower pose exactly.
  s.cam = path([
    [0.00, [0.06, 0.41, 1.24], [0.06, 0.22, -0.04], 37],
    [0.40, [0.12, 0.42, 1.24], [0.12, 0.22, -0.04], 37],
    [0.54, [0.08, 2.80, 4.20], [0.00, 0.10, -0.40], 39],
    [0.68, [-0.20, 11.80, 15.00], [0.00, 0.00, -0.50], 41],
    [0.80, [0.40, 14.20, 17.80], [0.00, 0.00, -0.40], 42],
    [0.92, [0.36, 2.20, 3.60], [0.36, 0.28, -0.10], 39],
    [1.00, [0.32, 0.39, 1.42], [0.44, 0.29, -0.10], 38],
  ]);

  s.tick = (u, t, cam) => {
    const ct = cam(u).target;
    s.shadowCenter = [ct[0], 0, ct[2]];
    const wide = smooth(seg(u, 0.42, 0.72)) * (1 - smooth(seg(u, 0.82, 0.98)));
    s.shadowRadius = lerp(2.0, 22.0, wide);

    // 1. Hero closed-loop demo (u = 0.00..0.42)
    const pIn = smooth(seg(u, 0.06, 0.10)), pFly = smooth(seg(u, 0.09, 0.19)), pOut = 1 - smooth(seg(u, 0.17, 0.20));
    const pS = pIn * pOut;
    pol.visible = pS > 0.01;
    pol.pos = [lerp(-0.18, 0.12, pFly), lerp(0.14, 0.042, pFly) + Math.sin(pFly * Math.PI) * 0.035, lerp(0.16, -0.02, pFly)];
    pol.scale = [0.13 * 300 / 360 * pS, 0.13 * pS, 0.003];

    const tIn = smooth(seg(u, 0.10, 0.14)), tFly = smooth(seg(u, 0.13, 0.23)), tOut = 1 - smooth(seg(u, 0.21, 0.24));
    const tS = tIn * tOut;
    ticket.visible = tS > 0.01;
    ticket.pos = [lerp(-0.16, 0.12, tFly), lerp(0.24, 0.098, tFly) + Math.sin(tFly * Math.PI) * 0.025, lerp(0.08, -0.02, tFly)];
    ticket.scale = [0.23 * tS, 0.07 * tS, 0.004];

    // Move cards and step counter clear smoothly during the dive back in so Beat 4 opens clean on the tower
    const clearOut = 1 - smooth(seg(u, 0.82, 0.91));
    cards.forEach((c, i) => {
      const a = smooth(seg(u, 0.20 + i * 0.016, 0.26 + i * 0.016)), x = 0.24 + i * 0.068;
      const cS = smooth(seg(u, 0.20 + i * 0.016, 0.22 + i * 0.016)) * clearOut;
      c.visible = cS > 0.01;
      c.pos = [lerp(0.20, x, a), lerp(0.36, 0.056, a) + Math.sin(a * Math.PI) * 0.14, lerp(-0.10, 0.28, a)];
      c.rot = quat.euler(0, 0, (1 - a) * 0.35);
      c.scale = [0.068 * cS, (0.068 * 340) / 240 * cS, 0.004];
    });
    cn.visible = clearOut > 0.01;
    cn.scale = [0.2 * clearOut, 0.12 * clearOut, 0.04 * clearOut];
    T.set((u * 4.5) % 1);
    draw(Math.round(280 * seg(u, 0.26, 0.42)));

    // 2. Clean motorized backdrop drop at 1:19 (u = 0.40..0.50), then smoothly rises back behind the tower during the dive-in (u = 0.90..0.98)
    const scrimDown = smooth(seg(u, 0.38, 0.52)) * (1 - smooth(seg(u, 0.86, 0.98)));
    scrim.pos = [0.06, lerp(0.0, -2.85, scrimDown), -0.82];

    // 3. 500-table warehouse + 25 red failure flags + overlay badge (fades cleanly before the dive back in)
    f.set(t, u > 0.55 && u < 0.88 ? 1 : 0);

    const bA = smooth(seg(u, 0.58, 0.66)) * (1 - smooth(seg(u, 0.78, 0.85)));
    cBar.visible = bA > 0.01;
    cBar.pos = [-3.2, 3.4, 0.5];
    cBar.scale = [bA, bA, 1];
  };
  return s;
}

export const A = { 1: [[1, a1]], 2: [[1, a2]], 3: [[1, a3]] };
