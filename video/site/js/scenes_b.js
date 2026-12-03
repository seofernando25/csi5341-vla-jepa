// Beats 4-6.
import { stage, task, LAYOUT, GB, kf, path } from './stage.js';
import { tower, setThin, shippingBox, label, calloutCard, drawPath3D, box, cyl, rod, FLOORS, floorH, C } from './props.js';
import { belt, tile, dial } from './extras.js';
import { Node } from './node.js';
import { quat, smooth, seg, lerp, clamp } from './math.js';

const BOXH = GB * 4;
const stack = (x, spec, w = 0.26, d = 0.22) => { // floors from [name, billions, material, height-factor]
  const g = new Node(); g.floors = []; let y = 0;
  for (const [name, b, mat, k = 1] of spec) {
    const h = floorH(b, k), f = new Node(); f.name = name; f.h = h; f.base = y; f.pos = [0, y, 0];
    f.add(box(w, h, d, mat, 0, h / 2, 0), box(w + 0.02, 0.004, d + 0.02, 'chip', 0, h + 0.002, 0));
    g.add(f); g.floors.push(f); y += h + 0.004;
  }
  g.top = y; g.pos = [x, 0, 0]; return g;
};

function a4() { // One continuous take: explode tower with crisp overlay callouts -> isolate & slide out World Model -> settle against 4 GB box rim.
  const s = stage('warm'), tw = tower({ labels: false }), bx = shippingBox({ h: BOXH, cutaway: true, text: '' });
  const twX = -0.22, bxX = 0.42, z0 = -0.06;
  tw.pos = [twX, 0.006, z0]; bx.pos = [bxX, 0, z0];
  const WM = tw.floors[3], AH = tw.floors[4];
  const specs = [
    ['VISION', '', '#9e9788', '0.41B'],
    ['EMBEDDINGS', '', '#8c643c', '0.31B'],
    ['DECODER', '', '#b88952', '1.41B'],
    ['WORLD MODEL', 'TRAINING ONLY', '#2d6a68', '0.49B'],
    ['ACTION HEAD', '', '#d47324', '0.16B'],
  ];
  const callouts = tw.floors.map((_, i) => {
    const [title, sub, accent, badge] = specs[i];
    const card = calloutCard(title, sub, { accent, badge, w: 0.44, h: 0.095 });
    const line = box(1, 0.003, 0.003, 'paper', 0, 0, 0); line.overlay = true; line.shadow = false;
    const dot = cyl(0.006, 0.004, 'paper', 0, 0, 0); dot.rot = quat.euler(Math.PI / 2, 0, 0); dot.overlay = true; dot.shadow = false;
    s.root.add(line, dot, card);
    return { card, line, dot };
  });
  // Rim comparison line + crisp overlay badges for Act 2 & 3
  const rim = box(1, 0.004, 0.004, 'red', 0, BOXH, z0 + 0.14); rim.overlay = true; rim.shadow = false;
  const freeCard = calloutCard('FREE', '', { accent: '#2d6a68', badge: '-0.49B', w: 0.30, h: 0.072, cw: 360 });
  const overCard = calloutCard('STILL OVER', '', { accent: '#a8321f', badge: '> 4 GB', w: 0.34, h: 0.072, cw: 420 });
  const rimTag = calloutCard('4 GB', '', { accent: '#a8321f', w: 0.16, h: 0.044, cw: 200 });
  s.root.add(tw, bx, rim, freeCard, overCard, rimTag);

  const drop = floorH(0.49) + 0.004;
  s.cam = path([
    [0.00, [-0.10, 0.34, 1.46], [0.02, 0.24, z0], 38],
    [0.32, [0.02, 0.39, 1.62], [0.05, 0.31, z0], 38],
    [0.58, [0.06, 0.38, 1.60], [0.08, 0.30, z0], 37],
    [0.80, [0.12, 0.34, 1.56], [0.10, 0.20, z0], 36],
    [1.00, [0.14, 0.31, 1.44], [0.10, 0.19, z0], 35],
  ]);

  s.tick = (u) => {
    // Expand tower in Act 1, then collapse back together after the World Model slides out.
    const open = smooth(seg(u, 0.02, 0.14)) * (1 - smooth(seg(u, 0.75, 0.85)));
    // Slide cutaway 4 GB box gently in from right as we transition into the free-win comparison.
    const bxIn = smooth(seg(u, 0.50, 0.68));
    bx.pos[0] = lerp(1.85, bxX, bxIn);
    bx.visible = bxIn > 0.005;

    // World Model slides smoothly out to the left and rests on the mat as a discarded block.
    const sl = smooth(seg(u, 0.70, 0.81));
    const setl = smooth(seg(u, 0.76, 0.86));
    const bounce = setl > 0.7 && setl < 1 ? Math.sin(((setl - 0.7) / 0.3) * Math.PI) * 0.006 : 0;

    // Stagger callout reveals to match narration: vision (0.08), embeddings (0.14), decoder (0.18), action head (0.28), world model (0.39).
    const reveals = [0.08, 0.14, 0.18, 0.39, 0.28];
    const retractOthers = 1 - smooth(seg(u, 0.49, 0.57));
    const retractWM = 1 - smooth(seg(u, 0.64, 0.70));

    tw.floors.forEach((f, i) => {
      let yBase = f.base + open * i * 0.064;
      if (i === 4) yBase -= setl * drop - bounce;
      if (i === 3) {
        const wmY = lerp(yBase, 0.0, smooth(seg(u, 0.74, 0.84)));
        f.pos = [-sl * 0.44, wmY, sl * 0.14];
        f.rot = quat.euler(0, sl * 0.22, 0);
      } else {
        f.pos = [0, yBase, 0];
        f.rot = quat.id();
      }
      const yMid = tw.pos[1] + yBase + f.h / 2;
      const inA = smooth(seg(u, reveals[i], reveals[i] + 0.07));
      const a = inA * (i === 3 ? retractWM : retractOthers);
      const { card, line, dot } = callouts[i];
      const vis = a > 0.01;
      card.visible = line.visible = dot.visible = vis;
      if (!vis) return;
      const x0 = twX + 0.145, x1 = x0 + 0.11 * a;
      dot.pos = [x0, yMid, z0 + 0.11]; dot.scale = [0.006 * a, 0.004 * a, 0.006 * a];
      line.pos = [(x0 + x1) / 2, yMid, z0 + 0.11]; line.scale = [Math.max(0.001, x1 - x0), 0.0035, 0.0035];
      const pop = a < 1 ? a * (1 + 0.05 * Math.sin(a * Math.PI)) : 1;
      card.pos = [x1 + 0.008, yMid, z0 + 0.11];
      card.scale = [pop, pop, 1];
    });

    // "That one's free" callout beside the World Model as it isolates & slides out.
    const freeA = smooth(seg(u, 0.65, 0.71)) * (1 - smooth(seg(u, 0.82, 0.88)));
    freeCard.visible = freeA > 0.01;
    if (freeCard.visible) {
      freeCard.pos = [twX + WM.pos[0] + 0.16, tw.pos[1] + WM.pos[1] + WM.h * 0.55 + 0.05, z0 + 0.14];
      freeCard.scale = [freeA, freeA, 1];
    }

    // Red 4 GB rim line draws smoothly from the box rim across the tower.
    const rimA = smooth(seg(u, 0.80, 0.88));
    rim.visible = rimA > 0.01;
    if (rim.visible) {
      const rx1 = bxX + 0.17, rx0 = lerp(rx1, twX - 0.18, rimA);
      rim.pos = [(rx0 + rx1) / 2, BOXH, z0 + 0.15];
      rim.scale = [Math.max(0.001, rx1 - rx0), 0.004, 0.004];
    }
    const tagA = smooth(seg(u, 0.83, 0.89));
    rimTag.visible = tagA > 0.01;
    if (rimTag.visible) {
      rimTag.pos = [bxX - 0.09, BOXH + 0.035, z0 + 0.16];
      rimTag.scale = [tagA, tagA, 1];
    }
    const overA = smooth(seg(u, 0.86, 0.92));
    overCard.visible = overA > 0.01;
    if (overCard.visible) {
      overCard.pos = [twX - 0.17, tw.pos[1] + AH.pos[1] + AH.h + 0.068, z0 + 0.16];
      overCard.scale = [overA, overA, 1];
    }
  };
  return s;
}

const SPEC = (k) => [['VISION', 0.41, 'white'], ['EMB', 0.31, 'kraft_dark'], ['DECODER', 1.41, 'kraft', k], ['ACTION', 0.16, 'orange']];
function a5() { // One continuous 3Blue1Brown-style take: towers compress 16->8->4->3->2 bits in sequence while success bars + cliff curve rise behind them.
  const s = stage('warm');
  const xs = [-0.72, -0.24, 0.24, 0.72], zTw = 0.04, zBar = -0.24;
  const cfgs = [
    { bit: '8-BIT', sub: '', k: 0.50, val: 81, tComp: 0.22, tBar: 0.36, accent: '#2d6a68', score: '81/100', note: '' },
    { bit: '4-BIT', sub: '', k: 0.25, val: 81, tComp: 0.49, tBar: 0.52, accent: '#2d6a68', score: '81/100', note: '' },
    { bit: '3-BIT', sub: '', k: 0.19, val: 80, tComp: 0.58, tBar: 0.61, accent: '#2d6a68', score: '80/100', note: '' },
    { bit: '2-BIT', sub: '', k: 0.10, val: 20, tComp: 0.68, tBar: 0.73, accent: '#a8321f', score: '20/100', note: 'CLIFF' },
  ];
  const baseDecH = floorH(1.41, 1);
  const items = cfgs.map((c, i) => {
    const t = stack(xs[i], SPEC(1), 0.22, 0.18); t.pos = [xs[i], 0.006, zTw];
    const bar = box(0.15, 1, 0.11, i === 3 ? 'red' : 'teal', xs[i], 0.006, zBar);
    const bitCard = calloutCard(c.bit, c.sub, { accent: c.accent, w: 0.25, h: 0.072, cw: 300 });
    const scoreCard = calloutCard(c.score, c.note, { accent: c.accent, w: 0.28, h: 0.078, cw: 320 });
    const node = cyl(0.014, 0.008, i === 3 ? 'red' : 'teal', 0, 0, 0); node.rot = quat.euler(Math.PI / 2, 0, 0); node.overlay = true; node.shadow = false;
    s.root.add(t, bar, bitCard, scoreCard, node);
    return { c, t, bar, bitCard, scoreCard, node };
  });
  // Connecting 3Blue1Brown cliff curve segments between consecutive bar tops (overlay pass)
  const segs = [0, 1, 2].map((i) => {
    const r = rod([0, 0, 0], [0, 1, 0], 0.0055, i === 2 ? 'red' : 'teal'); r.overlay = true; r.shadow = false;
    s.root.add(r); return r;
  });
  const header = calloutCard('DECODER', '', { accent: '#2d6a68', badge: '16 → 2 BIT', w: 0.56, h: 0.076, cw: 560 });
  s.root.add(header);

  s.cam = path([
    [0.00, [-0.14, 0.34, 1.58], [-0.08, 0.18, -0.04], 38],
    [0.36, [-0.04, 0.40, 1.88], [-0.02, 0.22, -0.06], 38],
    [0.70, [0.02, 0.46, 2.08], [0.00, 0.25, -0.06], 38],
    [1.00, [0.08, 0.48, 2.12], [0.02, 0.24, -0.06], 37],
  ]);

  const barY = (v) => 0.006 + v * 0.0052;
  s.tick = (u) => {
    const headA = smooth(seg(u, 0.04, 0.14));
    header.visible = headA > 0.01;
    header.pos = [-0.34, 0.63, zBar + 0.08]; header.scale = [headA, headA, 1];

    const pts = [];
    items.forEach(({ c, t, bar, bitCard, scoreCard, node }, i) => {
      // Compress decoder floor from 16-bit (1.0) down to target precision k on narration cue.
      const comp = smooth(seg(u, c.tComp, c.tComp + 0.10));
      const k = lerp(1, c.k, comp);
      const dec = t.floors[2], act = t.floors[3];
      const decH = baseDecH * k;
      dec.kids[0].scale[1] = decH; dec.kids[0].pos[1] = decH / 2; dec.kids[1].pos[1] = decH + 0.002;
      act.pos = [0, dec.base + decH + 0.004, 0]; act.rot = quat.id();
      t.rot = quat.id(); t.pos[0] = xs[i];

      // 2-bit tower buckles & sags after compression.
      if (i === 3) {
        const sag = smooth(seg(u, 0.74, 0.90));
        act.rot = quat.euler(0, 0, -sag * 0.36);
        act.pos = [sag * 0.04, dec.base + decH + 0.004 - sag * 0.012, 0];
        t.rot = quat.euler(0, 0, -sag * 0.08);
      }

      // Crisp archival bit badge floating cleanly below each tower base (overlay pass, zero floor clipping).
      const bitA = smooth(seg(u, c.tComp - 0.03, c.tComp + 0.05));
      bitCard.visible = bitA > 0.01;
      bitCard.pos = [xs[i] - 0.125, -0.025, zTw + 0.16]; bitCard.scale = [bitA, bitA, 1];

      // Success bar rises behind the tower.
      const bA = smooth(seg(u, c.tBar, c.tBar + 0.10));
      const h = Math.max(0.001, c.val * 0.0052 * bA);
      bar.visible = bA > 0.01;
      bar.scale = [0.15, h, 0.11]; bar.pos = [xs[i], 0.006 + h / 2, zBar];

      const topY = 0.006 + h;
      const pt = [xs[i], topY, zBar + 0.07]; pts.push({ pt, a: bA });
      node.visible = bA > 0.05; node.pos = pt; node.scale = [0.014 * bA, 0.008 * bA, 0.014 * bA];

      const scA = smooth(seg(u, c.tBar + 0.04, c.tBar + 0.12));
      scoreCard.visible = scA > 0.01;
      scoreCard.pos = [xs[i] - 0.14, (i === 3 ? Math.max(barY(c.val) + 0.12, 0.25) : barY(c.val) + 0.075), zBar + 0.09];
      scoreCard.scale = [scA, scA, 1];
    });

    // Connect bar tops with crisp overlay cliff segments.
    segs.forEach((r, i) => {
      const a = smooth(seg(u, cfgs[i + 1].tBar + 0.02, cfgs[i + 1].tBar + 0.11));
      r.visible = a > 0.01;
      if (!r.visible) return;
      const p0 = pts[i].pt, p1 = [lerp(p0[0], pts[i + 1].pt[0], a), lerp(p0[1], pts[i + 1].pt[1], a), lerp(p0[2], pts[i + 1].pt[2], a)];
      const dx = p1[0] - p0[0], dy = p1[1] - p0[1], dz = p1[2] - p0[2], len = Math.hypot(dx, dy, dz) || 1e-6;
      r.pos = [(p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2, (p0[2] + p1[2]) / 2];
      r.rot = quat.between([0, 1, 0], [dx / len, dy / len, dz / len]);
      r.scale = [0.0055, len, 0.0055];
    });
  };
  return s;
}

function a6() { // Continuous Bobby Broccoli canvas: WORDS vs PICTURE belts (rear) -> self-drawing red line -> swoop forward to blind arm closing on air
  const s = stage('cold');
  // Station 1 (rear): 2-bit decoder belts & similarity dials
  const tw = tower({ labels: false }), words = [...'PUTTHEBOWLONTHEPLATE'].map((c) => tile(c)), pics = Array.from({ length: 16 }, (_, i) => tile('', i / 15));
  tw.pos = [0.52, 0.008, -0.22];
  const b1 = belt(-0.75, 0.2, -0.32, words), b2 = belt(-0.75, 0.2, -0.12, pics);
  const dw = dial('WORDS  1.00', 1), dp = dial('PICTURE  0.18', 0.18);
  dw.pos = [-0.38, 0.008, -0.56]; dp.pos = [0.02, 0.008, -0.56];
  const cWords = calloutCard('WORDS', '', { accent: '#2d6a68', badge: '1.00', w: 0.30, h: 0.068, cw: 360 });
  const cPic = calloutCard('PICTURE', '', { accent: '#a8321f', badge: '0.18', w: 0.32, h: 0.068, cw: 380 });
  const cDec = calloutCard('2-BIT', 'DECODER', { accent: '#a8321f', w: 0.26, h: 0.068, cw: 300 });

  // Self-drawing red connector from greying picture belt to the blind robot arm in front
  const link = drawPath3D([[0.02, 0.014, -0.02], [-0.14, 0.014, 0.22], [-0.34, 0.014, 0.44]], { r: 0.0032, color: 'red' });

  // Station 2 (front): robot arm closing on empty air
  const T = task(s.root, { at: [0, 0, 0.48] });
  const blind = calloutCard('BLIND TO BOWL', '', { accent: '#a8321f', badge: '2-BIT', w: 0.38, h: 0.074, cw: 460 });

  s.root.add(b1, b2, tw, dw, dp, cWords, cPic, cDec, link, blind);

  s.cam = path([
    [0.00, [-0.36, 0.52, 0.96], [-0.24, 0.06, -0.24], 36],
    [0.42, [0.04, 0.42, 0.90], [0.00, 0.10, -0.28], 36],
    [0.68, [0.08, 0.36, 0.84], [-0.04, 0.12, -0.36], 35],
    [0.80, [-0.18, 0.28, 1.50], [-0.36, 0.08, 0.76], 38],
    [1.00, [-0.26, 0.19, 1.34], [-0.38, 0.08, 0.79], 36],
  ]);

  s.tick = (u, t, cam) => {
    const ct = cam(u).target;
    s.shadowCenter = [ct[0], 0, ct[2]];

    b1.run(t); b2.run(t);
    dp.set(lerp(1, 0.18, seg(u, 0.40, 0.68))); dw.set(1);

    const fadeOut = 1 - smooth(seg(u, 0.65, 0.71));
    const dA = smooth(seg(u, 0.06, 0.16)) * fadeOut;
    const wA = smooth(seg(u, 0.30, 0.40)) * fadeOut;
    const pA = smooth(seg(u, 0.50, 0.60)) * fadeOut;
    cWords.visible = wA > 0.01; cWords.pos = [-0.55, 0.25, -0.54]; cWords.scale = [wA, wA, 1];
    cPic.visible = pA > 0.01; cPic.pos = [-0.14, 0.25, -0.54]; cPic.scale = [pA, pA, 1];
    cDec.visible = dA > 0.01; cDec.pos = [0.06, 0.39, -0.14]; cDec.scale = [dA, dA, 1];

    link.set(smooth(seg(u, 0.66, 0.79)));

    T.set(seg(u, 0.72, 1.00), 'empty');
    const bA = smooth(seg(u, 0.83, 0.91));
    blind.visible = bA > 0.01;
    blind.pos = [-0.54, 0.17 + 0.005 * Math.sin(u * 20), 0.82];
    blind.scale = [bA, bA, 1];
  };
  s.shadowRadius = 2.0; return s;
}

export const B = { 4: [[1, a4]], 5: [[1, a5]], 6: [[1, a6]] };
