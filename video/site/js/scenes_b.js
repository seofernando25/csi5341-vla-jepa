// Beats 4-6.
import { stage, task, LAYOUT, GB, kf, path } from './stage.js';
import { tower, setThin, shippingBox, label, calloutCard, box, cyl, rod, FLOORS, floorH, C } from './props.js';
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
    ['VISION ENCODER', 'reads the camera', '#9e9788', '0.41B'],
    ['EMBEDDINGS', 'maps tokens to vectors', '#8c643c', '0.31B'],
    ['LANGUAGE DECODER', 'the biggest floor by far', '#b88952', '1.41B'],
    ['WORLD MODEL', 'training only — never called', '#2d6a68', '0.49B'],
    ['ACTION HEAD', 'turns it into arm motion', '#d47324', '0.16B'],
  ];
  const callouts = tw.floors.map((_, i) => {
    const [title, sub, accent, badge] = specs[i];
    const card = calloutCard(title, sub, { accent, badge, w: 0.44, h: 0.095 });
    const line = box(1, 0.0035, 0.0035, 'ink', 0, 0, 0); line.overlay = true; line.shadow = false;
    const dot = cyl(0.006, 0.004, 'ink', 0, 0, 0); dot.rot = quat.euler(Math.PI / 2, 0, 0); dot.overlay = true; dot.shadow = false;
    s.root.add(line, dot, card);
    return { card, line, dot };
  });
  // Rim comparison line + crisp overlay badges for Act 2 & 3
  const rim = box(1, 0.004, 0.004, 'red', 0, BOXH, z0 + 0.14); rim.overlay = true; rim.shadow = false;
  const freeCard = calloutCard('FREE TO DROP', 'never called at runtime', { accent: '#2d6a68', badge: '−0.49B', w: 0.36, h: 0.082 });
  const overCard = calloutCard('STILL OVER', '4 floors exceed the 4 GB rim', { accent: '#a8321f', badge: '> 4 GB', w: 0.38, h: 0.082 });
  const rimTag = calloutCard('4 GB LIMIT', '', { accent: '#a8321f', w: 0.18, h: 0.044 });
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
    const bxIn = smooth(seg(u, 0.56, 0.68));
    bx.pos[0] = lerp(1.35, bxX, bxIn);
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
function a5a() { // thinner and thinner decoder stock; two bits sags
  const s = stage('warm'), bits = [[8, 0.5], [4, 0.25], [3, 0.19], [2, 0.1]], towers = bits.map(([b, k], i) => { const t = stack(-0.7 + i * 0.47, SPEC(k), 0.24, 0.2); t.pos[2] = -0.1; s.root.add(t, label(`${b}-BIT`, 0.04, { font: 'stencil', flat: true }).at(-0.7 + i * 0.47, 0.008, 0.11)); return t; });
  s.cam = path([[0, [-0.25, 0.4, 1.7], [-0.25, 0.14, 0], 38], [1, [-0.1, 0.35, 1.5], [-0.05, 0.14, 0], 38]]);
  const last = towers[3], tilt = last.floors[3];
  s.tick = (u) => {
    const sag = seg(u, 0.55, 0.9);
    towers.forEach((t, i) => { t.floors[2].pos[1] = t.floors[2].base; const rest = t.floors.slice(3); rest.forEach((f) => { f.pos[1] = f.base; }); });
    last.floors[3].rot = quat.euler(0, 0, sag * 0.4); last.floors[3].pos = [sag * 0.05, last.floors[3].base - sag * 0.012, 0];
    last.floors[2].scale[1] = 1 - sag * 0.35; last.floors[3].pos[1] -= sag * 0.01;
    last.rot = quat.euler(0, 0, sag * 0.15); last.pos[0] = -0.7 + 3 * 0.47 + sag * 0.04;
  };
  return s;
}

function a5b() { // columns 81 / 81 / 80 / 20
  const s = stage('warm'), vals = [81, 81, 80, 20], names = ['8-BIT', '4-BIT', '3-BIT', '2-BIT'], cols = vals.map((v, i) => {
    const g = new Node(), c = box(0.2, 1, 0.2, i === 3 ? 'red' : 'kraft'); c.pos = [0, 0.5, 0]; g.pos = [-0.7 + i * 0.47, 0, 0]; g.add(c, label(names[i], 0.04, { font: 'stencil', flat: true }).at(0, 0.008, 0.16));
    const v_ = label(String(v), 0.09, { font: 'marker', color: i === 3 ? '#a8321f' : '#2b2118' }); g.add(v_); g.c = c; g.v = v_; s.root.add(g); return g;
  });
  s.root.add(box(2.1, 0.004, 0.004, 'ink', -0.0, 0.4, 0.12), label('out of 100 attempts', 0.035, { color: '#5a3a1c' }).at(0.0, 0.62, -0.2));
  s.cam = path([[0, [0.0, 0.6, 2.4], [-0.05, 0.3, 0], 38], [1, [0.0, 0.55, 2.2], [-0.05, 0.3, 0], 38]]);
  s.tick = (u) => cols.forEach((g, i) => { const h = Math.max(0.001, vals[i] * 0.005 * seg(u, 0.05 + i * 0.1, 0.35 + i * 0.1)); g.c.scale[1] = h; g.c.pos[1] = h / 2; g.v.pos = [0, h + 0.07, 0.11]; g.v.visible = h > 0.05; });
  return s;
}

function a6a() { // two belts: words crisp, picture greying
  const s = stage('cold'), tw = tower({ labels: false }), words = [...'PUTTHEBOWLONTHEPLATE'].map((c) => tile(c)), pics = Array.from({ length: 16 }, (_, i) => tile('', i / 15));
  tw.pos = [0.5, 0, 0.0]; const b1 = belt(-0.75, 0.2, -0.1, words), b2 = belt(-0.75, 0.2, 0.1, pics);
  const dw = dial('WORDS  1.00', 1), dp = dial('PICTURE  0.18', 0.18); dw.pos = [-0.35, 0, -0.35]; dp.pos = [0.0, 0, -0.35];
  s.root.add(b1, b2, tw, dw, dp, label('2-BIT DECODER', 0.03, { font: 'stencil' }).at(0.5, 0.27, 0.12));
  s.cam = path([[0, [-0.4, 0.55, 1.1], [-0.3, 0.04, 0.0], 36], [0.55, [0.05, 0.4, 1.0], [0.0, 0.08, -0.05], 34], [1, [0.12, 0.28, 0.85], [-0.05, 0.1, -0.2], 34]]);
  s.tick = (u, t) => { b1.run(t); b2.run(t); dp.set(lerp(1, 0.18, seg(u, 0.4, 0.8))); dw.set(1); };
  s.shadowRadius = 1.6; return s;
}

function a6b() { // the arm closes on air
  const s = stage('cold'), T = task(s.root), q = label('?', 0.08, { color: '#a8321f' });
  q.pos = [-0.5, 0.2, 0.37]; s.root.add(q);
  s.cam = path([[0, [-0.2, 0.25, 0.95], [-0.38, 0.07, 0.3], 40], [1, [-0.28, 0.14, 0.78], [-0.4, 0.07, 0.33], 34]]);
  s.tick = (u) => { T.set(u, 'empty'); q.visible = u > 0.5; q.pos[1] = 0.2 + 0.01 * Math.sin(u * 20); };
  return s;
}
export const B = { 4: [[1, a4]], 5: [[0.6, a5a], [0.4, a5b]], 6: [[0.65, a6a], [0.35, a6b]] };
