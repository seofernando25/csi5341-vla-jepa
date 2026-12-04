// Beats 4-6.
import { stage, task, LAYOUT, GB, kf, path } from './stage.js';
import { tower, setThin, shippingBox, label, calloutCard, drawPath3D, box, cyl, rod, FLOORS, floorH, C } from './props.js';
import { cvs } from './extras.js';
import { Node } from './node.js';
import { quat, smooth, seg, lerp, clamp } from './math.js';

const BOXH = GB * 2;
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
  const s = stage('warm'), tw = tower({ labels: true }), bx = shippingBox({ h: BOXH, cutaway: true, text: '' });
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
  const overCard = calloutCard('STILL OVER', '', { accent: '#a8321f', badge: '> 2 GB', w: 0.34, h: 0.072, cw: 420 });
  const rimTag = calloutCard('< 2 GB', '', { accent: '#a8321f', w: 0.16, h: 0.044, cw: 200 });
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
function a5() { // Single labeled hero tower (left) + live 3Blue1Brown precision-cliff coordinate plot (right)
  const s = stage('warm');
  const tw = tower({ w: 0.28, d: 0.22, floors: [['VISION 0.41B', 0.41, 'white'], ['EMBEDDINGS 0.31B', 0.31, 'kraft_dark'], ['LANGUAGE DECODER 1.41B', 1.41, 'kraft'], ['ACTION HEAD 0.16B', 0.16, 'orange']] });
  tw.pos = [-0.56, 0.008, 0.02];

  // Live 3Blue1Brown dark-slate coordinate plot board on the right
  const pcv = cvs(960, 620), pg = pcv.getContext('2d');
  const board = new Node(box(1, 1, 1, 'white').mesh, [1, 1, 1, 1]);
  board.tex = pcv; board.mode = 1; board.mat = [0.4, 0, 0.25];
  board.scale = [0.88, 0.57, 0.010];
  board.pos = [0.24, 0.31, -0.10];
  const stand = box(0.84, 0.014, 0.06, 'kraft_dark', 0.24, 0.015, -0.10);

  const cBit = calloutCard('16-BIT', 'DECODER WEIGHTS', { accent: '#2d6a68', w: 0.36, h: 0.074, cw: 420 });
  const cCliff = calloutCard('20/100', '2-BIT CLIFF', { accent: '#a8321f', w: 0.32, h: 0.074, cw: 380 });
  s.root.add(tw, stand, board, cBit, cCliff);

  const pts = [
    { bit: '16', val: 95, k: 1.00, u: 0.05 },
    { bit: '8',  val: 81, k: 0.50, u: 0.28 },
    { bit: '4',  val: 81, k: 0.25, u: 0.45 },
    { bit: '3',  val: 80, k: 0.19, u: 0.57 },
    { bit: '2',  val: 20, k: 0.10, u: 0.72 },
  ];
  const baseDecH = floorH(1.41, 1);

  let lastDraw = -1;
  const drawPlot = (prog) => {
    const key = Math.round(prog * 120);
    if (key === lastDraw) return;
    lastDraw = key;
    const W = 960, H = 620, xL = 110, xR = 890, yT = 92, yB = 520;
    pg.fillStyle = '#151a1d'; pg.fillRect(0, 0, W, H);
    pg.strokeStyle = 'rgba(250,247,240,0.14)'; pg.lineWidth = 3; pg.strokeRect(4, 4, W - 8, H - 8);

    // Header
    pg.fillStyle = '#faf7f0'; pg.font = '700 30px "Space Grotesk",sans-serif'; pg.textAlign = 'left'; pg.textBaseline = 'middle';
    pg.fillText('TASK SUCCESS VS. DECODER PRECISION', 44, 46);

    // Grid & Y-axis labels
    pg.font = '600 22px "IBM Plex Mono",monospace'; pg.textAlign = 'right';
    for (const yv of [0, 20, 40, 60, 80, 100]) {
      const y = yB - (yv / 100) * (yB - yT);
      pg.strokeStyle = yv === 20 ? 'rgba(255,123,107,0.22)' : 'rgba(250,247,240,0.09)';
      pg.lineWidth = 2; pg.beginPath(); pg.moveTo(xL, y); pg.lineTo(xR, y); pg.stroke();
      pg.fillStyle = 'rgba(250,247,240,0.55)';
      pg.fillText(`${yv}%`, xL - 16, y);
    }

    // X-axis labels
    const px = (i) => xL + (i / (pts.length - 1)) * (xR - xL);
    const py = (v) => yB - (v / 100) * (yB - yT);
    pg.textAlign = 'center';
    pts.forEach((pt, i) => {
      const x = px(i);
      pg.fillStyle = i === 4 ? '#ff7b6b' : 'rgba(250,247,240,0.75)';
      pg.font = '700 24px "IBM Plex Mono",monospace';
      pg.fillText(`${pt.bit}-BIT`, x, yB + 38);
    });

    // Draw curve progressively along segments 0..4 based on prog (0..4)
    for (let i = 0; i < pts.length - 1; i++) {
      const f = Math.max(0, Math.min(1, prog - i));
      if (f <= 0) continue;
      const x0 = px(i), y0 = py(pts[i].val), x1 = px(i + 1), y1 = py(pts[i + 1].val);
      pg.strokeStyle = i === 3 ? '#ff5c4d' : '#6ee7d8';
      pg.lineWidth = i === 3 ? 8 : 6; pg.lineCap = 'round';
      pg.beginPath(); pg.moveTo(x0, y0); pg.lineTo(lerp(x0, x1, f), lerp(y0, y1, f)); pg.stroke();
    }

    // Draw dots + numeric score callouts as each point is reached
    pts.forEach((pt, i) => {
      if (prog < i - 0.02) return;
      const x = px(i), y = py(pt.val), isCliff = i === 4;
      pg.fillStyle = isCliff ? '#ff5c4d' : '#6ee7d8';
      pg.beginPath(); pg.arc(x, y, isCliff ? 12 : 9, 0, Math.PI * 2); pg.fill();
      pg.fillStyle = isCliff ? '#ff7b6b' : '#faf7f0';
      pg.font = isCliff ? '700 32px "IBM Plex Mono",monospace' : '700 24px "IBM Plex Mono",monospace';
      pg.textAlign = 'center';
      pg.fillText(`${pt.val}/100`, x, isCliff ? y - 30 : y - 24);
    });
    pcv._dirty = true;
  };

  s.cam = path([
    [0.00, [-0.14, 0.34, 1.56], [-0.08, 0.24, -0.04], 38],
    [0.45, [-0.02, 0.34, 1.62], [-0.02, 0.25, -0.05], 38],
    [0.78, [0.04, 0.34, 1.58], [0.02, 0.25, -0.05], 37],
    [1.00, [0.06, 0.33, 1.56], [0.04, 0.25, -0.05], 37],
  ]);

  s.tick = (u) => {
    // Map u -> continuous index 0..4 across [16, 8, 4, 3, 2] bits
    let prog = 0;
    for (let i = 0; i < pts.length - 1; i++) {
      prog += smooth(seg(u, pts[i].u, pts[i + 1].u));
    }
    drawPlot(prog);

    // Smoothly thin the single labeled LANGUAGE DECODER floor on the left
    const idx = Math.min(3, Math.floor(prog)), frac = prog - idx;
    const k = lerp(pts[idx].k, pts[idx + 1].k, frac);
    const dec = tw.floors[2], act = tw.floors[3];
    const decH = Math.max(0.014, baseDecH * k);
    dec.kids[0].scale[1] = decH; dec.kids[0].pos[1] = decH / 2; dec.kids[1].pos[1] = decH + 0.002;
    if (dec.kids[2]) { dec.kids[2].pos[1] = decH / 2; dec.kids[2].scale[1] = Math.min(0.028, decH * 0.72); }
    act.pos = [0, dec.base + decH + 0.004, 0];

    // At 2-bit cliff (u > 0.68), decoder turns crimson and top action head tilts off
    const redMix = smooth(seg(u, 0.66, 0.74));
    dec.kids[0].color = [lerp(C.kraft[0], C.red[0], redMix), lerp(C.kraft[1], C.red[1], redMix), lerp(C.kraft[2], C.red[2], redMix), 1];
    const sag = smooth(seg(u, 0.70, 0.84));
    act.rot = quat.euler(0.08 * sag, 0.12 * sag, -sag * 0.42);
    act.pos = [sag * 0.05, dec.base + decH + 0.004 - sag * 0.015, 0];

    const bA = smooth(seg(u, 0.04, 0.14)) * (1 - smooth(seg(u, 0.68, 0.74)));
    cBit.visible = bA > 0.01; cBit.pos = [-0.74, 0.42, 0.04]; cBit.scale = [bA, bA, 1];
    const cA = smooth(seg(u, 0.74, 0.84));
    cCliff.visible = cA > 0.01; cCliff.pos = [-0.72, 0.36, 0.04]; cCliff.scale = [cA, cA, 1];
  };
  s.shadowRadius = 2.2; return s;
}

function a6() { // Top-down documentary split-channel board (TEXT 1.00 intact vs CAMERA 0.18 pixelated collapse) -> swoop down to blind arm
  const s = stage('cold');

  // Top-down inspection board lying flat on the cutting mat
  const bcv = cvs(1280, 680), bg = bcv.getContext('2d');
  const board = box(1.32, 0.012, 0.70, [1, 1, 1, 1], -0.02, 0.014, -0.08);
  board.tex = bcv; board.mode = 1; board.mat = [0.35, 0, 0.25];

  // Self-drawing red connector from the corrupted CAMERA channel forward to the blind arm
  const link = drawPath3D([[0.20, 0.022, 0.26], [-0.08, 0.022, 0.48], [-0.34, 0.022, 0.66]], { r: 0.0036, color: 'red' });

  // Station 2 (front): real robot arm closing on empty air
  const T = task(s.root, { at: [0, 0, 0.72] });
  const blind = calloutCard('BLIND TO BOWL', '', { accent: '#a8321f', badge: '2-BIT', w: 0.38, h: 0.074, cw: 460 });
  s.root.add(board, link, blind);

  let lastKey = -1;
  const drawBoard = (u) => {
    const key = Math.round(u * 100);
    if (key === lastKey) return;
    lastKey = key;
    const W = 1280, H = 680, gateX = 620;
    bg.fillStyle = '#14191d'; bg.fillRect(0, 0, W, H);
    bg.strokeStyle = 'rgba(250,247,240,0.14)'; bg.lineWidth = 4; bg.strokeRect(4, 4, W - 8, H - 8);

    // Channel divider
    bg.fillStyle = 'rgba(250,247,240,0.08)'; bg.fillRect(36, 338, W - 72, 2);

    // Center 2-BIT QUANTIZATION GATE
    bg.fillStyle = 'rgba(255,92,77,0.16)'; bg.fillRect(gateX - 44, 34, 88, H - 68);
    bg.strokeStyle = '#ff5c4d'; bg.lineWidth = 3; bg.strokeRect(gateX - 44, 34, 88, H - 68);
    bg.save(); bg.translate(gateX, H / 2); bg.rotate(-Math.PI / 2);
    bg.fillStyle = '#ff7b6b'; bg.font = '700 26px "IBM Plex Mono",monospace'; bg.textAlign = 'center'; bg.textBaseline = 'middle';
    bg.fillText('2-BIT DECODER GATE', 0, 0);
    bg.restore();

    // ---- TOP CHANNEL: TEXT INSTRUCTION (stays 1.00 intact) ----
    bg.fillStyle = '#6ee7d8'; bg.font = '700 22px "IBM Plex Mono",monospace'; bg.textAlign = 'left'; bg.textBaseline = 'middle';
    bg.fillText('CHANNEL 1  /  TEXT INSTRUCTION', 44, 62);
    const toks = ['PUT', 'BOWL', 'ON', 'PLATE'];
    const txtIn = smooth(seg(u, 0.06, 0.24)), txtOut = smooth(seg(u, 0.26, 0.44));
    toks.forEach((tk, i) => {
      const bx = 52 + i * 124;
      bg.fillStyle = `rgba(45,106,104,${0.25 + 0.55 * txtIn})`;
      bg.fillRect(bx, 136, 108, 66);
      bg.strokeStyle = '#6ee7d8'; bg.lineWidth = 2; bg.strokeRect(bx, 136, 108, 66);
      bg.fillStyle = '#faf7f0'; bg.font = '700 26px "Space Grotesk",sans-serif'; bg.textAlign = 'center';
      bg.fillText(tk, bx + 54, 170);
      if (txtOut > 0.01) {
        const ox = gateX + 76 + i * 124;
        bg.fillStyle = `rgba(45,106,104,${0.25 + 0.55 * txtOut})`;
        bg.fillRect(ox, 136, 108, 66);
        bg.strokeStyle = '#6ee7d8'; bg.lineWidth = 2; bg.strokeRect(ox, 136, 108, 66);
        bg.fillStyle = `rgba(250,247,240,${txtOut})`;
        bg.fillText(tk, ox + 54, 170);
      }
    });
    // Similarity bar for TEXT = 1.00
    bg.fillStyle = 'rgba(250,247,240,0.12)'; bg.fillRect(gateX + 76, 246, 360, 22);
    bg.fillStyle = '#6ee7d8'; bg.fillRect(gateX + 76, 246, 360 * txtOut, 22);
    bg.fillStyle = '#6ee7d8'; bg.font = '700 28px "IBM Plex Mono",monospace'; bg.textAlign = 'left';
    bg.fillText(txtOut > 0.05 ? 'MATCH  1.00' : '', gateX + 452, 258);

    // ---- BOTTOM CHANNEL: CAMERA IMAGE (collapses to 0.18 static) ----
    bg.fillStyle = '#ff7b6b'; bg.font = '700 22px "IBM Plex Mono",monospace'; bg.textAlign = 'left';
    bg.fillText('CHANNEL 2  /  CAMERA IMAGE', 44, 382);
    // Clean input camera thumbnail on left
    const ix = 160, iy = 426, iw = 280, ih = 188;
    bg.fillStyle = '#29483b'; bg.fillRect(ix, iy, iw, ih);
    bg.strokeStyle = 'rgba(250,247,240,0.35)'; bg.lineWidth = 3; bg.strokeRect(ix, iy, iw, ih);
    bg.fillStyle = '#efe9da'; bg.beginPath(); bg.ellipse(ix + 178, iy + 96, 56, 38, 0, 0, Math.PI * 2); bg.fill();
    bg.fillStyle = '#e88637'; bg.beginPath(); bg.ellipse(ix + 96, iy + 114, 34, 24, 0, 0, Math.PI * 2); bg.fill();
    bg.fillStyle = 'rgba(250,247,240,0.75)'; bg.font = '600 18px "IBM Plex Mono",monospace'; bg.textAlign = 'center';
    bg.fillText('ORIGINAL  16-BIT', ix + iw / 2, iy + ih + 26);

    // Corrupted 2-bit output thumbnail on right: collapses into coarse blocky static
    const collapse = smooth(seg(u, 0.42, 0.66));
    const ox = gateX + 86, oy = 426;
    if (collapse > 0.01) {
      bg.fillStyle = '#24292b'; bg.fillRect(ox, oy, iw, ih);
      const cell = Math.round(lerp(8, 28, collapse));
      let seed = 42;
      const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
      for (let gx = 0; gx < iw; gx += cell) {
        for (let gy = 0; gy < ih; gy += cell) {
          const v = Math.floor(lerp(52, 42 + rnd() * 68, collapse));
          bg.fillStyle = `rgb(${v},${v + 4},${v + 2})`;
          bg.fillRect(ox + gx, oy + gy, cell - 1, cell - 1);
        }
      }
      bg.strokeStyle = '#ff5c4d'; bg.lineWidth = 3; bg.strokeRect(ox, oy, iw, ih);
      bg.fillStyle = '#ff7b6b'; bg.font = '700 18px "IBM Plex Mono",monospace'; bg.textAlign = 'center';
      bg.fillText('2-BIT FEATURES  (LOST)', ox + iw / 2, oy + ih + 26);
    }
    const sim = lerp(1.0, 0.18, collapse);
    bg.fillStyle = 'rgba(250,247,240,0.12)'; bg.fillRect(ox + iw + 24, oy + 80, 180, 22);
    bg.fillStyle = collapse > 0.3 ? '#ff5c4d' : '#6ee7d8';
    bg.fillRect(ox + iw + 24, oy + 80, 180 * sim, 22);
    bg.fillStyle = collapse > 0.3 ? '#ff7b6b' : '#faf7f0';
    bg.font = '700 32px "IBM Plex Mono",monospace'; bg.textAlign = 'left';
    bg.fillText(collapse > 0.02 ? sim.toFixed(2) : '', ox + iw + 24, oy + 52);
    bcv._dirty = true;
  };

  // Top-down documentary camera -> smooth swoop down and forward to the blind arm closing on air
  s.cam = path([
    [0.00, [-0.02, 1.32, 0.10], [-0.02, 0.02, -0.08], 38],
    [0.64, [-0.02, 1.24, 0.14], [-0.02, 0.02, -0.06], 37],
    [0.78, [-0.18, 0.30, 1.72], [-0.36, 0.08, 1.00], 38],
    [1.00, [-0.26, 0.19, 1.56], [-0.38, 0.08, 1.03], 36],
  ]);

  s.tick = (u, t, cam) => {
    const ct = cam(u).target;
    s.shadowCenter = [ct[0], 0, ct[2]];
    drawBoard(u);
    link.set(smooth(seg(u, 0.64, 0.78)));
    T.set(seg(u, 0.70, 1.00), 'empty');
    const bA = smooth(seg(u, 0.82, 0.90));
    blind.visible = bA > 0.01;
    blind.pos = [-0.62, 0.17 + 0.005 * Math.sin(u * 20), 1.06];
    blind.scale = [bA, bA, 1];
  };
  s.shadowRadius = 2.2; return s;
}

export const B = { 4: [[1, a4]], 5: [[1, a5]], 6: [[1, a6]] };
