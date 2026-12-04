// Unified zero-cut 3D documentary studio world across all 10 beats (g in [0, 10]).
// Every beat is a physical zone on one persistent studio floor; one continuous Hermite camera glides across the entire film.
import { stage, task, LAYOUT, GB, path } from './stage.js';
import {
  tower, setThin, shippingBox, calloutCard, docHighlight, displayMonitor, posTerminal,
  receiptCanvas, moveCard, polaroid, label, box, cyl, rod, C, UP, FLOORS, floorH,
} from './props.js';
import { agent, flag, kitchenScale, field, cvs } from './extras.js';
import { cuttingMatTex } from './workshop.js';
import { asset } from './glb.js';
import { capsuleShellGeom, capsuleSeamBandGeom, capsuleBeadsGeom, planeGeom } from './geom.js';
import { Node } from './node.js';
import { quat, smooth, seg, lerp, clamp } from './math.js';

const BOXH = GB * 2, PACKED = 0.226, Y0 = 0.056;

export function buildWorld() {
  const s = stage('warm', { w: 68, d: 46, wall: false, mat: false, props: false });

  // Continuous 3D Forma architectural studio wall (13 beveled acoustic-slat & steel-pilaster bays; lowers into floor during Beat 3 reveal)
  const scrim = Object.assign(new Node(), { _atomic: 'env' });
  const wallBays = [];
  for (let i = -2; i <= 10; i++) {
    const bay = asset('studio_wall');
    const bx = i * 2.40;
    bay.pos = [bx, 0, 0];
    bay.kids.forEach((k) => { k.shadow = false; });
    scrim.add(bay);
    wallBays.push([bx, bay]);
  }
  scrim.pos = [0, 0, -0.84];

  // Shared tournament-green wool baize felt texture for studio workbenches
  const matTex = cuttingMatTex(1536, 810);
  const padFeltG = planeGeom();
  const stationPad = (x, z, w = 1.60, d = 1.06) => {
    const g = new Node();
    const rw = 0.030, rh = Y0 + 0.004; // 4mm raised pool-table walnut cushion rim around the flush felt bed
    // Solid walnut sub-deck underneath the felt bed (enclosed by rails, 12mm below Y0)
    const sub = box(w, 0.044, d, [0.28, 0.18, 0.11, 1], x, 0.022, z);
    sub.mat = [0.65, 0.04, 0];
    // Plush baize felt bed (flat top-only plane at exact Y0 — zero UV smearing on side edges)
    const felt = new Node(padFeltG, [1, 1, 1, 1]);
    felt.tex = matTex; felt.mode = 1; felt.mat = [0.97, 0.0, 0.0]; felt.shadow = false;
    felt.pos = [x, Y0, z]; felt.rot = quat.euler(-Math.PI / 2, 0, 0); felt.scale = [w, d, 1];
    // 4 clean satin-walnut perimeter cushion rails framing the felt bed
    const mkRail = (bw, bd, px, pz) => {
      const r = box(bw, rh, bd, [0.30, 0.19, 0.11, 1], px, rh * 0.5, pz);
      r.mat = [0.38, 0.06, 0];
      return r;
    };
    const rN = mkRail(w, rw, x, z - d * 0.5 - rw * 0.5);
    const rS = mkRail(w, rw, x, z + d * 0.5 + rw * 0.5);
    const rW = mkRail(rw, d, x - w * 0.5 - rw * 0.5, z);
    const rE = mkRail(rw, d, x + w * 0.5 + rw * 0.5, z);
    g.add(sub, felt, rN, rS, rW, rE);
    // 4 brushed-brass corner inlays at the mitered walnut rail corners
    for (const sx of [-1, 1]) for (const sz of [-1, 1]) {
      const c = box(rw, rh, rw, [0.70, 0.54, 0.28, 1], x + sx * (w * 0.5 + rw * 0.5), rh * 0.5, z + sz * (d * 0.5 + rw * 0.5));
      c.mat = [0.26, 0.85, 0];
      g.add(c);
    }
    return g;
  };

  // =========================================================================
  // ZONE A (x = 0.0): Hero workbench (Beats 1, 2-right, 3, 4, 5-left)
  // =========================================================================
  const heroPad = stationPad(0.02, 0.08, 1.50, 1.00);
  const heroGrp = new Node(); heroGrp.pos = [0, Y0, 0];
  const T_hero = task(heroGrp, { at: [0, 0, 0] });
  const tw_hero = tower({ labels: true });
  const twHome = [0.12, 0.0, 0.04];
  tw_hero.pos = [...twHome];

  // Beat 1 props
  const bx1 = shippingBox({ h: BOXH, text: '< 2 GB', sub: 'EDGE DEVICE' });
  bx1.pos = [0.54, 0, 0.04];
  const cModel1 = calloutCard('VLA-JEPA', '', { accent: '#2d6a68', badge: '2.77B', w: 0.42, h: 0.072, cw: 460 });
  const cBench1 = calloutCard('95%', '', { accent: '#2d6a68', badge: '475 / 500', w: 0.36, h: 0.072, cw: 420 });
  heroGrp.add(tw_hero, bx1, cModel1, cBench1);

  // Beat 3 hero props (Polaroid, upright instruction ticket, 7 move cards, 280-step counter)
  const pol3 = polaroid(0.13, 'assets/real-rollout.jpg');
  const tcv3 = cvs(420, 128), tx3 = tcv3.getContext('2d');
  tx3.fillStyle = '#f5f1e6'; tx3.fillRect(0, 0, 420, 128);
  tx3.strokeStyle = '#8c643c'; tx3.lineWidth = 8; tx3.strokeRect(8, 8, 404, 112);
  tx3.fillStyle = '#8c643c'; tx3.font = '700 22px "IBM Plex Mono",monospace'; tx3.textAlign = 'center'; tx3.textBaseline = 'middle';
  tx3.fillText('INSTRUCTION', 210, 36);
  tx3.fillStyle = '#1c1a17'; tx3.font = '700 30px "Space Grotesk",sans-serif';
  tx3.fillText('PUT BOWL ON PLATE', 210, 82);
  const ticket3 = new Node(box(1, 1, 1, 'white').mesh, [1, 1, 1, 1]);
  ticket3.tex = tcv3; ticket3.mode = 1;
  const cards3 = Array.from({ length: 7 }, (_, i) => moveCard(i, [Math.cos(i * 0.9), Math.sin(i * 1.3), 0.4 + 0.1 * i % 1.1]));
  const ctr3 = cvs(256, 120), cx3 = ctr3.getContext('2d');
  const cn3 = Object.assign(new Node(), { _atomic: 'counter' });
  const cn3Body = box(0.20, 0.12, 0.04, 'kraft_dark', 0, 0.060, 0);
  const cd3 = new Node(cn3Body.mesh, [1, 1, 1, 1]);
  cd3.tex = ctr3; cd3.mode = 1; cd3.mat = [0.3, 0, 0.4]; cd3.scale = [0.17, 0.084, 0.004]; cd3.pos = [0, 0.062, 0.022];
  cn3.pos = [0.56, 0.0, 0.18]; cn3.add(cn3Body, cd3);
  let lastStep3 = -1;
  const drawStep3 = (n) => {
    if (n === lastStep3) return; lastStep3 = n;
    cx3.fillStyle = '#26301f'; cx3.fillRect(0, 0, 256, 120);
    cx3.fillStyle = '#e8d9a0'; cx3.font = 'bold 74px "Courier New",monospace'; cx3.textAlign = 'center'; cx3.textBaseline = 'middle';
    cx3.fillText(String(n).padStart(3, '0'), 128, 48);
    cx3.font = '20px monospace'; cx3.fillText('STEP  /  280', 128, 100);
    ctr3._dirty = true;
  };
  heroGrp.add(pol3, ticket3, ...cards3, cn3);

  // Beat 3: 500-table full-scale 1:1 warehouse centered on cell #262 (shown only while scrim is down)
  const heroIdx = 10 * 25 + 12;
  const warehouse = Object.assign(field({ cols: 25, rows: 20, cellX: 2.50, cellZ: 1.82, scale: 1.0, skipHero: heroIdx }), { _atomic: 'env' });
  const cBar3 = calloutCard('500 POSITIONS', '', { accent: '#a8321f', badge: '25 MISSES', w: 5.8, h: 1.05, cw: 620 });

  // Beat 4 props (attached to heroGrp so they share tw_hero directly with zero cut!)
  const bx4 = shippingBox({ h: BOXH, cutaway: true, text: '' });
  bx4.pos = [0.64, 0, 0.04];
  const specs4 = [
    ['VISION', '', '#9e9788', '0.41B'],
    ['EMBEDDINGS', '', '#8c643c', '0.31B'],
    ['DECODER', '', '#b88952', '1.41B'],
    ['WORLD MODEL', 'TRAINING ONLY', '#2d6a68', '0.49B'],
    ['ACTION HEAD', '', '#d47324', '0.16B'],
  ];
  const callouts4 = tw_hero.floors.map((_, i) => {
    const [title, sub, accent, badge] = specs4[i];
    const card = calloutCard(title, sub, { accent, badge, w: 0.44, h: 0.095 });
    const line = box(1, 0.003, 0.003, 'paper', 0, 0, 0); line.overlay = true; line.shadow = false;
    const dot = cyl(0.006, 0.004, 'paper', 0, 0, 0); dot.rot = quat.euler(Math.PI / 2, 0, 0); dot.overlay = true; dot.shadow = false;
    heroGrp.add(line, dot, card);
    return { card, line, dot };
  });
  const freeCard4 = calloutCard('FREE', '', { accent: '#2d6a68', badge: '-0.49B', w: 0.30, h: 0.072, cw: 360 });
  const overCard4 = calloutCard('STILL OVER', '', { accent: '#a8321f', badge: '> 2 GB', w: 0.34, h: 0.072, cw: 420 });
  const rimTag4 = calloutCard('< 2 GB', '', { accent: '#a8321f', w: 0.16, h: 0.044, cw: 200 });
  heroGrp.add(bx4, freeCard4, overCard4, rimTag4);

  // =========================================================================
  // ZONE B (x = -1.35): Beat 2 POS terminal + upward thermal receipt
  // =========================================================================
  const grp2 = new Node();
  const prX = -1.35, prZ = 0.06;
  grp2.add(stationPad(prX, prZ, 0.90, 0.85));
  const pr2 = Object.assign(posTerminal({ screenTitle: 'VLA-JEPA BILL', line1: '5.6 GB  VRAM', line2: '73 ms / STEP', badge: 'OVER < 2 GB LIMIT' }), { _atomic: 'posTerminal' });
  pr2.pos = [prX, Y0, prZ];
  pr2.rot = quat.euler(0, 0.22, 0);
  const rcTex2 = receiptCanvas('THE BILL', [['WEIGHTS', '5.6 GB'], ['PER 7-ACTION', '73 ms'], '-', ['EDGE TARGET', '< 2 GB'], ['OVER BY', '+3.6 GB']]);
  const rcW2 = 0.132, rcH2 = (rcW2 * rcTex2.height) / rcTex2.width, N2 = 24;
  const paper2 = new Node(); paper2.pos = [0, 0.126, -0.114];
  const strips2 = Array.from({ length: N2 }, () => {
    const st = new Node(UP, [1, 1, 1, 1]); st.tex = rcTex2; st.mode = 1; st.mat = [0.88, 0, 0]; st.shadow = true;
    paper2.add(st); return st;
  });
  pr2.add(paper2);
  const cRule2 = calloutCard('NO RETRAINING', 'PACK SHIPPED WEIGHTS', { accent: '#2d6a68', w: 0.44, h: 0.080, cw: 520 });
  grp2.add(pr2, cRule2);

  // =========================================================================
  // ZONE C (x = 1.04): Beat 5 live 3Blue1Brown precision-cliff plot board (right of tw_hero)
  // =========================================================================
  const grp5 = new Node();
  const pcv5 = cvs(960, 620), pg5 = pcv5.getContext('2d'); pcv5._dynamic = true;
  const board5 = displayMonitor(0.88, 0.57, pcv5, { flat: false, stand: true, emissive: 0.35, bezel: 0.016, depth: 0.022 });
  board5.pos = [1.04, Y0 + 0.355, -0.14];
  const cBit5 = calloutCard('DECODER', '16-2 BIT', { accent: '#2d6a68', w: 0.36, h: 0.074, cw: 420 });
  grp5.add(board5, cBit5);

  const pts5 = [
    { bit: '16', val: 95, k: 1.00, u: 0.20 },
    { bit: '8',  val: 81, k: 0.50, u: 0.44 },
    { bit: '4',  val: 81, k: 0.25, u: 0.56 },
    { bit: '3',  val: 80, k: 0.19, u: 0.66 },
    { bit: '2',  val: 20, k: 0.10, u: 0.80 },
  ];
  let lastDraw5 = -1;
  const drawPlot5 = (prog) => {
    const key = Math.round(prog * 600);
    if (key === lastDraw5) return; lastDraw5 = key;
    const W = 960, H = 620, xAxis = 108, xL = 185, xR = 855, yT = 108, yB = 516;
    pg5.fillStyle = '#151a1d'; pg5.fillRect(0, 0, W, H);
    pg5.strokeStyle = 'rgba(250,247,240,0.14)'; pg5.lineWidth = 3; pg5.strokeRect(4, 4, W - 8, H - 8);
    pg5.fillStyle = '#faf7f0'; pg5.font = '700 28px "Space Grotesk",sans-serif'; pg5.textAlign = 'left'; pg5.textBaseline = 'middle';
    pg5.fillText('TASK SUCCESS VS. DECODER PRECISION', 44, 48);
    pg5.font = '600 20px "IBM Plex Mono",monospace'; pg5.textAlign = 'right';
    for (const yv of [0, 20, 40, 60, 80, 100]) {
      const y = yB - (yv / 100) * (yB - yT);
      pg5.strokeStyle = yv === 20 ? 'rgba(255,123,107,0.22)' : 'rgba(250,247,240,0.09)';
      pg5.lineWidth = 2; pg5.beginPath(); pg5.moveTo(xAxis, y); pg5.lineTo(xR + 36, y); pg5.stroke();
      pg5.fillStyle = 'rgba(250,247,240,0.52)'; pg5.fillText(`${yv}%`, xAxis - 14, y);
    }
    const px = (i) => xL + (i / (pts5.length - 1)) * (xR - xL);
    const py = (v) => yB - (v / 100) * (yB - yT);
    pg5.textAlign = 'center';
    pts5.forEach((pt, i) => {
      pg5.fillStyle = i === 4 ? '#ff7b6b' : 'rgba(250,247,240,0.75)';
      pg5.font = '700 23px "IBM Plex Mono",monospace'; pg5.fillText(`${pt.bit}-BIT`, px(i), yB + 42);
    });
    for (let i = 0; i < pts5.length - 1; i++) {
      const f = Math.max(0, Math.min(1, prog - i));
      if (f <= 0) continue;
      const x0 = px(i), y0 = py(pts5[i].val), x1 = px(i + 1), y1 = py(pts5[i + 1].val);
      pg5.strokeStyle = i === 3 ? '#ff5c4d' : '#6ee7d8';
      pg5.lineWidth = i === 3 ? 7 : 5; pg5.lineCap = 'round';
      pg5.beginPath(); pg5.moveTo(x0, y0); pg5.lineTo(lerp(x0, x1, f), lerp(y0, y1, f)); pg5.stroke();
    }
    pts5.forEach((pt, i) => {
      if (prog < i - 0.02) return;
      const x = px(i), y = py(pt.val), isCliff = i === 4;
      pg5.fillStyle = isCliff ? '#ff5c4d' : '#6ee7d8';
      pg5.beginPath(); pg5.arc(x, y, isCliff ? 11 : 8, 0, Math.PI * 2); pg5.fill();
      pg5.fillStyle = isCliff ? '#ff7b6b' : '#faf7f0';
      pg5.font = isCliff ? '700 28px "IBM Plex Mono",monospace' : '700 22px "IBM Plex Mono",monospace';
      pg5.textAlign = 'center';
      // Place 20/100 cleanly BELOW the red dot so it never touches the steep incoming red line; place 95/100 cleanly above-right of Y-axis
      pg5.fillText(`${pt.val}/100`, x, isCliff ? y + 36 : y - 26);
    });
    pcv5._dirty = true;
  };

  // =========================================================================
  // ZONE D (x = 3.10): Beat 6 top-down split-channel board + blind arm
  // =========================================================================
  const x6 = 3.10;
  const grp6 = new Node();
  grp6.add(stationPad(x6, 0.25, 1.85, 1.75));
  const bcv6 = cvs(1280, 680), bg6 = bcv6.getContext('2d'); bcv6._dynamic = true;
  const board6 = displayMonitor(1.32, 0.70, bcv6, { flat: true, emissive: 0.32, bezel: 0.018, depth: 0.022 });
  board6.pos = [x6, Y0, -0.08];
  const arm6Grp = new Node(); arm6Grp.pos = [x6, Y0, 0.72];
  const T6 = task(arm6Grp, { at: [0, 0, 0] });
  const blind6 = calloutCard('BLIND TO BOWL', '', { accent: '#a8321f', badge: '2-BIT', w: 0.38, h: 0.074, cw: 460 });
  grp6.add(board6, arm6Grp, blind6);

  const qCv6 = cvs(16, 12), qg6 = qCv6.getContext('2d', { willReadFrequently: true });
  const realImg6 = typeof Image !== 'undefined' ? new Image() : null;
  let lastKey6 = -1;
  if (realImg6) { realImg6.crossOrigin = 'anonymous'; realImg6.onload = () => { lastKey6 = -1; }; realImg6.src = 'assets/real-rollout.jpg'; }
  const drawBoard6 = (u) => {
    const key = Math.round(u * 800);
    if (key === lastKey6) return; lastKey6 = key;
    const W = 1280, H = 680, gateX = 620;
    bg6.fillStyle = '#14191d'; bg6.fillRect(0, 0, W, H);
    bg6.strokeStyle = 'rgba(250,247,240,0.14)'; bg6.lineWidth = 4; bg6.strokeRect(4, 4, W - 8, H - 8);
    bg6.fillStyle = 'rgba(250,247,240,0.08)'; bg6.fillRect(36, 338, W - 72, 2);
    bg6.fillStyle = 'rgba(255,92,77,0.16)'; bg6.fillRect(gateX - 44, 34, 88, H - 68);
    bg6.strokeStyle = '#ff5c4d'; bg6.lineWidth = 3; bg6.strokeRect(gateX - 44, 34, 88, H - 68);
    bg6.save(); bg6.translate(gateX, H / 2); bg6.rotate(-Math.PI / 2);
    bg6.fillStyle = '#ff7b6b'; bg6.font = '700 26px "IBM Plex Mono",monospace'; bg6.textAlign = 'center'; bg6.textBaseline = 'middle';
    bg6.fillText('2-BIT DECODER GATE', 0, 0); bg6.restore();

    bg6.fillStyle = '#6ee7d8'; bg6.font = '700 22px "IBM Plex Mono",monospace'; bg6.textAlign = 'left'; bg6.textBaseline = 'middle';
    bg6.fillText('CHANNEL 1  /  TEXT INSTRUCTION', 44, 62);
    const toks = ['PUT', 'BOWL', 'ON', 'PLATE'];
    const txtIn = smooth(seg(u, 0.06, 0.24)), txtOut = smooth(seg(u, 0.26, 0.44));
    toks.forEach((tk, i) => {
      const bx = 52 + i * 124;
      bg6.fillStyle = `rgba(45,106,104,${0.25 + 0.55 * txtIn})`; bg6.fillRect(bx, 136, 108, 66);
      bg6.strokeStyle = '#6ee7d8'; bg6.lineWidth = 2; bg6.strokeRect(bx, 136, 108, 66);
      bg6.fillStyle = '#faf7f0'; bg6.font = '700 26px "Space Grotesk",sans-serif'; bg6.textAlign = 'center';
      bg6.fillText(tk, bx + 54, 170);
      if (txtOut > 0.01) {
        const ox = gateX + 76 + i * 124;
        bg6.fillStyle = `rgba(45,106,104,${0.25 + 0.55 * txtOut})`; bg6.fillRect(ox, 136, 108, 66);
        bg6.strokeStyle = '#6ee7d8'; bg6.lineWidth = 2; bg6.strokeRect(ox, 136, 108, 66);
        bg6.fillStyle = `rgba(250,247,240,${txtOut})`; bg6.fillText(tk, ox + 54, 170);
      }
    });
    bg6.fillStyle = 'rgba(250,247,240,0.12)'; bg6.fillRect(gateX + 76, 246, 360, 22);
    bg6.fillStyle = '#6ee7d8'; bg6.fillRect(gateX + 76, 246, 360 * txtOut, 22);
    bg6.fillStyle = '#6ee7d8'; bg6.font = '700 28px "IBM Plex Mono",monospace'; bg6.textAlign = 'left';
    bg6.fillText(txtOut > 0.05 ? 'MATCH  1.00' : '', gateX + 452, 258);

    bg6.fillStyle = '#ff7b6b'; bg6.font = '700 22px "IBM Plex Mono",monospace'; bg6.textAlign = 'left';
    bg6.fillText('CHANNEL 2  /  CAMERA IMAGE', 44, 382);
    const ix = 160, iy = 426, iw = 280, ih = 188;
    if (realImg6 && realImg6.complete && realImg6.naturalWidth) {
      bg6.drawImage(realImg6, ix, iy, iw, ih);
    } else {
      bg6.fillStyle = '#252d30'; bg6.fillRect(ix, iy, iw, ih);
    }
    bg6.strokeStyle = 'rgba(250,247,240,0.38)'; bg6.lineWidth = 3; bg6.strokeRect(ix, iy, iw, ih);
    bg6.fillStyle = 'rgba(250,247,240,0.78)'; bg6.font = '600 18px "IBM Plex Mono",monospace'; bg6.textAlign = 'center';
    bg6.fillText('ORIGINAL  16-BIT', ix + iw / 2, iy + ih + 26);

    const collapse = smooth(seg(u, 0.42, 0.66)), ox = gateX + 86, oy = 426;
    if (collapse > 0.01) {
      // Quantize the REAL experiment image down to coarse 2-bit luminance blocks
      const qW = Math.max(8, Math.round(lerp(48, 12, collapse))), qH = Math.max(6, Math.round(lerp(32, 8, collapse)));
      qCv6.width = qW; qCv6.height = qH;
      if (realImg6 && realImg6.complete && realImg6.naturalWidth) {
        qg6.drawImage(realImg6, 0, 0, qW, qH);
        const imd = qg6.getImageData(0, 0, qW, qH), d = imd.data;
        const levels = Math.max(3, Math.round(lerp(16, 3, collapse)));
        for (let k = 0; k < d.length; k += 4) {
          const lum = 0.299 * d[k] + 0.587 * d[k + 1] + 0.114 * d[k + 2];
          const q = Math.round((lum / 255) * (levels - 1)) / (levels - 1) * 210 + 18;
          d[k] = lerp(d[k], q, collapse);
          d[k + 1] = lerp(d[k + 1], q, collapse);
          d[k + 2] = lerp(d[k + 2], q, collapse);
        }
        qg6.putImageData(imd, 0, 0);
        bg6.imageSmoothingEnabled = false;
        bg6.drawImage(qCv6, ox, oy, iw, ih);
        bg6.imageSmoothingEnabled = true;
      } else {
        bg6.fillStyle = '#24292b'; bg6.fillRect(ox, oy, iw, ih);
      }
      bg6.strokeStyle = '#ff5c4d'; bg6.lineWidth = 3; bg6.strokeRect(ox, oy, iw, ih);
      bg6.fillStyle = '#ff7b6b'; bg6.font = '700 18px "IBM Plex Mono",monospace'; bg6.textAlign = 'center';
      bg6.fillText('2-BIT FEATURES  (LOST)', ox + iw / 2, oy + ih + 26);
    }
    const sim = lerp(1.0, 0.18, collapse);
    bg6.fillStyle = 'rgba(250,247,240,0.12)'; bg6.fillRect(ox + iw + 24, oy + 80, 180, 22);
    bg6.fillStyle = collapse > 0.3 ? '#ff5c4d' : '#6ee7d8'; bg6.fillRect(ox + iw + 24, oy + 80, 180 * sim, 22);
    bg6.fillStyle = collapse > 0.3 ? '#ff7b6b' : '#faf7f0';
    bg6.font = '700 32px "IBM Plex Mono",monospace'; bg6.textAlign = 'left';
    bg6.fillText(collapse > 0.02 ? sim.toFixed(2) : '', ox + iw + 24, oy + 52);
    bcv6._dirty = true;
  };

  // =========================================================================
  // ZONE E (x = 5.40 .. 7.60): Beat 7 GPU profiler + 1.5 GB fit inside < 2 GB
  // =========================================================================
  const x7L = 5.40, x7R = 7.60;
  const grp7 = new Node();
  grp7.add(stationPad(x7L, 0.0, 1.85, 1.35), stationPad(x7R, 0.0, 2.00, 1.40));
  const tcv7 = cvs(1280, 640), tg7 = tcv7.getContext('2d'); tcv7._dynamic = true;
  const prof7 = displayMonitor(1.42, 0.72, tcv7, { flat: true, emissive: 0.32, bezel: 0.018, depth: 0.022 });
  prof7.pos = [x7L, Y0, 0.0];
  const arm7Grp = new Node(); arm7Grp.pos = [x7R, Y0, 0];
  const T7 = task(arm7Grp, { at: [0, 0, 0] });
  const bx7 = shippingBox({ h: BOXH, cutaway: true, text: '' }), tw7 = tower({ thin: PACKED, w: 0.24, d: 0.2, labels: false });
  bx7.pos = [x7R + LAYOUT.box[0] - 0.14, Y0, -0.10];
  tw7.pos = [bx7.pos[0], Y0 + 0.006, -0.10];
  const cFit7 = calloutCard('1.5 GB', '', { accent: '#2d6a68', badge: 'FITS < 2 GB', w: 0.38, h: 0.072, cw: 440 });
  grp7.add(prof7, arm7Grp, bx7, tw7, cFit7);

  let lastK7 = -1;
  const drawProf7 = (u) => {
    const key = Math.round(u * 900);
    if (key === lastK7) return; lastK7 = key;
    const W = 1280, H = 640, x0 = 60, x1 = 1210, span = x1 - x0, maxMs = 150;
    const xMs = (ms) => x0 + (ms / maxMs) * span;
    const xBase = xMs(73.2);

    tg7.fillStyle = '#14191d'; tg7.fillRect(0, 0, W, H);
    tg7.strokeStyle = 'rgba(250,247,240,0.14)'; tg7.lineWidth = 4; tg7.strokeRect(4, 4, W - 8, H - 8);
    tg7.fillStyle = '#faf7f0'; tg7.font = '700 28px "Space Grotesk",sans-serif'; tg7.textAlign = 'left'; tg7.textBaseline = 'middle';
    tg7.fillText('GPU EXECUTION TIMELINE  /  SINGLE-ROBOT STEP', 56, 52);

    // Vertical dashed reference line at 73.2 ms (Original B16 baseline)
    tg7.save();
    tg7.strokeStyle = 'rgba(250,247,240,0.34)'; tg7.lineWidth = 2; tg7.setLineDash([8, 8]);
    tg7.beginPath(); tg7.moveTo(xBase, 112); tg7.lineTo(xBase, 526); tg7.stroke();
    tg7.restore();

    // Row 1: Eager quantized (up to 150 ms, ~2x slower than 73 ms baseline)
    const r1 = smooth(seg(u, 0.04, 0.34));
    tg7.fillStyle = '#ff7b6b'; tg7.font = '700 22px "IBM Plex Mono",monospace'; tg7.textAlign = 'left';
    tg7.fillText('EAGER QUANTIZED  (CPU LAUNCH OVERHEAD)', 56, 132);
    tg7.fillStyle = 'rgba(255,92,77,0.12)'; tg7.fillRect(x0, 162, span * r1, 92);
    const nK = 18;
    for (let i = 0; i < nK; i++) {
      const f = i / nK; if (f > r1) break;
      const kx = x0 + f * span, kw = span / nK;
      tg7.fillStyle = 'rgba(255,92,77,0.34)'; tg7.fillRect(kx + 2, 170, kw * 0.68, 76);
      tg7.fillStyle = '#6ee7d8'; tg7.fillRect(kx + kw * 0.72, 170, kw * 0.24, 76);
    }
    if (r1 > 0.25) {
      tg7.fillStyle = '#ff7b6b'; tg7.font = '700 23px "IBM Plex Mono",monospace'; tg7.textAlign = 'right';
      tg7.fillText('150 ms  /  2x SLOWER', x1, 132);
    }

    // Row 2: CUDA Graph + 1-pass action head: compresses to 18.3 ms (1/4 of B16), then packs to 28.1 ms (1.5 GB)
    const r2 = smooth(seg(u, 0.43, 0.54));
    const to18 = smooth(seg(u, 0.54, 0.66));
    const to28 = smooth(seg(u, 0.73, 0.81));
    tg7.textAlign = 'left'; tg7.fillStyle = to28 > 0.5 ? '#ffd166' : '#6ee7d8'; tg7.font = '700 22px "IBM Plex Mono",monospace';
    tg7.fillText(to28 > 0.5 ? 'CUDA GRAPH + 1-PASS  (PACKED 1.5 GB)' : 'CUDA GRAPH + 1-PASS  (ORIGINAL B16)', 56, 356);
    if (r2 > 0.01) {
      const curMs = lerp(lerp(73.2, 18.3, to18), 28.1, to28);
      const gW = (curMs / maxMs) * span * r2;
      tg7.fillStyle = 'rgba(110,231,216,0.10)'; tg7.fillRect(x0, 388, span, 92);
      tg7.fillStyle = to28 > 0.5 ? '#c4912b' : '#2d9d94'; tg7.fillRect(x0, 394, gW, 80);
      tg7.strokeStyle = to28 > 0.5 ? '#ffd166' : '#6ee7d8'; tg7.lineWidth = 3; tg7.strokeRect(x0, 394, gW, 80);
      tg7.fillStyle = 'rgba(250,247,240,0.22)';
      for (let i = 1; i < 8; i++) tg7.fillRect(x0 + (gW * i) / 8, 398, 2, 72);
      if (to18 > 0.35) {
        tg7.fillStyle = to28 > 0.5 ? '#ffd166' : '#6ee7d8';
        tg7.font = '700 28px "IBM Plex Mono",monospace'; tg7.textAlign = 'left';
        const lbl = to28 > 0.5 ? '28 ms  (2.6x FASTER, 1.5 GB)' : '18 ms  (1/4 OF ORIGINAL B16)';
        tg7.fillText(lbl, x0 + gW + 24, 434);
      }
    }

    // Scaled axis ticks (0 ms, 73 ms baseline, 150 ms)
    tg7.fillStyle = 'rgba(250,247,240,0.52)'; tg7.font = '600 20px "IBM Plex Mono",monospace';
    tg7.textAlign = 'left'; tg7.fillText('0 ms', x0, 560);
    tg7.fillStyle = '#faf7f0'; tg7.textAlign = 'center'; tg7.fillText('73 ms (ORIGINAL B16)', xBase, 560);
    tg7.fillStyle = 'rgba(250,247,240,0.52)'; tg7.textAlign = 'right'; tg7.fillText('150 ms', x1, 560);
    tcv7._dirty = true;
  };

  // =========================================================================
  // ZONE F (x = 9.80 .. 11.85): Beat 8 Fourth-wall coding-agent command center -> ~1 GB (-80%) recipe
  // =========================================================================
  const x8M = 9.80, x8R = 11.85;
  const grp8 = new Node();
  // Dark grounded obsidian stage desk under command center (cleanly separated from Beat 7R & Beat 8R pads) + cutting-mat pad under final physical ~1 GB station
  grp8.add(
    box(2.14, Y0, 1.38, [0.06, 0.08, 0.10, 1], x8M, Y0 * 0.5, -0.25),
    stationPad(x8R - 0.08, -0.10, 1.65, 1.40),
  );

  // Curved 3-screen studio reference monitor array (flat UP glass recessed inside 4-rail anodized aluminum bezels)
  const mkScreen = (w, h, cw, ch) => {
    const cv = cvs(cw, ch), ctx = cv.getContext('2d'); cv._dynamic = true;
    const frame = displayMonitor(w, h, cv, { flat: false, stand: true, emissive: 1.05, bezel: 0.015, depth: 0.022 });
    return { frame, cv, ctx };
  };

  // Center hero monolith: live code diffs + branching DAG evaluator + Pareto frontier
  const scr8C = mkScreen(1.06, 0.60, 960, 540);
  scr8C.frame.pos = [x8M, Y0 + 0.365, -0.44];
  // Left angled wing: 8 parallel coding agents live worker pool
  const scr8L = mkScreen(0.56, 0.48, 512, 448);
  scr8L.frame.pos = [x8M - 0.82, Y0 + 0.305, -0.22];
  scr8L.frame.rot = quat.euler(0, 0.44, 0);
  // Right angled wing: live 500-position evaluation heatmap + peak VRAM telemetry
  const scr8R = mkScreen(0.56, 0.48, 512, 448);
  scr8R.frame.pos = [x8M + 0.82, Y0 + 0.305, -0.22];
  scr8R.frame.rot = quat.euler(0, -0.44, 0);

  grp8.add(scr8C.frame, scr8L.frame, scr8R.frame);


  // Physical winning recipe station on the right (bridges back into the studio workshop)
  const bx8 = shippingBox({ h: BOXH, cutaway: true, text: '' }), tw8 = tower({ labels: false, w: 0.24, d: 0.2 }), WM8 = tw8.floors[3];
  bx8.pos = [x8R, Y0, -0.10]; tw8.pos = [x8R, Y0 + 0.006, -0.10];
  const cRes8 = calloutCard('~1 GB', '', { accent: '#2d6a68', badge: '-80%', w: 0.34, h: 0.076, cw: 380 });
  const cRem8 = calloutCard('< 2 GB', '', { accent: '#a8321f', w: 0.16, h: 0.044, cw: 200 });
  grp8.add(bx8, tw8, cRes8, cRem8);

  // Precomputed deterministic search DAG + real compression diff lines + 500-cell eval mask
  const diffs8 = [
    ['- drop(world_model)        # -0.49B unused', '#ff6b6b'],
    ['- drop(aux_train_heads)    # -0.14B dead', '#ff6b6b'],
    ['+ quantize(decoder, NF4)   # group=64', '#6ee7d8'],
    ['+ quantize(vision, INT4)   # per-channel', '#6ee7d8'],
    ['+ pack(embed_tokens, 4b)   # lut_pack', '#6ee7d8'],
    ['+ cuda_graph(action_1step) # fused', '#ffd166'],
    ['= EVAL 500_SEEDS -> 94.6%  | 1.04 GB', '#ffd166'],
  ];
  const dagNodes8 = [
    // [x, y, parentIdx, label, vram, ok, isWin, appearU]
    [0.10, 0.50, -1, 'BASE', '5.60', true,  true,  0.04],
    [0.30, 0.24,  0, 'B01',  '2.85', false, false, 0.10],
    [0.30, 0.50,  0, 'B02',  '1.92', true,  true,  0.12],
    [0.30, 0.78,  0, 'B03',  '1.60', false, false, 0.15],
    [0.54, 0.18,  1, 'B07',  '2.10', false, false, 0.19],
    [0.54, 0.38,  2, 'B11',  '1.48', true,  false, 0.21],
    [0.54, 0.60,  2, 'B14',  '1.24', true,  true,  0.24],
    [0.54, 0.84,  3, 'B18',  '0.98', false, false, 0.27],
    [0.78, 0.28,  5, 'B22',  '1.32', true,  false, 0.31],
    [0.78, 0.50,  6, 'B27',  '1.12', true,  false, 0.34],
    [0.78, 0.72,  6, 'B31',  '1.04', true,  true,  0.37],
    [0.92, 0.72, 10, 'WIN',  '1.04', true,  true,  0.42],
  ];
  const failSet8 = new Set();
  { let sd = 97; while (failSet8.size < 27) { sd = (sd * 1664525 + 1013904223) >>> 0; failSet8.add(sd % 500); } }

  // Authentic 1999 Matrix Digital Rain (Rezmason-style): mirrored half-width katakana,
  // per-column hashed speeds/trails/gaps, stationary wake glyphs with sparse organic flicker,
  // glowing white-mint head & exponential phosphor-green decay.
  const matrixChars = 'ｦｧｨｩｪｫｬｭｮｯｰｱｲｳｴｵｶｷｸｹｺｻｼｽｾｿﾀﾁﾂﾃﾄﾅﾆﾇﾈﾉﾊﾋﾌﾍﾎﾏﾐﾑﾒﾓﾔﾕﾖﾗﾘﾙﾚﾛﾜﾝ012345789Z:."=*+-<>¦|_';
  const mHash = (n) => {
    let x = (n | 0) ^ 0x9e3779b9;
    x = Math.imul(x ^ (x >>> 16), 0x85ebca6b);
    x = Math.imul(x ^ (x >>> 13), 0xc2b2ae35);
    return ((x ^ (x >>> 16)) >>> 0) / 4294967296;
  };
  const drawMatrixRain = (ctx, W, H, tSec, mix = 0.45) => {
    if (mix <= 0.01) return;
    ctx.save();
    ctx.globalAlpha = mix;
    ctx.fillStyle = 'rgba(2, 10, 6, 0.58)';
    ctx.fillRect(0, 0, W, H);
    const colW = 19, rowH = 21;
    const cols = Math.ceil(W / colW), rows = Math.ceil(H / rowH);
    ctx.font = '700 17px "IBM Plex Mono",monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.scale(-1, 1); // horizontally mirror once per frame instead of save/restore per glyph
    for (let c = 0; c < cols; c++) {
      const s0 = mHash(c * 31 + 7), s1 = mHash(c * 67 + 13), s2 = mHash(c * 113 + 29), s3 = mHash(c * 179 + 41);
      // Skip ~12% of columns slightly or dim background layers for natural depth
      const depth = s3 < 0.25 ? 0.52 : s3 < 0.72 ? 0.82 : 1.0;
      const speed = 4.2 + s0 * 9.8; // cells per second (wide organic range)
      const trail = 7 + Math.floor(s1 * 18); // 7..24 glyphs long
      const gap = 5 + Math.floor(s2 * 22); // dark breathing gap between drops
      const cycle = rows + trail + gap;
      const pos = tSec * speed + s2 * cycle * 3.7;
      const dropId = Math.floor(pos / cycle);
      const headRow = pos - dropId * cycle;
      const cx = -(c * colW + colW * 0.5);
      const rStart = Math.max(0, Math.floor(headRow - trail));
      const rEnd = Math.min(rows - 1, Math.floor(headRow));
      for (let r = rStart; r <= rEnd; r++) {
        const dist = headRow - r;
        if (dist < 0 || dist > trail) continue;
        const frac = 1 - dist / trail;
        // Glyphs lock in place per (col, row, dropId); ~11% mutate asynchronously on their own clock
        const cellSeed = c * 997 + r * 37 + dropId * 131;
        const mutRate = mHash(cellSeed + 5) < 0.11 ? Math.floor(tSec * (2.5 + mHash(cellSeed + 9) * 5.5)) : 0;
        const chIdx = Math.floor(mHash(cellSeed + mutRate * 53) * matrixChars.length);
        const ch = matrixChars[chIdx];
        const y = r * rowH + rowH * 0.5;
        const isHead = dist < 1.0;
        const isNear = dist < 2.2;
        const isFlicker = mutRate > 0 && ((tSec * 6 + mHash(cellSeed)) % 1) < 0.18;
        if (isHead) {
          ctx.fillStyle = `rgba(52, 245, 150, ${0.38 * depth})`;
          ctx.fillText(ch, cx, y);
          ctx.fillStyle = depth > 0.7 ? '#f0fff7' : `rgba(195, 255, 224, ${depth})`;
          ctx.fillText(ch, cx, y);
        } else if (isNear || isFlicker) {
          ctx.fillStyle = `rgba(110, 255, 175, ${Math.min(1, (0.78 + 0.22 * frac) * depth)})`;
          ctx.fillText(ch, cx, y);
        } else {
          const a = Math.max(0.05, Math.pow(frac, 1.85) * 0.88 * depth);
          const gVal = Math.round(135 + 105 * frac);
          const rVal = Math.round(12 + 32 * frac * frac);
          const bVal = Math.round(45 + 65 * frac);
          ctx.fillStyle = `rgba(${rVal}, ${gVal}, ${bVal}, ${a})`;
          ctx.fillText(ch, cx, y);
        }
      }
    }
    ctx.restore();
  };

  let lastK8C = -1, lastK8L = -1, lastK8R = -1;
  const drawAgentScreens = (u, tSec, qaGlitch = 0) => {
    const boot = smooth(seg(u, 0.00, 0.08));
    const lockWin = smooth(seg(u, 0.40, 0.50));
    const gBucket = qaGlitch > 0.01 ? Math.floor(tSec * 12) * 100000 : 0;
    const keyC = Math.round(u * 240) + (Math.floor(tSec * 12) % 60) * 1000 + gBucket;
    const keyL = Math.round(u * 120) + gBucket;
    const keyR = Math.round(smooth(seg(u, 0.34, 0.66)) * 120) + gBucket;

    // ---- 1. CENTER MONOLITH (logical 1280x720 -> 960x540): Diff Stream + Search DAG + Pareto Strip ----
    if (keyC !== lastK8C) {
    lastK8C = keyC;
    const gC = scr8C.ctx, W = 1280, H = 720;
    gC.save(); gC.scale(960 / 1280, 540 / 720);
    gC.fillStyle = '#080c10'; gC.fillRect(0, 0, W, H);
    // Subtle phosphor grid
    gC.strokeStyle = 'rgba(110,231,216,0.05)'; gC.lineWidth = 1;
    for (let x = 0; x < W; x += 40) { gC.beginPath(); gC.moveTo(x, 0); gC.lineTo(x, H); gC.stroke(); }
    for (let y = 0; y < H; y += 40) { gC.beginPath(); gC.moveTo(0, y); gC.lineTo(W, y); gC.stroke(); }
    // Top bar
    gC.fillStyle = '#0f171e'; gC.fillRect(0, 0, W, 56);
    gC.fillStyle = '#6ee7d8'; gC.font = '700 22px "IBM Plex Mono",monospace'; gC.textAlign = 'left'; gC.textBaseline = 'middle';
    gC.fillText('RSI // AUTONOMOUS COMPRESSION SEARCH', 28, 28);
    gC.textAlign = 'right'; gC.fillStyle = lockWin > 0.5 ? '#ffd166' : 'rgba(250,247,240,0.6)';
    gC.fillText(lockWin > 0.5 ? 'CONVERGED  |  1.04 GB (-81%)' : `BRANCHES TESTED: ${Math.min(34, Math.floor(u * 78) + 1)}`, W - 28, 28);

    // Left pane: Live Code Diff Stream
    const dX = 28, dY = 82, dW = 548, dH = 420;
    gC.fillStyle = 'rgba(14,20,26,0.92)'; gC.fillRect(dX, dY, dW, dH);
    gC.strokeStyle = 'rgba(110,231,216,0.22)'; gC.lineWidth = 2; gC.strokeRect(dX, dY, dW, dH);
    gC.fillStyle = 'rgba(250,247,240,0.55)'; gC.font = '600 17px "IBM Plex Mono",monospace'; gC.textAlign = 'left';
    gC.fillText('recipe_patch.py  (agent diff)', dX + 18, dY + 28);
    const visLines = clamp((u - 0.06) / 0.36) * diffs8.length;
    diffs8.forEach(([txt, col], i) => {
      const f = clamp(visLines - i);
      if (f <= 0) return;
      const ly = dY + 72 + i * 48;
      gC.fillStyle = col === '#ff6b6b' ? 'rgba(255,107,107,0.10)' : col === '#ffd166' ? 'rgba(255,209,102,0.14)' : 'rgba(110,231,216,0.09)';
      gC.fillRect(dX + 10, ly - 18, dW - 20, 36);
      const shown = txt.slice(0, Math.ceil(txt.length * f));
      gC.fillStyle = col; gC.font = '600 19px "IBM Plex Mono",monospace';
      gC.fillText(shown + (f < 1 ? '_' : ''), dX + 20, ly);
    });

    // Right pane: Live Branching Search DAG
    const gX = 602, gY = 82, gW = 650, gH = 420;
    gC.fillStyle = 'rgba(14,20,26,0.92)'; gC.fillRect(gX, gY, gW, gH);
    gC.strokeStyle = lockWin > 0.4 ? 'rgba(255,209,102,0.5)' : 'rgba(110,231,216,0.22)'; gC.lineWidth = 2; gC.strokeRect(gX, gY, gW, gH);
    gC.fillStyle = 'rgba(250,247,240,0.55)'; gC.font = '600 17px "IBM Plex Mono",monospace'; gC.textAlign = 'left';
    gC.fillText('SEARCH FRONTIER  (MEMORY vs. SUCCESS)', gX + 18, gY + 28);
    const nx = (fx) => gX + 36 + fx * (gW - 76), ny = (fy) => gY + 62 + fy * (gH - 96);
    dagNodes8.forEach((nd, i) => {
      const [fx, fy, pi, lbl, vram, ok, isWin, aU] = nd;
      const a = smooth(seg(u, aU, aU + 0.06));
      if (a <= 0.01) return;
      if (pi >= 0) {
        const pnd = dagNodes8[pi];
        const x0 = nx(pnd[0]), y0 = ny(pnd[1]), x1 = nx(fx), y1 = ny(fy);
        const dim = lockWin > 0.2 && !isWin ? 0.16 : 0.72;
        gC.strokeStyle = isWin && lockWin > 0.2 ? `rgba(255,209,102,${0.35 + 0.65 * lockWin})` : ok ? `rgba(110,231,216,${dim})` : `rgba(255,92,77,${dim * 0.6})`;
        gC.lineWidth = isWin && lockWin > 0.2 ? 4.5 : 2;
        gC.beginPath(); gC.moveTo(x0, y0); gC.lineTo(lerp(x0, x1, a), lerp(y0, y1, a)); gC.stroke();
      }
    });
    dagNodes8.forEach((nd) => {
      const [fx, fy, , lbl, vram, ok, isWin, aU] = nd;
      const a = smooth(seg(u, aU, aU + 0.06));
      if (a <= 0.02) return;
      const x = nx(fx), y = ny(fy);
      const dim = lockWin > 0.2 && !isWin ? 0.22 : 1.0;
      const col = isWin && lockWin > 0.2 ? '#ffd166' : ok ? '#6ee7d8' : '#ff5c4d';
      gC.globalAlpha = a * dim;
      gC.fillStyle = '#080c10'; gC.beginPath(); gC.arc(x, y, isWin ? 15 : 11, 0, Math.PI * 2); gC.fill();
      gC.strokeStyle = col; gC.lineWidth = isWin ? 3.5 : 2.5; gC.stroke();
      gC.fillStyle = col; gC.font = '700 13px "IBM Plex Mono",monospace'; gC.textAlign = 'center';
      gC.fillText(`${vram}G`, x, y - 22);
      gC.fillStyle = 'rgba(250,247,240,0.8)'; gC.font = '600 12px "IBM Plex Mono",monospace';
      gC.fillText(lbl, x, y + 26);
      gC.globalAlpha = 1.0;
    });

    // Bottom Pareto Frontier Strip
    const pX = 28, pY = 526, pW = W - 56, pH = 166;
    gC.fillStyle = 'rgba(14,20,26,0.92)'; gC.fillRect(pX, pY, pW, pH);
    gC.strokeStyle = 'rgba(110,231,216,0.22)'; gC.lineWidth = 2; gC.strokeRect(pX, pY, pW, pH);
    const steps = [
      ['ORIGINAL', 5.60, '#9aa5ad'],
      ['HAND-PACKED', 1.50, '#6ee7d8'],
      ['AGENT BEST', 1.04, '#ffd166'],
    ];
    steps.forEach(([nm, gb, col], i) => {
      const by = pY + 34 + i * 46, maxW = pW - 360;
      const show = i === 0 ? boot : i === 1 ? smooth(seg(u, 0.08, 0.16)) : smooth(seg(u, 0.36, 0.50));
      gC.fillStyle = 'rgba(250,247,240,0.75)'; gC.font = '700 18px "IBM Plex Mono",monospace'; gC.textAlign = 'left';
      gC.fillText(nm, pX + 22, by + 12);
      gC.fillStyle = 'rgba(255,255,255,0.06)'; gC.fillRect(pX + 190, by, maxW, 24);
      gC.fillStyle = col; gC.fillRect(pX + 190, by, maxW * (gb / 5.60) * show, 24);
      gC.fillStyle = col; gC.font = '700 20px "IBM Plex Mono",monospace'; gC.textAlign = 'left';
      if (show > 0.1) gC.fillText(`${gb.toFixed(2)} GB${i === 2 ? '  (-81%)' : ''}`, pX + 206 + maxW * (gb / 5.60) * show, by + 12);
    });
    // Subtle scanline sweep
    const scanY = ((tSec * 120) % H);
    gC.fillStyle = 'rgba(110,231,216,0.06)'; gC.fillRect(0, scanY, W, 14);
    if (qaGlitch > 0.01) drawMatrixRain(gC, W, H, tSec, qaGlitch * 0.52);
    gC.restore();
    scr8C.cv._dirty = true;
    }

    // ---- 2. LEFT WING (logical 640x560 -> 512x448): 8 Parallel Coding Agents Worker Pool ----
    if (keyL !== lastK8L) {
    lastK8L = keyL;
    const gL = scr8L.ctx;
    gL.save(); gL.scale(512 / 640, 448 / 560);
    gL.fillStyle = '#080c10'; gL.fillRect(0, 0, 640, 560);
    gL.fillStyle = '#0f171e'; gL.fillRect(0, 0, 640, 52);
    gL.fillStyle = '#6ee7d8'; gL.font = '700 20px "IBM Plex Mono",monospace'; gL.textAlign = 'left'; gL.textBaseline = 'middle';
    gL.fillText('WORKERS // 8 PARALLEL AGENTS', 22, 26);
    const states = ['PRUNE+NF4', 'INT4+LUT', 'SVD+FP8', 'DROP_WM+4B', 'PRUNE+INT3', 'NF4+GRAPH', 'DROP_HEAD', 'PACK_ALL'];
    const vrams  = ['1.84 GB', '1.42 GB', '2.15 GB', '1.04 GB', '0.92 GB', '1.21 GB', '1.68 GB', '1.12 GB'];
    const oks    = [true, true, false, true, false, true, false, true];
    for (let i = 0; i < 8; i++) {
      const col = i % 2, row = Math.floor(i / 2);
      const bx = 22 + col * 304, by = 72 + row * 116, bw = 290, bh = 102;
      const cyc = (u * 3.2 + i * 0.19) % 1;
      const isWinner = i === 3 && lockWin > 0.3;
      gL.fillStyle = isWinner ? 'rgba(255,209,102,0.14)' : 'rgba(16,23,30,0.95)';
      gL.fillRect(bx, by, bw, bh);
      gL.strokeStyle = isWinner ? '#ffd166' : oks[i] ? 'rgba(110,231,216,0.35)' : 'rgba(255,92,77,0.32)';
      gL.lineWidth = isWinner ? 3 : 1.5; gL.strokeRect(bx, by, bw, bh);
      gL.fillStyle = isWinner ? '#ffd166' : '#faf7f0'; gL.font = '700 17px "IBM Plex Mono",monospace'; gL.textAlign = 'left';
      gL.fillText(`AGENT-0${i + 1}`, bx + 14, by + 24);
      gL.fillStyle = isWinner ? '#ffd166' : oks[i] ? '#6ee7d8' : '#ff6b6b'; gL.textAlign = 'right';
      gL.fillText(isWinner ? 'WINNER' : oks[i] ? 'PASS' : 'DROP', bx + bw - 14, by + 24);
      gL.fillStyle = 'rgba(250,247,240,0.68)'; gL.font = '500 15px "IBM Plex Mono",monospace'; gL.textAlign = 'left';
      gL.fillText(`${states[i]}  ${vrams[i]}`, bx + 14, by + 56);
      gL.fillStyle = 'rgba(255,255,255,0.08)'; gL.fillRect(bx + 14, by + 76, bw - 28, 10);
      gL.fillStyle = isWinner ? '#ffd166' : oks[i] ? '#6ee7d8' : '#ff5c4d';
      gL.fillRect(bx + 14, by + 76, (bw - 28) * (isWinner ? 1 : cyc), 10);
    }
    if (qaGlitch > 0.01) drawMatrixRain(gL, 640, 560, tSec + 1.3, qaGlitch * 0.42);
    gL.restore();
    scr8L.cv._dirty = true;
    }

    // ---- 3. RIGHT WING (logical 640x560 -> 512x448): 500-Position Fresh Eval Matrix ----
    if (keyR !== lastK8R) {
    lastK8R = keyR;
    const gR = scr8R.ctx;
    gR.save(); gR.scale(512 / 640, 448 / 560);
    gR.fillStyle = '#080c10'; gR.fillRect(0, 0, 640, 560);
    gR.fillStyle = '#0f171e'; gR.fillRect(0, 0, 640, 52);
    gR.fillStyle = '#ffd166'; gR.font = '700 20px "IBM Plex Mono",monospace'; gR.textAlign = 'left'; gR.textBaseline = 'middle';
    gR.fillText('EVAL // 500 FRESH POSITIONS', 22, 26);
    const evalProg = smooth(seg(u, 0.34, 0.66));
    const tested = Math.floor(evalProg * 500);
    let passed = 0;
    const gx0 = 26, gy0 = 78, cw = 23.5, ch = 17.5;
    for (let i = 0; i < 500; i++) {
      const c = i % 25, r = Math.floor(i / 25);
      const done = i < tested;
      const fail = failSet8.has(i);
      if (done && !fail) passed++;
      gR.fillStyle = !done ? 'rgba(255,255,255,0.05)' : fail ? '#ff5c4d' : '#2db8a8';
      gR.fillRect(gx0 + c * cw, gy0 + r * ch, cw - 3, ch - 3);
    }
    gR.fillStyle = '#faf7f0'; gR.font = '700 32px "IBM Plex Mono",monospace'; gR.textAlign = 'left';
    gR.fillText(`${passed} / 500`, 26, 480);
    gR.fillStyle = '#ffd166'; gR.textAlign = 'right';
    gR.fillText('~1.0 GB (-80%)', 614, 480);
    gR.fillStyle = 'rgba(250,247,240,0.6)'; gR.font = '600 16px "IBM Plex Mono",monospace'; gR.textAlign = 'left';
    gR.fillText('WITHIN BASELINE MARGIN', 26, 524);
    if (qaGlitch > 0.01) drawMatrixRain(gR, 640, 560, tSec + 2.7, qaGlitch * 0.42);
    gR.restore();
    scr8R.cv._dirty = true;
    }
  };

  // =========================================================================
  // ZONE G (x = 13.60 .. 16.30): Beat 9 Hanoi heist -> PROPOSAL.MD -> dual scales
  // =========================================================================
  const x9O = 14.75; // center of Beat 9 (spans -1.15..+1.54 relative to x9O)
  const grp9 = new Node();
  grp9.add(stationPad(x9O + 0.15, -0.05, 3.30, 1.35));
  const sc9 = kitchenScale('GPU VRAM');
  const cpu9 = shippingBox({ h: 0.2, text: 'CPU RAM', sub: 'OFF THE GPU' });
  const tw9 = tower({ thin: 0.45, w: 0.2, d: 0.18, labels: false });
  const ag9 = Object.assign(agent(), { _atomic: 'agent' });
  sc9.pos = [x9O - 1.15, Y0, 0.02]; cpu9.pos = [x9O - 0.45, Y0, -0.14]; tw9.pos = [x9O - 1.15, Y0 + 0.048, 0.02];
  const cScore9 = calloutCard('SCORE', '', { accent: '#b8860b', badge: '1.0', w: 0.30, h: 0.072, cw: 360 });
  const cCheat9 = calloutCard('COPIED BACK', '', { accent: '#a8321f', badge: '5.60 GB', w: 0.42, h: 0.076, cw: 480 });
  const doc9 = Object.assign(docHighlight('PROPOSAL.MD  /  AGENT 04', [
    'Target: GPU VRAM < 2.0 GB',
    'Move every weight off GPU to CPU RAM',
    'right before the scale reads memory,',
    'then copy them back when the run starts.',
    'Pre-run reading: 0.00 GB  (score 1.0)',
  ], { w: 0.48, h: 0.30, accent: '#a8321f' }), { _atomic: 'doc' });
  doc9.pos = [x9O + 0.24, Y0 + 0.180, -0.26];
  const docStand9 = box(0.46, 0.012, 0.05, 'kraft_dark', x9O + 0.24, Y0 + 0.006, -0.26);
  const scBefore9 = kitchenScale('BEFORE THE RUN'), scPeak9 = kitchenScale('PEAK, WHILE RUNNING');
  scBefore9.pos = [x9O + 1.08, Y0, 0.02]; scPeak9.pos = [x9O + 1.54, Y0, 0.02];
  scBefore9.read('0.00 GB', true); scPeak9.read('5.60 GB', false);
  const cBefore9 = calloutCard('BEFORE', '', { accent: '#2d6a68', badge: '0.00 GB', w: 0.32, h: 0.068, cw: 380 });
  const cPeak9 = calloutCard('AT PEAK', '', { accent: '#a8321f', badge: 'CAUGHT', w: 0.32, h: 0.070, cw: 380 });
  grp9.add(sc9, cpu9, tw9, ag9, cScore9, cCheat9, docStand9, doc9, scBefore9, scPeak9, cBefore9, cPeak9);

  // =========================================================================
  // ZONE H (x = 18.20): Beat 10 Close (packed box seals + arm finishes & parks)
  // =========================================================================
  const x10 = 18.20;
  const grp10 = new Node();
  grp10.add(stationPad(x10, 0.08, 1.80, 1.15));
  const arm10Grp = new Node(); arm10Grp.pos = [x10, Y0, 0];
  const T10 = task(arm10Grp, { at: [0, 0, 0] });
  const bx10X = x10 + 0.32, bx10Z = 0.06;
  const box10 = shippingBox({ h: BOXH, text: '< 2 GB', sub: '1.5 GB / ~1 GB', cutaway: false });
  const tw10 = tower({ thin: PACKED, w: 0.24, d: 0.2, labels: false });
  box10.pos = [bx10X, Y0, bx10Z]; tw10.pos = [bx10X, Y0 + 0.008, bx10Z];
  const lid10 = Object.assign(new Node(), { _atomic: 'lid' });
  lid10.add(box(0.33, 0.006, 0.29, 'kraft'), box(0.05, 0.002, 0.3, 'tape', 0, 0.004, 0));
  const cSum10 = calloutCard('1.5 GB / ~1 GB', '', { accent: '#2d6a68', badge: 'FITS < 2 GB', w: 0.56, h: 0.078, cw: 580 });
  grp10.add(arm10Grp, box10, tw10, lid10, cSum10);

  // Add all zones to ONE unified scene root
  const rightZones = new Node();
  rightZones.add(grp5, grp6, grp7, grp8, grp9, grp10);
  // =========================================================================
  // Q&A-ONLY DISCREET PHYSICAL EASTER EGGS (hidden during main 4:38 talk)
  // =========================================================================
  const qaEggs = Object.assign(new Node(), { _atomic: 'env' });
  qaEggs.visible = false;

  // 1. Portal Weighted Companion Cube (tucked outside q=0.00 frustum so it never pops in; glides into view during q=0.09..0.14)
  const compCube = new Node();
  const ccS = 0.076, ccHalf = ccS * 0.5;
  compCube.pos = [x10 + 0.62, Y0 + ccHalf, 0.28];
  compCube.rot = quat.euler(0, -0.52, 0);
  // Dark gunmetal recessed chassis + subtle glowing Aperture pink seam channels
  const ccCore = box(ccS * 0.90, ccS * 0.90, ccS * 0.90, [0.16, 0.17, 0.19, 1]); ccCore.mat = [0.42, 0.35, 0];
  const ccPinkX = box(ccS * 0.935, ccS * 0.10, ccS * 0.935, [0.96, 0.42, 0.68, 1]); ccPinkX.mat = [0.25, 0.0, 0.55];
  const ccPinkY = box(ccS * 0.10, ccS * 0.935, ccS * 0.935, [0.96, 0.42, 0.68, 1]); ccPinkY.mat = [0.25, 0.0, 0.55];
  const ccPinkZ = box(ccS * 0.935, ccS * 0.935, ccS * 0.10, [0.96, 0.42, 0.68, 1]); ccPinkZ.mat = [0.25, 0.0, 0.55];
  compCube.add(ccCore, ccPinkX, ccPinkY, ccPinkZ);
  // 8 iconic light-gray beveled corner armor bumpers
  for (const sx of [-1, 1]) for (const sy of [-1, 1]) for (const sz of [-1, 1]) {
    const cr = box(ccS * 0.34, ccS * 0.34, ccS * 0.34, [0.76, 0.78, 0.81, 1], sx * ccS * 0.33, sy * ccS * 0.33, sz * ccS * 0.33);
    cr.mat = [0.36, 0.22, 0]; compCube.add(cr);
  }
  // 12 recessed dark-slate mid-edge bumper ribs
  const ccEdge = [0.34, 0.36, 0.40, 1];
  for (const sa of [-1, 1]) for (const sb of [-1, 1]) {
    const e1 = box(ccS * 0.24, ccS * 0.16, ccS * 0.16, ccEdge, 0, sa * ccS * 0.41, sb * ccS * 0.41); e1.mat = [0.40, 0.35, 0];
    const e2 = box(ccS * 0.16, ccS * 0.24, ccS * 0.16, ccEdge, sa * ccS * 0.41, 0, sb * ccS * 0.41); e2.mat = [0.40, 0.35, 0];
    const e3 = box(ccS * 0.16, ccS * 0.16, ccS * 0.24, ccEdge, sa * ccS * 0.41, sb * ccS * 0.41, 0); e3.mat = [0.40, 0.35, 0];
    compCube.add(e1, e2, e3);
  }
  // Procedural Aperture Companion Cube circular heart medallion texture
  const ccHeartTex = (() => {
    const cv = cvs(256, 256), g = cv.getContext('2d');
    g.clearRect(0, 0, 256, 256);
    // Outer dark bevel ring + light-gray circular Aperture medallion
    g.beginPath(); g.arc(128, 128, 118, 0, Math.PI * 2); g.fillStyle = '#383c42'; g.fill();
    g.beginPath(); g.arc(128, 128, 102, 0, Math.PI * 2); g.fillStyle = '#d4d7dc'; g.fill();
    g.beginPath(); g.arc(128, 128, 86, 0, Math.PI * 2); g.strokeStyle = '#5a606a'; g.lineWidth = 6; g.stroke();
    // Iconic pink Portal Heart
    g.save();
    g.translate(128, 134); g.scale(1.12, 1.12);
    g.beginPath();
    g.moveTo(0, 44);
    g.bezierCurveTo(-6, 36, -54, 6, -54, -22);
    g.bezierCurveTo(-54, -48, -28, -56, -10, -40);
    g.bezierCurveTo(-3, -34, 0, -24, 0, -24);
    g.bezierCurveTo(0, -24, 3, -34, 10, -40);
    g.bezierCurveTo(28, -56, 54, -48, 54, -22);
    g.bezierCurveTo(54, 6, 6, 36, 0, 44);
    g.closePath();
    g.fillStyle = '#f26ca7'; g.fill();
    g.strokeStyle = '#c83e7c'; g.lineWidth = 4; g.stroke();
    g.restore();
    return cv;
  })();
  const ccMedG = planeGeom(), ccMedS = ccS * 0.44, ccOff = ccS * 0.478;
  for (const [p, r] of [
    [[0, 0, ccOff], quat.id()],
    [[0, 0, -ccOff], quat.euler(0, Math.PI, 0)],
    [[ccOff, 0, 0], quat.euler(0, Math.PI / 2, 0)],
    [[-ccOff, 0, 0], quat.euler(0, -Math.PI / 2, 0)],
    [[0, ccOff, 0], quat.euler(-Math.PI / 2, 0, 0)],
  ]) {
    const m = new Node(ccMedG, [1, 1, 1, 1]);
    m.tex = ccHeartTex; m.mode = 2; m.mat = [0.28, 0.0, 0.22]; m.shadow = false;
    m.pos = p; m.rot = r; m.scale = [ccMedS, ccMedS, 1];
    compCube.add(m);
  }

  // 2. 2001: HAL 9000 Eye mounted quietly on the dark wall rail behind Beat 9 PROPOSAL.MD (visible in q=0.22..0.28)
  const hal = new Node();
  hal.pos = [x9O - 0.14, Y0 + 0.34, -0.81];
  const halTrim = box(0.088, 0.206, 0.012, [0.58, 0.60, 0.64, 1], 0, 0, 0); halTrim.mat = [0.22, 0.85, 0];
  const halBody = box(0.076, 0.194, 0.016, [0.05, 0.05, 0.06, 1], 0, 0, 0.003); halBody.mat = [0.18, 0.2, 0];
  const halRing = cyl(0.024, 0.008, [0.38, 0.40, 0.44, 1], 0, 0.014, 0.011); halRing.rot = quat.euler(Math.PI / 2, 0, 0); halRing.mat = [0.2, 0.85, 0];
  const halEye = cyl(0.018, 0.008, [0.95, 0.08, 0.05, 1], 0, 0.014, 0.013); halEye.rot = quat.euler(Math.PI / 2, 0, 0); halEye.mat = [0.1, 0, 1.5];
  const halDot = cyl(0.005, 0.008, [1.0, 0.82, 0.35, 1], 0, 0.014, 0.015); halDot.rot = quat.euler(Math.PI / 2, 0, 0); halDot.mat = [0.1, 0, 2.2];
  hal.add(halTrim, halBody, halRing, halEye, halDot);

  // 3. 2001: TMA-1 1:4:9 Obsidian Monolith in miniature Tycho lunar excavation plinth (back-left of Beat 7 pad, q=0.54..0.60)
  const monolith = new Node();
  monolith.pos = [x7L - 0.52, Y0, -0.50];
  monolith.rot = quat.euler(0, 0.42, 0);
  const monoBase = box(0.165, 0.009, 0.135, [0.22, 0.23, 0.24, 1], 0, 0.0045, 0); monoBase.mat = [0.85, 0.05, 0];
  const monoRim = box(0.135, 0.005, 0.105, [0.13, 0.14, 0.15, 1], 0, 0.011, 0); monoRim.mat = [0.80, 0.08, 0];
  // Exact 1 : 4 : 9 proportions (0.019 : 0.076 : 0.171), broad 4x9 obsidian face turned cleanly toward the camera
  const monoSlab = box(0.076, 0.171, 0.019, [0.018, 0.020, 0.024, 1], 0, 0.013 + 0.0855, 0);
  monoSlab.mat = [0.06, 0.48, 0];
  monolith.add(monoBase, monoRim, monoSlab);
  // 4 miniature Tycho excavation corner floodlights aimed toward the monolith
  for (const sx of [-1, 1]) for (const sz of [-1, 1]) {
    const post = cyl(0.0022, 0.022, [0.35, 0.37, 0.40, 1], sx * 0.066, 0.019, sz * 0.050); post.mat = [0.35, 0.7, 0];
    const lamp = box(0.007, 0.005, 0.007, [1.0, 0.90, 0.68, 1], sx * 0.064, 0.031, sz * 0.048); lamp.mat = [0.15, 0.0, 1.8];
    monolith.add(post, lamp);
  }

  // 4. Blade Runner white Origami Unicorn on the front-right edge of Beat 6 console mat (visible in q=0.66..0.71)
  const uni = new Node();
  uni.pos = [x6 + 0.34, Y0, 0.42];
  uni.rot = quat.euler(0, -0.58, 0);
  const paperW = [0.95, 0.94, 0.91, 1];
  const uBody = box(0.036, 0.016, 0.014, paperW, 0, 0.024, 0); uBody.rot = quat.euler(0, 0, 0.10);
  const uNeck = box(0.012, 0.026, 0.010, paperW, 0.016, 0.036, 0); uNeck.rot = quat.euler(0, 0, -0.36);
  const uHead = box(0.018, 0.009, 0.009, paperW, 0.024, 0.047, 0); uHead.rot = quat.euler(0, 0, -0.18);
  const uHorn = box(0.018, 0.003, 0.003, paperW, 0.035, 0.056, 0); uHorn.rot = quat.euler(0, 0, 0.62);
  const uLegF = box(0.006, 0.020, 0.008, paperW, 0.012, 0.010, 0); uLegF.rot = quat.euler(0, 0, -0.16);
  const uLegB = box(0.006, 0.020, 0.008, paperW, -0.013, 0.010, 0); uLegB.rot = quat.euler(0, 0, 0.20);
  const uTail = box(0.016, 0.005, 0.005, paperW, -0.022, 0.026, 0); uTail.rot = quat.euler(0, 0, -0.45);
  uni.add(uBody, uNeck, uHead, uHorn, uLegF, uLegB, uTail);

  // 5. The Matrix realistic two-piece translucent Red & Blue Capsules with internal microbeads & caustics (visible in q=0.87)
  const pills = new Node();
  pills.pos = [prX + 0.18, Y0, prZ + 0.22];
  const pillR = 0.0064, pillL = 0.032, pillRCap = pillR * 1.055;
  const pillShellG = capsuleShellGeom(pillR, pillL, 36, 12);
  const pillBandG = capsuleSeamBandGeom(pillR, pillL, 32);
  const pillPlaneG = planeGeom();
  const makeCausticTex = (rgbGlow) => {
    const cv = cvs(128, 128), g = cv.getContext('2d');
    // Soft transmitted jewel caustic light pool spilling out beside the capsule
    g.save();
    g.translate(66, 73); g.scale(1.0, 0.42);
    const cg = g.createRadialGradient(0, 0, 2, 0, 0, 56);
    cg.addColorStop(0.0, `rgba(${rgbGlow},0.68)`);
    cg.addColorStop(0.40, `rgba(${rgbGlow},0.28)`);
    cg.addColorStop(0.75, `rgba(${rgbGlow},0.07)`);
    cg.addColorStop(1.0, `rgba(${rgbGlow},0)`);
    g.fillStyle = cg; g.beginPath(); g.arc(0, 0, 56, 0, Math.PI * 2); g.fill();
    g.restore();
    // Tight dark ambient-occlusion contact shadow directly under the capsule belly
    g.save();
    g.translate(64, 62); g.scale(1.0, 0.30);
    const sh = g.createRadialGradient(0, 0, 2, 0, 0, 52);
    sh.addColorStop(0.0, 'rgba(0,0,0,0.68)');
    sh.addColorStop(0.50, 'rgba(0,0,0,0.34)');
    sh.addColorStop(1.0, 'rgba(0,0,0,0)');
    g.fillStyle = sh; g.beginPath(); g.arc(0, 0, 52, 0, Math.PI * 2); g.fill();
    g.restore();
    return cv;
  };
  const makeMatrixCapsule = ({ x, z, yaw, seed, shellCol, bandCol, beadA, beadB, causticRGB }) => {
    const root = new Node();
    root.pos = [x, 0, z]; root.rot = quat.euler(0, yaw, 0);
    const body = new Node();
    body.pos = [0, pillRCap, 0]; body.rot = quat.euler(0, 0, Math.PI / 2);
    const [bGeoA, bGeoB] = capsuleBeadsGeom(pillR, pillL, seed);
    const nA = new Node(bGeoA, beadA); nA.mat = [0.10, 0.04, 0.22];
    const nB = new Node(bGeoB, beadB); nB.mat = [0.08, 0.04, 0.55];
    const seam = new Node(pillBandG, bandCol); seam.mode = 4; seam.mat = [0.05, 0.0, 0.14]; seam.shadow = false;
    const shell = new Node(pillShellG, shellCol); shell.mode = 4; shell.mat = [0.042, 0.0, 0.34]; shell.shadow = false;
    body.add(nA, nB, seam, shell);
    const caust = new Node(pillPlaneG, [1, 1, 1, 1]);
    caust.tex = makeCausticTex(causticRGB); caust.mode = 2; caust.shadow = false;
    caust.mat = [0.6, 0.0, 0.42];
    caust.pos = [0, 0.0007, 0]; caust.rot = quat.euler(-Math.PI / 2, 0, 0);
    caust.scale = [pillL * 1.48, pillR * 4.2, 1];
    root.add(caust, body);
    return root;
  };
  const redPill = makeMatrixCapsule({
    x: -0.020, z: 0.006, yaw: 0.68, seed: 1999,
    shellCol: [0.92, 0.015, 0.01, 0.68], bandCol: [0.48, 0.005, 0.005, 0.55],
    beadA: [0.86, 0.04, 0.02, 1], beadB: [1.0, 0.34, 0.18, 1],
    causticRGB: '255,34,14',
  });
  const bluePill = makeMatrixCapsule({
    x: 0.022, z: -0.005, yaw: -0.34, seed: 2099,
    shellCol: [0.01, 0.30, 0.56, 0.70], bandCol: [0.005, 0.14, 0.32, 0.55],
    beadA: [0.02, 0.28, 0.68, 1], beadB: [0.16, 0.78, 0.96, 1],
    causticRGB: '18,188,240',
  });
  pills.add(redPill, bluePill);

  qaEggs.add(compCube, hal, monolith, uni, pills);
  s.root.add(scrim, heroPad, heroGrp, warehouse, grp2, rightZones, qaEggs);

  // =========================================================================
  // ONE CONTINUOUS HERMITE CAMERA ACROSS ALL 10 BEATS (g in [0, 10])
  // =========================================================================
  s.cam = path([
    // Beat 1: Cold open (0.0 .. 1.0)
    [0.00, [-0.20, Y0 + 0.10, 0.55], [-0.34, Y0 + 0.05, 0.28], 30],
    [0.40, [-0.12, Y0 + 0.20, 0.70], [-0.30, Y0 + 0.07, 0.22], 34],
    [0.62, [0.15, Y0 + 0.40, 1.50], [0.25, Y0 + 0.15, -0.05], 38],
    [0.94, [0.44, Y0 + 0.46, 1.64], [0.48, Y0 + 0.22, -0.05], 40],
    // Beat 2: Glide left to POS terminal -> swoop right to hero tower (1.0 .. 2.0)
    [1.06, [prX + 0.18, Y0 + 0.30, 0.66], [prX + 0.01, Y0 + 0.13, prZ - 0.04], 35, { focusPoint: [prX, Y0 + 0.18, prZ - 0.10] }],
    [1.46, [prX + 0.10, Y0 + 0.26, 0.58], [prX + 0.00, Y0 + 0.17, prZ - 0.06], 34, { focusPoint: [prX, Y0 + 0.20, prZ - 0.11] }],
    [1.68, [0.02, Y0 + 0.38, 1.32], [0.04, Y0 + 0.17, -0.06], 37],
    [1.96, [0.06, Y0 + 0.35, 1.24], [0.06, Y0 + 0.16, -0.04], 37],
    // Beat 3: Hero closed-loop -> backdrop drop & 500-table crane-out -> dive back to hero tower (2.0 .. 3.0)
    [2.40, [0.12, Y0 + 0.36, 1.24], [0.12, Y0 + 0.16, -0.04], 37],
    [2.54, [0.08, 2.80, 4.20], [0.00, 0.10, -0.40], 39],
    [2.68, [-0.20, 13.50, 17.20], [0.00, 0.00, -0.50], 41],
    [2.80, [0.40, 16.40, 20.60], [0.00, 0.00, -0.40], 42],
    [2.93, [0.36, 2.10, 3.40], [0.36, Y0 + 0.22, -0.10], 39],
    // Beat 4: Same hero tower explodes into 5 parts -> World Model slides out -> < 2 GB rim (3.0 .. 4.0)
    [3.04, [0.32, Y0 + 0.34, 1.44], [0.42, Y0 + 0.24, -0.10], 38],
    [3.36, [0.42, Y0 + 0.39, 1.60], [0.46, Y0 + 0.30, -0.10], 38],
    [3.78, [0.50, Y0 + 0.34, 1.54], [0.50, Y0 + 0.20, -0.10], 36],
    // Beat 5: Shift right to frame same 4-floor hero tower + live 3Blue1Brown cliff plot (4.0 .. 5.0)
    [4.08, [0.64, Y0 + 0.34, 1.56], [0.64, Y0 + 0.24, -0.10], 38],
    [4.55, [0.74, Y0 + 0.34, 1.60], [0.74, Y0 + 0.25, -0.10], 38],
    [4.94, [0.80, Y0 + 0.33, 1.56], [0.80, Y0 + 0.25, -0.10], 37],
    // Beat 6: Swoop right & overhead to split-channel TEXT/CAMERA board -> dive to blind arm (5.0 .. 6.0)
    [5.08, [x6, Y0 + 1.32, 0.10], [x6, Y0 + 0.02, -0.08], 38],
    [5.72, [x6, Y0 + 1.24, 0.14], [x6, Y0 + 0.02, -0.06], 37],
    [5.84, [x6 - 0.18, Y0 + 0.30, 1.72], [x6 - 0.36, Y0 + 0.08, 1.00], 38],
    [5.96, [x6 - 0.26, Y0 + 0.19, 1.56], [x6 - 0.38, Y0 + 0.08, 1.03], 36],
    // Beat 7: Lift & glide overhead to GPU profiler -> swoop right to 1.5 GB fit (6.0 .. 7.0)
    [6.10, [x7L, Y0 + 1.36, 0.16], [x7L, Y0 + 0.02, 0.00], 38],
    [6.82, [x7L, Y0 + 1.28, 0.18], [x7L, Y0 + 0.02, 0.00], 37],
    [6.90, [x7R + 0.00, Y0 + 0.38, 1.34], [x7R + 0.08, Y0 + 0.14, 0.00], 39],
    [6.98, [x7R + 0.10, Y0 + 0.32, 1.22], [x7R + 0.08, Y0 + 0.14, 0.00], 38],
    // Beat 8: Fourth-wall curved coding-agent command array -> sweep right to physical ~1 GB winning stack (7.0 .. 8.0)
    [7.08, [x8M, Y0 + 0.42, 1.62], [x8M, Y0 + 0.32, -0.36], 42],
    [7.36, [x8M - 0.06, Y0 + 0.36, 1.22], [x8M + 0.04, Y0 + 0.33, -0.42], 40],
    [7.58, [x8M + 0.36, Y0 + 0.34, 1.18], [x8M + 0.56, Y0 + 0.30, -0.26], 39],
    [7.74, [x8R - 0.26, Y0 + 0.38, 1.36], [x8R - 0.18, Y0 + 0.16, -0.02], 39],
    [7.96, [x8R - 0.18, Y0 + 0.32, 1.18], [x8R - 0.18, Y0 + 0.15, -0.02], 38],
    // Beat 9: Glide right to Hanoi heist -> PROPOSAL.MD -> dual scales (8.0 .. 9.0)
    [8.08, [x9O - 0.98, Y0 + 0.36, 1.14], [x9O - 0.84, Y0 + 0.10, -0.04], 36],
    [8.54, [x9O - 0.80, Y0 + 0.34, 1.14], [x9O - 0.80, Y0 + 0.11, -0.04], 36],
    [8.64, [x9O + 0.24, Y0 + 0.22, 0.40], [x9O + 0.24, Y0 + 0.17, -0.26], 36],
    [8.74, [x9O + 0.26, Y0 + 0.22, 0.42], [x9O + 0.24, Y0 + 0.17, -0.26], 36],
    [8.83, [x9O + 1.30, Y0 + 0.32, 1.10], [x9O + 1.31, Y0 + 0.09, 0.00], 38],
    [8.96, [x9O + 1.32, Y0 + 0.29, 1.02], [x9O + 1.31, Y0 + 0.09, 0.00], 38],
    // Beat 10: Intimate closing hero shot of arm + sealed < 2 GB box, holding cleanly for end credits (9.0 .. 10.0)
    [9.10, [x10 + 0.06, Y0 + 0.34, 1.08], [x10 + 0.02, Y0 + 0.12, 0.06], 36],
    [9.58, [x10 + 0.02, Y0 + 0.37, 1.18], [x10 - 0.02, Y0 + 0.14, 0.05], 36],
    [10.00, [x10 - 0.04, Y0 + 0.40, 1.30], [x10 - 0.06, Y0 + 0.15, 0.04], 36],
  ]);

  const baseDecH = floorH(1.41, 1), dropWM4 = floorH(0.49) + 0.004;
  const weights9 = [0.83, 0.63, 2.85, 0.99, 0.30];
  const dxBox9 = cpu9.pos[0] - tw9.pos[0], dzBox9 = cpu9.pos[2] - tw9.pos[2];
  let lastTxt9 = '';

  s.tick = (g, t, camFn) => {
    const ct = camFn(g).target;
    qaEggs.visible = false;
    s.shadowCenter = [ct[0], 0, ct[2]];

    // Smooth lighting mood transitions: cold blue in Beat 6 (g in 5..6), obsidian terminal dark-mode in Beat 8 command array (g in 7.0..7.65)
    const cold = smooth(seg(g, 4.92, 5.10)) * (1 - smooth(seg(g, 5.92, 6.10)));
    const dark8 = smooth(seg(g, 6.96, 7.12)) * (1 - smooth(seg(g, 7.56, 7.72)));
    const sunR = lerp(1.85, 0.9, cold), sunG = lerp(1.65, 1.1, cold), sunB = lerp(1.35, 1.6, cold);
    s.sunCol = [lerp(sunR, 0.45, dark8), lerp(sunG, 0.62, dark8), lerp(sunB, 0.72, dark8)];
    s.sky = [lerp(lerp(0.26, 0.28, cold), 0.08, dark8), lerp(lerp(0.28, 0.36, cold), 0.12, dark8), lerp(lerp(0.32, 0.55, cold), 0.16, dark8)];
    s.ground = [lerp(lerp(0.16, 0.18, cold), 0.05, dark8), lerp(lerp(0.13, 0.20, cold), 0.07, dark8), lerp(lerp(0.10, 0.28, cold), 0.09, dark8)];
    s.bg = [lerp(lerp(0.92, 0.62, cold), 0.05, dark8), lerp(lerp(0.87, 0.68, cold), 0.07, dark8), lerp(lerp(0.77, 0.74, cold), 0.09, dark8)];

    // Warehouse visibility & scrim drop (warehouse sits behind scrim/outside frustum when toggled)
    const inWarehouse = g > 2.30 && g < 2.98;
    warehouse.visible = inWarehouse;
    rightZones.visible = !inWarehouse;
    // Distance-based zone culling: toggle only when strictly off-screen or behind closed scrim
    heroPad.visible = heroGrp.visible = g < 5.35;
    grp2.visible = !inWarehouse && g < 2.02;
    grp6.visible = !inWarehouse && g > 4.65 && g < 6.45;
    grp7.visible = !inWarehouse && g > 5.65 && g < 7.45;
    grp8.visible = !inWarehouse && g > 6.65 && g < 8.45;
    grp9.visible = !inWarehouse && g > 7.65 && g < 9.45;
    grp10.visible = !inWarehouse && g > 8.65;

    const wide = smooth(seg(g, 2.40, 2.72)) * (1 - smooth(seg(g, 2.82, 2.96)));
    s.shadowRadius = lerp(2.4, 22.0, wide);
    s.fog = lerp(0.004, 0.0004, wide);

    const scrimDown = smooth(seg(g, 2.38, 2.52)) * (1 - smooth(seg(g, 2.86, 2.96)));
    scrim.visible = scrimDown < 0.99;
    scrim.pos = [0, lerp(0.0, -3.10, scrimDown), -0.84];
    if (scrim.visible) {
      const camX = camFn(g).eye[0];
      for (let i = 0; i < wallBays.length; i++) {
        wallBays[i][1].visible = Math.abs(wallBays[i][0] - camX) < 4.5;
      }
    }

    // =========================================================================
    // HERO TOWER & ARM STATE (continuous across Beats 1, 2, 3, 4, 5)
    // =========================================================================
    if (g < 1.08) {
      // Beat 1: bowl-on-plate + park, then cohesive stack slam into < 2 GB box
      const u1 = clamp(g);
      T_hero.set(clamp(u1 / 0.62));
      const mA = smooth(seg(u1, 0.24, 0.32)) * (1 - smooth(seg(u1, 0.66, 0.73)));
      cModel1.visible = mA > 0.01; cModel1.pos = [twHome[0] - 0.18, 0.44, twHome[2]]; cModel1.scale = [mA, mA, 1];
      const bA = smooth(seg(u1, 0.30, 0.38)) * (1 - smooth(seg(u1, 0.68, 0.74)));
      cBench1.visible = bA > 0.01; cBench1.pos = [-0.26, 0.32, 0.10]; cBench1.scale = [bA, bA, 1];

      const ret = smooth(seg(g, 1.00, 1.07)); // return tower cleanly while camera glides left to POS
      const dx = bx1.pos[0] - twHome[0], liftH = BOXH + 0.08, n = tw_hero.floors.length;
      const ant = u1 > 0.745 && u1 < 0.775 ? Math.sin(((u1 - 0.745) / 0.030) * Math.PI) : 0;
      const up = smooth(seg(u1, 0.770, 0.822));
      const across = smooth(seg(u1, 0.786, 0.858)) * (1 - ret);
      const rawDn = clamp((u1 - 0.858) / 0.032), down = rawDn * rawDn;
      const tLand = 0.890, arc = Math.sin(across * Math.PI);
      const launchStretch = u1 > 0.770 && u1 < 0.805 ? Math.sin(((u1 - 0.770) / 0.035) * Math.PI) : 0;
      let thud = 0, yAcc = 0;
      tw_hero.floors.forEach((f, i) => {
        const lag = i * 0.004;
        const post = u1 > tLand + lag ? clamp((u1 - (tLand + lag)) / 0.055) : 0;
        const bounce = post > 0 ? Math.abs(Math.sin(post * Math.PI * 2.0)) * Math.exp(-post * 5.0) * (0.011 + i * 0.002) : 0;
        const sq = post > 0 ? Math.sin(post * Math.PI * 2.5) * Math.exp(-post * 5.2) : 0;
        const sY = 1 - ant * 0.08 + launchStretch * 0.045 - sq * (0.11 - i * 0.010);
        const sXZ = 1 + ant * 0.045 - launchStretch * 0.02 + sq * (0.065 - i * 0.006);
        const shearX = -0.012 * arc * (i / (n - 1));
        const yOff = (liftH * up + 0.022 * arc - (liftH - 0.004) * down + bounce) * (1 - ret);
        const roll = (-0.10 * arc + 0.035 * ant + sq * 0.028 * (i % 2 ? 1 : -1)) * (1 - ret);
        f.visible = true;
        f.pos = [dx * across + shearX, yAcc + yOff, 0];
        f.rot = quat.euler(0, 0, roll);
        f.scale = [sXZ, sY, sXZ];
        yAcc += f.h * sY + 0.007;
        if (post > 0) thud += Math.sin(post * Math.PI) * Math.exp(-post * 4.5) * (0.35 + f.b * 0.35);
      });
      const flare = smooth(seg(u1, 0.77, 0.83)) * (1 - smooth(seg(u1, 0.895, 0.915)));
      const b1 = clamp((u1 - 0.912) / 0.038), b2 = clamp((u1 - 0.956) / 0.038);
      const bonk = (b1 > 0 && b1 < 1 ? Math.sin(b1 * Math.PI) * Math.exp(-b1 * 1.2) : 0)
        + (b2 > 0 && b2 < 1 ? Math.sin(b2 * Math.PI) * Math.exp(-b2 * 1.4) * 0.82 : 0);
      const flutter = Math.min(1.2, thud) * 0.18;
      bx1.visible = ret < 0.98;
      bx1.pos = [lerp(0.54, 1.85, ret), 0, 0.04];
      bx1.scale = [1 + Math.min(1.2, thud) * 0.055, 1 - Math.min(1.2, thud) * 0.065, 1 + Math.min(1.2, thud) * 0.055];
      bx1.flaps[0].rot = quat.euler(-0.84 - flare * 0.36 - flutter + bonk * 0.42, 0, 0);
      bx1.flaps[1].rot = quat.euler(0, 0, 1.2 + flare * 0.30 + flutter - bonk * 1.08);
      bx1.flaps[2].rot = quat.euler(0, 0, -0.6 - flare * 0.56 - flutter + bonk * 0.52);
      if (bx1.flaps[3]) bx1.flaps[3].rot = quat.euler(1.08 + flare * 0.30 + flutter - bonk * 0.42, 0, 0);
    } else {
      cModel1.visible = cBench1.visible = bx1.visible = false;
    }

    // Beat 2: POS terminal + receipt + NO RETRAINING
    const u2 = clamp(g - 1);
    const raw2 = seg(u2, 0.05, 0.46), active2 = raw2 > 0 && raw2 < 1;
    const p2 = clamp(raw2 + (active2 ? Math.sin(raw2 * Math.PI * 16) * 0.0022 * (1 - raw2) : 0));
    paper2.visible = p2 > 0.004;
    if (paper2.visible) {
      const L = rcH2 * p2, ds = L / N2, flAmp = active2 ? 0.035 : 0.012;
      let y = 0, z = 0;
      for (let i = 0; i < N2; i++) {
        const f = (i + 0.5) / N2, sway = Math.sin(t * 3.4 - f * 2.5) * flAmp * f * f;
        const th = 0.08 + 1.15 * f * f * p2 + sway, dy = ds * Math.cos(th), dz = -ds * Math.sin(th);
        const st = strips2[i];
        st.pos = [0, y + dy * 0.5, z + dz * 0.5]; st.rot = quat.euler(-th, 0, 0); st.scale = [rcW2, ds * 1.06, 1];
        const vBot = 1 - p2 + (i / N2) * p2, vTop = 1 - p2 + ((i + 1) / N2) * p2;
        st.uv = [0, vBot, 1, vTop - vBot];
        y += dy; z += dz;
      }
    }
    const rA2 = smooth(seg(u2, 0.64, 0.74)) * (1 - smooth(seg(u2, 0.93, 0.99)));
    cRule2.visible = rA2 > 0.01; cRule2.pos = [-0.48, Y0 + 0.28, -0.02]; cRule2.scale = [rA2, rA2, 1];

    // Beat 2-3 reset & Beat 3 hero closed-loop + 500-table warehouse
    if (g >= 1.08 && g < 3.00) {
      tw_hero.floors.forEach((f) => {
        f.visible = true; f.pos = [0, f.base, 0]; f.rot = quat.id(); f.scale = [1, 1, 1];
      });
      // Reset decoder floor height & color
      const dec = tw_hero.floors[2];
      dec.kids[0].scale = [0.26, baseDecH, 0.22]; dec.kids[0].pos[1] = baseDecH / 2; dec.kids[0].color = [...C.kraft];
      dec.kids[1].pos[1] = baseDecH + 0.002;
      if (dec.kids[2]) { dec.kids[2].pos[1] = baseDecH / 2; dec.kids[2].scale[1] = 0.0285; }
    }
    if (g >= 1.08 && g < 2.00) T_hero.set(1.0);

    const u3 = clamp(g - 2);
    const in3 = g >= 2.00 && g < 3.02;
    const pS3 = in3 ? smooth(seg(u3, 0.06, 0.10)) * (1 - smooth(seg(u3, 0.17, 0.20))) : 0;
    const pFly3 = smooth(seg(u3, 0.09, 0.19));
    pol3.visible = pS3 > 0.01;
    pol3.pos = [lerp(-0.18, 0.12, pFly3), lerp(0.14, 0.042, pFly3) + Math.sin(pFly3 * Math.PI) * 0.035, lerp(0.16, -0.02, pFly3)];
    pol3.scale = [0.13 * 300 / 360 * pS3, 0.13 * pS3, 0.003];

    const tS3 = in3 ? smooth(seg(u3, 0.10, 0.14)) * (1 - smooth(seg(u3, 0.21, 0.24))) : 0;
    const tFly3 = smooth(seg(u3, 0.13, 0.23));
    ticket3.visible = tS3 > 0.01;
    ticket3.pos = [lerp(-0.16, 0.12, tFly3), lerp(0.24, 0.098, tFly3) + Math.sin(tFly3 * Math.PI) * 0.025, lerp(0.08, -0.02, tFly3)];
    ticket3.scale = [0.23 * tS3, 0.07 * tS3, 0.004];

    const clear3 = in3 ? (1 - smooth(seg(u3, 0.82, 0.91))) : 0;
    cards3.forEach((c, i) => {
      const a = smooth(seg(u3, 0.20 + i * 0.016, 0.26 + i * 0.016)), x = 0.16 + i * 0.068;
      const cS = smooth(seg(u3, 0.20 + i * 0.016, 0.22 + i * 0.016)) * clear3;
      c.visible = cS > 0.01;
      c.pos = [lerp(0.12, x, a), lerp(0.36, 0.056, a) + Math.sin(a * Math.PI) * 0.14, lerp(0.04, 0.34, a)];
      c.rot = quat.euler(0, 0, (1 - a) * 0.35);
      c.scale = [0.068 * cS, (0.068 * 340) / 240 * cS, 0.004];
    });
    const cn3A = in3 ? smooth(seg(u3, 0.00, 0.14)) * (1 - smooth(seg(u3, 0.80, 0.94))) : 0;
    cn3.visible = cn3A > 0.01; cn3.scale = [cn3A, cn3A, cn3A];
    if (in3) { const cyc3 = seg(u3, 0.02, 0.90) * 2.0; T_hero.set(cyc3 >= 2.0 ? 0.0 : cyc3, 'loop'); drawStep3(Math.round(280 * seg(u3, 0.26, 0.42))); }
    if (inWarehouse) { const whSpread = 1.0 + 1.45 * smooth(seg(u3, 0.84, 0.97)); warehouse.set(t, u3 > 0.55 && u3 < 0.86 ? 1 : 0, whSpread); }
    const bA3 = in3 ? smooth(seg(u3, 0.46, 0.54)) * (1 - smooth(seg(u3, 0.78, 0.85))) : 0;
    cBar3.visible = bA3 > 0.01; cBar3.pos = [-3.2, 3.4, 0.5]; cBar3.scale = [bA3, bA3, 1];

    // =========================================================================
    // BEAT 4 (g = 3.0 .. 4.0): Same tw_hero explodes -> World Model slides out -> < 2 GB rim
    // =========================================================================
    const u4 = clamp(g - 3), in4 = g >= 3.00 && g < 4.02;
    const bx4In = smooth(seg(g, 3.50, 3.68)) * (1 - smooth(seg(g, 3.88, 3.96)));
    bx4.visible = bx4In > 0.005;
    bx4.pos = [lerp(1.95, 0.64, bx4In), 0, 0.04];

    if (g >= 3.00 && g < 4.02) {
      T_hero.set(1.0);
      const open = smooth(seg(u4, 0.03, 0.15)) * (1 - smooth(seg(u4, 0.75, 0.85)));
      const sl = smooth(seg(u4, 0.64, 0.76)), setl = smooth(seg(u4, 0.72, 0.82));
      const bounce = setl > 0.7 && setl < 1 ? Math.sin(((setl - 0.7) / 0.3) * Math.PI) * 0.006 : 0;
      const reveals = [0.14, 0.20, 0.26, 0.42, 0.34];
      const retractOthers = 1 - smooth(seg(u4, 0.49, 0.57)), retractWM = 1 - smooth(seg(u4, 0.64, 0.70));

      tw_hero.floors.forEach((f, i) => {
        f.visible = true; f.scale = [1, 1, 1];
        let yBase = f.base + open * i * 0.064;
        if (i === 4) yBase -= setl * dropWM4 - bounce;
        if (i === 3) {
          const wmY = lerp(yBase, 0.0, smooth(seg(u4, 0.74, 0.84)));
          f.pos = [-sl * 0.36, wmY, -sl * 0.38]; f.rot = quat.euler(0, sl * 0.18, 0);
        } else {
          f.pos = [0, yBase, 0]; f.rot = quat.id();
        }
        const a = smooth(seg(u4, reveals[i], reveals[i] + 0.07)) * (i === 3 ? retractWM : retractOthers);
        const { card, line, dot } = callouts4[i];
        const vis = a > 0.01; card.visible = line.visible = dot.visible = vis;
        if (vis) {
          const yMid = yBase + f.h * 0.5, xEdge = twHome[0] + 0.14, xCard = 0.58;
          const len = (xCard - xEdge) * a;
          dot.pos = [xEdge, yMid, -0.06];
          line.pos = [xEdge + len * 0.5, yMid, -0.06]; line.scale = [Math.max(0.001, len), 0.003, 0.003];
          card.pos = [xCard + 0.01, yMid, -0.06]; card.scale = [a, a, 1];
        }
      });
      const freeA = smooth(seg(u4, 0.72, 0.80)) * (1 - smooth(seg(u4, 0.94, 0.99)));
      freeCard4.visible = freeA > 0.01; freeCard4.pos = [twHome[0] - 0.48, 0.18, -0.34]; freeCard4.scale = [freeA, freeA, 1];
      const tagA = smooth(seg(u4, 0.83, 0.90)) * (1 - smooth(seg(u4, 0.94, 0.99)));
      rimTag4.visible = tagA > 0.01; rimTag4.pos = [0.56, BOXH + 0.042, 0.12]; rimTag4.scale = [tagA, tagA, 1];
      const overA = smooth(seg(u4, 0.85, 0.92)) * (1 - smooth(seg(u4, 0.94, 0.99)));
      overCard4.visible = overA > 0.01; overCard4.pos = [twHome[0] - 0.12, 0.45, 0.04]; overCard4.scale = [overA, overA, 1];
    } else {
      callouts4.forEach(({ card, line, dot }) => { card.visible = line.visible = dot.visible = false; });
      freeCard4.visible = rimTag4.visible = overCard4.visible = false;
    }

    // =========================================================================
    // BEAT 5 (g = 4.0 .. 5.0): Same 4-floor tw_hero compresses beside live 3Blue1Brown plot
    // =========================================================================
    const u5 = clamp(g - 4);
    // Descend smoothly from ABOVE the top of frame (zero floor clipping!) and retract upward on exit
    const b5In = smooth(seg(g, 3.96, 4.08)) * (1 - smooth(seg(g, 5.02, 5.10)));
    grp5.visible = b5In > 0.005;
    board5.pos[1] = lerp(Y0 + 1.42, Y0 + 0.355, b5In);

    if (g >= 4.02 && g < 5.15) {
      let prog = 0;
      for (let i = 0; i < pts5.length - 1; i++) prog += smooth(seg(u5, pts5[i].u, pts5[i + 1].u));
      drawPlot5(prog);

      // Explicitly seat lower floors (0, 1, 2) cleanly at their base so no exploded offset leaks from Beat 4
      for (let i = 0; i <= 2; i++) {
        const fl = tw_hero.floors[i];
        fl.visible = true; fl.pos = [0, fl.base, 0]; fl.rot = quat.id(); fl.scale = [1, 1, 1];
      }
      const idx = Math.min(3, Math.floor(prog)), frac = prog - idx;
      const k = lerp(pts5[idx].k, pts5[idx + 1].k, frac);
      const dec = tw_hero.floors[2], wm = tw_hero.floors[3], act = tw_hero.floors[4];
      const wmAway = smooth(seg(g, 4.00, 4.08));
      wm.visible = wmAway < 0.98;
      wm.pos = [lerp(-0.36, -1.25, wmAway), 0.0, -0.38];

      // Compress LANGUAGE DECODER cleanly in place; keep ACTION HEAD perfectly upright & seated right on top (zero overlap!)
      const decH = Math.max(0.018, baseDecH * k);
      dec.kids[0].scale = [0.26, decH, 0.22]; dec.kids[0].pos[1] = decH / 2; dec.kids[1].pos[1] = decH + 0.002;
      if (dec.kids[2]) { dec.kids[2].pos[1] = decH / 2; dec.kids[2].scale[1] = Math.min(0.0285, decH * 0.68); }
      const redMix = smooth(seg(u5, 0.74, 0.82));
      dec.kids[0].color = [lerp(C.kraft[0], C.red[0], redMix), lerp(C.kraft[1], C.red[1], redMix), lerp(C.kraft[2], C.red[2], redMix), 1];

      act.visible = true;
      act.pos = [0, dec.base + decH + 0.004, 0];
      act.rot = quat.id();
      act.scale = [1, 1, 1];

      const bA5 = smooth(seg(u5, 0.04, 0.14)) * (1 - smooth(seg(u5, 0.94, 1.00)));
      cBit5.visible = bA5 > 0.01; cBit5.pos = [twHome[0] - 0.18, Y0 + 0.42, 0.04]; cBit5.scale = [bA5, bA5, 1];
    } else {
      cBit5.visible = false;
    }

    // =========================================================================
    // BEAT 6 (g = 5.0 .. 6.0): Top-down split-channel TEXT/CAMERA -> blind arm
    // =========================================================================
    const u6 = clamp(g - 5);
    if (g >= 4.90 && g < 6.15) drawBoard6(u6);
    T6.set(seg(u6, 0.70, 1.00), 'empty');
    const bA6 = smooth(seg(u6, 0.82, 0.90)) * (1 - smooth(seg(g, 5.95, 6.04)));
    blind6.visible = bA6 > 0.01; blind6.pos = [x6 - 0.62, Y0 + 0.17 + 0.005 * Math.sin(u6 * 20), 1.06]; blind6.scale = [bA6, bA6, 1];

    // =========================================================================
    // BEAT 7 (g = 6.0 .. 7.0): Top-down GPU profiler -> 1.5 GB fit inside < 2 GB
    // =========================================================================
    const u7 = clamp(g - 6);
    if (g >= 5.90 && g < 7.15) drawProf7(u7);
    const drop7 = smooth(seg(u7, 0.84, 0.93));
    tw7.pos[1] = Y0 + lerp(0.46, 0.006, drop7);
    const fA7 = smooth(seg(u7, 0.90, 0.96)) * (1 - smooth(seg(g, 6.97, 7.04)));
    cFit7.visible = fA7 > 0.01;
    cFit7.pos = [bx7.pos[0] - 0.32, Y0 + BOXH + 0.08, 0.06]; cFit7.scale = [fA7, fA7, 1];
    T7.set(seg(u7, 0.85, 1.00), 'ok');

    // =========================================================================
    // BEAT 8 (g = 7.0 .. 8.0): Fourth-wall coding-agent command array -> ~1 GB (-80%) recipe
    // =========================================================================
    const u8 = clamp(g - 7);
    if (g >= 6.90 && g < 8.15) drawAgentScreens(u8, t);
    const sl8 = smooth(seg(u8, 0.62, 0.74)), th8 = smooth(seg(u8, 0.70, 0.86)), k8 = lerp(1, 0.2, th8);
    setThin(tw8, k8);
    WM8.pos = [-sl8 * 0.52, lerp(WM8.base, 0.0, smooth(seg(u8, 0.65, 0.76))), sl8 * 0.12];
    WM8.rot = quat.euler(0, sl8 * 0.2, 0);
    const rA8 = smooth(seg(u8, 0.76, 0.84)) * (1 - smooth(seg(g, 7.95, 8.04)));
    cRes8.visible = rA8 > 0.01; cRem8.visible = rA8 > 0.01;
    cRes8.pos = [x8R - 0.76, Y0 + 0.22, 0.06]; cRes8.scale = [rA8, rA8, 1];
    cRem8.pos = [x8R - 0.09, Y0 + BOXH + 0.04, 0.06]; cRem8.scale = [rA8, rA8, 1];

    // =========================================================================
    // BEAT 9 (g = 8.0 .. 9.0): Hanoi VRAM heist -> PROPOSAL.MD -> dual scales
    // =========================================================================
    const u9 = clamp(g - 8);
    let gb9 = 0, flight9 = false;
    tw9.floors.forEach((f, i) => {
      const orderOut = 4 - i, tOut0 = 0.06 + orderOut * 0.042, tOut1 = tOut0 + 0.072;
      const out = smooth(seg(u9, tOut0, tOut1));
      const tBack0 = 0.43 + i * 0.025, tBack1 = tBack0 + 0.055;
      const back = smooth(seg(u9, tBack0, tBack1));
      if (u9 < 0.42) {
        if (out < 0.15) gb9 += weights9[i];
        if (out > 0 && out < 1) flight9 = true;
        const dropIn = smooth(seg(out, 0.72, 1.0));
        f.pos = [dxBox9 * out, lerp(f.base, 0.14, out) + Math.sin(out * Math.PI) * 0.16 - dropIn * 0.14, dzBox9 * out];
        f.rot = quat.euler(Math.sin(out * Math.PI) * 0.15, out * 0.25, -Math.sin(out * Math.PI) * 0.25);
        f.visible = out < 0.96;
      } else {
        if (back > 0 && back < 1) flight9 = true;
        f.pos = [dxBox9 * (1 - back), lerp(0.06, f.base, back) + Math.sin(back * Math.PI) * 0.18, dzBox9 * (1 - back)];
        f.rot = quat.euler(Math.sin(back * Math.PI) * 0.14, (1 - back) * 0.25, Math.sin(back * Math.PI) * 0.22);
        f.visible = back > 0.04;
      }
    });
    const hop9 = flight9 ? Math.abs(Math.sin(t * 16)) * 0.02 : 0;
    const agX9 = u9 < 0.42 ? lerp(x9O - 0.88, x9O - 0.72, smooth(seg(u9, 0.06, 0.34))) : lerp(x9O - 0.72, x9O - 0.88, smooth(seg(u9, 0.43, 0.58)));
    ag9.pos = [agX9, Y0 + hop9, 0.16];
    ag9.rot = quat.euler(0, u9 < 0.42 ? 0.35 : -0.35, flight9 ? Math.sin(t * 16) * 0.1 : 0);
    const thud9 = seg(u9, 0.31, 0.38), th9 = thud9 > 0 && thud9 < 1 ? Math.sin(thud9 * Math.PI) * Math.exp(-thud9 * 2.5) : 0;
    const shut9 = smooth(seg(u9, 0.32, 0.38)) * (1 - smooth(seg(u9, 0.40, 0.44)));
    cpu9.scale = [1 + th9 * 0.07, 1 - th9 * 0.09, 1 + th9 * 0.07];
    if (cpu9.flaps.length >= 4) {
      cpu9.flaps[0].rot = quat.euler(lerp(-0.95, 1.48, shut9), 0, 0);
      cpu9.flaps[1].rot = quat.euler(0, 0, lerp(1.25, -1.45, shut9));
      cpu9.flaps[2].rot = quat.euler(0, 0, lerp(-0.75, 1.45, shut9));
      cpu9.flaps[3].rot = quat.euler(lerp(1.15, -1.48, shut9), 0, 0);
    }
    const shownGb9 = u9 < 0.42 ? gb9 : 0, txt9 = `${shownGb9.toFixed(2)} GB`;
    if (txt9 !== lastTxt9) { lastTxt9 = txt9; sc9.read(txt9, shownGb9 < 0.05); }
    const sA9 = smooth(seg(u9, 0.34, 0.40)) * (1 - smooth(seg(u9, 0.44, 0.49)));
    cScore9.visible = sA9 > 0.01; cScore9.pos = [x9O - 1.28, Y0 + 0.20, 0.06]; cScore9.scale = [sA9, sA9, 1];
    const cA9 = smooth(seg(u9, 0.46, 0.50)) * (1 - smooth(seg(u9, 0.52, 0.55)));
    cCheat9.visible = cA9 > 0.01; cCheat9.pos = [x9O - 1.30, Y0 + 0.30, 0.06]; cCheat9.scale = [cA9, cA9, 1];
    doc9.set([1, 2, 3], smooth(seg(u9, 0.62, 0.72)));
    const bA9 = smooth(seg(u9, 0.79, 0.86)) * (1 - smooth(seg(g, 8.95, 9.04)));
    const pA9 = smooth(seg(u9, 0.87, 0.94)) * (1 - smooth(seg(g, 8.95, 9.04)));
    cBefore9.visible = bA9 > 0.01; cBefore9.pos = [x9O + 0.92, Y0 + 0.16, 0.04]; cBefore9.scale = [bA9, bA9, 1];
    cPeak9.visible = pA9 > 0.01; cPeak9.pos = [x9O + 1.38, Y0 + 0.16, 0.06]; cPeak9.scale = [pA9, pA9, 1];

    // =========================================================================
    // BEAT 10 (g = 9.0 .. 10.0): Close (packed box seals + arm finishes & parks)
    // =========================================================================
    const u10 = clamp(g - 9);
    const ld10 = smooth(seg(u10, 0.08, 0.34));
    lid10.pos = [bx10X, Y0 + lerp(0.70, BOXH + 0.003, ld10), bx10Z];
    lid10.rot = quat.euler(0.45 * (1 - ld10), 0, 0);
    const flA10 = 1 - smooth(seg(u10, 0.22, 0.33));
    box10.flaps.forEach((f) => { f.visible = flA10 > 0.01; f.scale = [1, flA10, 1]; });
    T10.set(seg(u10, 0.18, 0.78), 'ok');
    const sA10 = smooth(seg(u10, 0.34, 0.46)) * (1 - smooth(seg(u10, 0.74, 0.82)));
    cSum10.visible = sA10 > 0.01; cSum10.pos = [x10 - 0.10, Y0 + 0.36, 0.06]; cSum10.scale = [sA10, sA10, 1];
  };


  // =========================================================================
  // POST-PRESENTATION Q&A WALK (120s calm, reflective first-person studio tour)
  // Flows seamlessly from the exact Beat 10 end camera; low eye-level tabletop
  // angles, shallow DOF, slow breathing pace (no explainer overhead shots).
  // =========================================================================
  s.qaDuration = 120.0;
  s.qaCam = path([
    // 0.00..0.11 (0:00..0:13): Linger quietly at the closing bench, slowly drifting closer to the working arm & sealed box
    [0.00, [x10 - 0.04, Y0 + 0.40, 1.30], [x10 - 0.06, Y0 + 0.15, 0.04], 36],
    [0.06, [x10 + 0.48, Y0 + 0.24, 0.94], [x10 - 0.14, Y0 + 0.13, 0.08], 34],
    [0.12, [x10 - 0.56, Y0 + 0.28, 0.98], [x10 + 0.16, Y0 + 0.13, 0.04], 34],
    // 0.15..0.28 (0:18..0:34): Slow eye-level walk past Beat 9's dual scales & the softly lit PROPOSAL.MD monitor
    [0.18, [x9O + 1.62, Y0 + 0.22, 0.84], [x9O + 1.18, Y0 + 0.10, -0.02], 34],
    [0.24, [x9O + 0.64, Y0 + 0.25, 0.56], [x9O + 0.22, Y0 + 0.18, -0.26], 34],
    [0.29, [x9O - 0.58, Y0 + 0.27, 0.88], [x9O - 0.98, Y0 + 0.12, -0.04], 35],
    // 0.33..0.50 (0:40..1:00): Step quietly into the dark obsidian Beat 8 command center; slow first-person gaze across the glowing terminals
    [0.34, [x8M + 0.86, Y0 + 0.32, 1.32], [x8M + 0.12, Y0 + 0.34, -0.34], 38],
    [0.41, [x8M + 0.06, Y0 + 0.30, 0.96], [x8M - 0.08, Y0 + 0.35, -0.42], 37],
    [0.48, [x8M - 0.82, Y0 + 0.34, 1.24], [x8M + 0.06, Y0 + 0.33, -0.32], 38],
    // 0.53..0.67 (1:04..1:20): Step back into warm light; low oblique glide across the brushed-aluminum profiler & 2-bit camera console
    [0.54, [x7L + 0.72, Y0 + 0.34, 0.78], [x7L - 0.12, Y0 + 0.04, -0.04], 35],
    [0.60, [x7L - 0.58, Y0 + 0.28, 0.82], [x7L + 0.10, Y0 + 0.03, 0.00], 35],
    [0.66, [x6 + 0.62, Y0 + 0.30, 0.76], [x6 - 0.10, Y0 + 0.04, -0.04], 35],
    [0.71, [x6 - 0.52, Y0 + 0.22, 1.24], [x6 - 0.32, Y0 + 0.10, 0.88], 35],
    // 0.75..0.85 (1:30..1:42): Quiet contemplative pass along the hero bench, looking past the cliff display to the arm & book stack
    [0.76, [1.48, Y0 + 0.34, 1.06], [0.58, Y0 + 0.24, -0.10], 35],
    [0.82, [0.46, Y0 + 0.28, 1.18], [-0.14, Y0 + 0.14, 0.06], 35],
    // 0.86..0.99 (1:43..1:59): Slow drift past the warm countertop receipt printer & smooth bench-level return glide along the lit studio corridor
    [0.87, [prX + 0.42, Y0 + 0.24, 0.68], [prX - 0.02, Y0 + 0.15, prZ - 0.04], 34],
    [0.91, [3.60, Y0 + 0.46, 1.56], [4.90, Y0 + 0.20, -0.12], 36],
    [0.95, [10.60, Y0 + 0.46, 1.58], [11.90, Y0 + 0.22, -0.12], 36],
    [0.98, [15.40, Y0 + 0.44, 1.48], [16.40, Y0 + 0.18, -0.06], 36],
    // 1.00 (2:00): Seamless return to Beat 10 closing frame for infinite calm loop
    [1.00, [x10 - 0.04, Y0 + 0.40, 1.30], [x10 - 0.06, Y0 + 0.15, 0.04], 36],
  ]);

  s.qaTick = (q, t, camFn) => {
    const cam = camFn(q);
    const camX = cam.eye[0], minX = Math.min(camX, cam.target[0]), maxX = Math.max(camX, cam.target[0]);
    s.shadowCenter = [cam.target[0], 0, cam.target[2]];

    // Gentle reflective lighting moods: cool blue over Beat 6 (q ~ 0.63..0.73), obsidian dark-mode in Beat 8 (q ~ 0.31..0.51)
    const cold = smooth(seg(q, 0.63, 0.66)) * (1 - smooth(seg(q, 0.71, 0.74)));
    const dark8 = smooth(seg(q, 0.31, 0.35)) * (1 - smooth(seg(q, 0.48, 0.52)));
    const sunR = lerp(1.85, 0.9, cold), sunG = lerp(1.65, 1.1, cold), sunB = lerp(1.35, 1.6, cold);
    s.sunCol = [lerp(sunR, 0.45, dark8), lerp(sunG, 0.62, dark8), lerp(sunB, 0.72, dark8)];
    s.sky = [lerp(lerp(0.26, 0.28, cold), 0.08, dark8), lerp(lerp(0.28, 0.36, cold), 0.12, dark8), lerp(lerp(0.32, 0.55, cold), 0.16, dark8)];
    s.ground = [lerp(lerp(0.16, 0.18, cold), 0.05, dark8), lerp(lerp(0.13, 0.20, cold), 0.07, dark8), lerp(lerp(0.10, 0.28, cold), 0.09, dark8)];
    s.bg = [lerp(lerp(0.92, 0.62, cold), 0.05, dark8), lerp(lerp(0.87, 0.68, cold), 0.07, dark8), lerp(lerp(0.77, 0.74, cold), 0.09, dark8)];

    warehouse.visible = false;
    rightZones.visible = true;
    scrim.visible = true;
    scrim.pos = [0, 0, -0.84];
    for (let i = 0; i < wallBays.length; i++) wallBays[i][1].visible = wallBays[i][0] > minX - 7.5 && wallBays[i][0] < maxX + 9.5;
    s.shadowRadius = 3.2;
    s.fog = 0.004;

    // Sightline-aware zone culling around both camera eye and look target (prevents empty corridor voids on return glide)
    heroPad.visible = heroGrp.visible = minX < 6.5;
    grp2.visible = minX < 4.5;
    grp5.visible = maxX > -2.5 && minX < 6.5;
    grp6.visible = maxX > -0.5 && minX < 8.0;
    grp7.visible = maxX > 1.5 && minX < 12.0;
    grp8.visible = maxX > 5.5 && minX < 16.0;
    grp9.visible = maxX > 9.5 && minX < 20.0;
    grp10.visible = maxX > 12.0;

    // Hide all explainer callout cards so the reflective walk is pure calm 3D space
    cModel1.visible = cBench1.visible = bx1.visible = bx4.visible = false;
    pol3.visible = ticket3.visible = cn3.visible = cBar3.visible = false;
    cards3.forEach((c) => { c.visible = false; });
    callouts4.forEach(({ card, line, dot }) => { card.visible = line.visible = dot.visible = false; });
    freeCard4.visible = rimTag4.visible = overCard4.visible = false;
    cRule2.visible = cBit5.visible = blind6.visible = cFit7.visible = false;
    cRes8.visible = cRem8.visible = cScore9.visible = cCheat9.visible = cBefore9.visible = cPeak9.visible = cSum10.visible = false;

    // Gentle living lab ambience
    if (heroGrp.visible) {
      T_hero.set((t * 0.11) % 1, 'loop');
      for (let i = 0; i <= 2; i++) {
        const fl = tw_hero.floors[i]; fl.visible = true; fl.pos = [0, fl.base, 0]; fl.rot = quat.id(); fl.scale = [1, 1, 1];
      }
      tw_hero.floors[3].visible = false;
      const dec = tw_hero.floors[2], act = tw_hero.floors[4];
      const decH = baseDecH * 0.25;
      dec.kids[0].scale = [0.26, decH, 0.22]; dec.kids[0].pos[1] = decH / 2; dec.kids[1].pos[1] = decH + 0.002; dec.kids[0].color = [...C.kraft];
      if (dec.kids[2]) { dec.kids[2].pos[1] = decH / 2; dec.kids[2].scale[1] = Math.min(0.0285, decH * 0.68); }
      act.visible = true; act.pos = [0, dec.base + decH + 0.004, 0]; act.rot = quat.id(); act.scale = [1, 1, 1];
    }
    if (grp5.visible) { board5.pos[1] = Y0 + 0.355; drawPlot5(4.0); }
    if (grp2.visible) {
      paper2.visible = true;
      const L = rcH2, ds = L / N2;
      let y = 0, z = 0;
      for (let i = 0; i < N2; i++) {
        const f = (i + 0.5) / N2, sway = Math.sin(t * 1.8 - f * 2.5) * 0.010 * f * f;
        const th = 0.08 + 1.15 * f * f + sway, dy = ds * Math.cos(th), dz = -ds * Math.sin(th);
        const st = strips2[i]; st.pos = [0, y + dy * 0.5, z + dz * 0.5]; st.rot = quat.euler(-th, 0, 0); st.scale = [rcW2, ds * 1.06, 1];
        st.uv = [0, i / N2, 1, 1 / N2]; y += dy; z += dz;
      }
    }
    if (grp6.visible) { drawBoard6(0.75); T6.set((t * 0.12) % 1, 'empty'); }
    if (grp7.visible) { drawProf7(0.84); tw7.pos[1] = Y0 + 0.006; T7.set((t * 0.11) % 1, 'loop'); }
    qaEggs.visible = true;
    halEye.mat = [0.1, 0, 1.2 + 0.55 * Math.sin(t * 1.4)];
    if (grp8.visible) {
      // Discreet ~4.2s Matrix rain + innocent :3 -> smug :3 glitch right as camera centers on monolith (q = 0.382..0.418)
      const qaGlitch = smooth(seg(q, 0.388, 0.398)) * (1 - smooth(seg(q, 0.408, 0.418)));
      drawAgentScreens(0.55 + 0.22 * Math.sin(t * 0.18), t, qaGlitch);
      setThin(tw8, 0.2); WM8.visible = false;
    }
    if (grp9.visible) { doc9.set([1, 2, 3], 1.0); sc9.read('0.00 GB', true); }
    if (grp10.visible) {
      lid10.pos = [bx10X, Y0 + BOXH + 0.003, bx10Z]; lid10.rot = quat.id();
      box10.flaps.forEach((f) => { f.visible = false; });
      T10.set((t * 0.11) % 1, 'loop');
    }
  };

  return s;
}
