// The workshop around every scene: plywood bench with a cutting mat, pegboard wall, shelves,
// monitors, bins, spools, sticky notes. Everything is deferred to the depth-of-field blur.
import { Node } from './node.js';
import { box, rng, label, C } from './props.js';
import { asset } from './glb.js';
import { quat } from './math.js';

const cv = (w, h) => Object.assign(document.createElement('canvas'), { width: w, height: h });

function plywood(w, h, seed) {
  const c = cv(w, h), g = c.getContext('2d'), r = rng(seed);
  g.fillStyle = '#b48a5c'; g.fillRect(0, 0, w, h);
  for (let i = 0; i < 900; i++) { // grain streaks
    const y = r() * h, x = r() * w, l = 80 + r() * 600, a = r() * 0.1;
    g.strokeStyle = r() > 0.5 ? `rgba(90,55,25,${a})` : `rgba(235,200,150,${a})`; g.lineWidth = 1 + r() * 2;
    g.beginPath(); g.moveTo(x, y); g.bezierCurveTo(x + l / 3, y + (r() - 0.5) * 6, x + l * 0.66, y + (r() - 0.5) * 6, x + l, y + (r() - 0.5) * 4); g.stroke();
  }
  for (let k = 0; k < 6; k++) { // sheet seams
    const x = (k + 1) * (w / 7) + (r() - 0.5) * 30; g.fillStyle = 'rgba(40,24,10,.5)'; g.fillRect(x, 0, 2.5, h);
    g.fillStyle = `rgba(${r() > 0.5 ? '255,225,170' : '60,35,15'},.10)`; g.fillRect(x + 2, 0, w / 7, h);
  }
  for (let i = 0; i < 50; i++) { // knots and stains
    const x = r() * w, y = r() * h, s = 6 + r() * 26, gr = g.createRadialGradient(x, y, 0, x, y, s);
    gr.addColorStop(0, 'rgba(70,40,18,.5)'); gr.addColorStop(1, 'rgba(70,40,18,0)'); g.fillStyle = gr; g.beginPath(); g.ellipse(x, y, s * 1.8, s, 0, 0, 7); g.fill();
  }
  for (let i = 0; i < 6; i++) { const x = r() * w, y = r() * h, s = 30 + r() * 50; g.strokeStyle = 'rgba(50,30,15,.35)'; g.lineWidth = 3; g.beginPath(); g.arc(x, y, s, 0, 6.28); g.stroke(); } // mug rings
  for (let i = 0; i < 320; i++) { const x = r() * w, y = r() * h, a = r() * 6.28, l = 8 + r() * 70; g.strokeStyle = `rgba(245,225,190,${0.15 + r() * 0.3})`; g.lineWidth = 1; g.beginPath(); g.moveTo(x, y); g.lineTo(x + Math.cos(a) * l, y + Math.sin(a) * l); g.stroke(); } // scratches
  return c;
}

function cuttingMat(w, h) {
  const c = cv(w, h), g = c.getContext('2d'), r = rng(19);
  // Rich tournament-green wool baize felt base with soft radial warmth & rail-edge shading
  const rad = g.createRadialGradient(w * 0.5, h * 0.48, w * 0.06, w * 0.5, h * 0.5, w * 0.64);
  rad.addColorStop(0.0, '#246646');
  rad.addColorStop(0.62, '#1d563b');
  rad.addColorStop(1.0, '#143d2a');
  g.fillStyle = rad; g.fillRect(0, 0, w, h);

  // Subtle large-scale organic wool-nap mottling (brushed baize directional light variation)
  for (let i = 0; i < 65; i++) {
    const x = r() * w, y = r() * h, radM = 40 + r() * 140;
    const gr = g.createRadialGradient(x, y, 0, x, y, radM);
    const bright = r() > 0.48;
    gr.addColorStop(0, bright ? 'rgba(90,175,128,0.045)' : 'rgba(6,24,15,0.055)');
    gr.addColorStop(1, 'rgba(0,0,0,0)');
    g.fillStyle = gr; g.beginPath(); g.ellipse(x, y, radM * 1.4, radM * 0.75, (r() - 0.5) * 0.6, 0, Math.PI * 2); g.fill();
  }

  // Real pixel-level multi-scale wool felt micro-fiber grain (non-repeating plush baize texture)
  const img = g.getImageData(0, 0, w, h), d = img.data;
  let sd = 1337;
  const fast = () => { sd = (sd * 1664525 + 1013904223) >>> 0; return (sd >>> 24) / 255; };
  for (let y = 0; y < h; y++) {
    const weaveY = ((y & 1) ? 2 : -2) + Math.sin(y * 0.42) * 1.5;
    for (let x = 0; x < w; x++) {
      const idx = (y * w + x) * 4;
      const n1 = (fast() - 0.5) * 20;
      const n2 = (fast() - 0.5) * 10;
      const weaveX = ((x & 1) ? 1.5 : -1.5);
      const delta = n1 + n2 * 0.5 + (weaveX + weaveY) * 0.55;
      d[idx] = Math.max(0, Math.min(255, d[idx] + delta * 0.72));
      d[idx + 1] = Math.max(0, Math.min(255, d[idx + 1] + delta * 1.05));
      d[idx + 2] = Math.max(0, Math.min(255, d[idx + 2] + delta * 0.80));
    }
  }
  g.putImageData(img, 0, 0);

  // Soft tiny fuzzy wool nap fibers scattered organically (no harsh straight scratches)
  for (let i = 0; i < 1800; i++) {
    const x = r() * w, y = r() * h, a = (r() - 0.5) * 0.9, l = 2.5 + r() * 5.5;
    g.strokeStyle = r() > 0.45 ? `rgba(145,215,175,${0.04 + r() * 0.06})` : `rgba(8,28,18,${0.05 + r() * 0.07})`;
    g.lineWidth = 0.8 + r() * 0.8;
    g.beginPath(); g.moveTo(x, y); g.lineTo(x + Math.cos(a) * l, y + Math.sin(a) * l); g.stroke();
  }

  // Refined inset studio bench markings (delicate chalk-ivory grid & center calibration ring)
  const padX = w * 0.032, padY = h * 0.052, iw = w - padX * 2, ih = h - padY * 2;
  const cols = 16, rows = 9;
  for (let i = 0; i <= cols; i++) {
    const x = padX + (i / cols) * iw, maj = i % 4 === 0;
    g.strokeStyle = maj ? 'rgba(235,244,232,0.24)' : 'rgba(235,244,232,0.09)';
    g.lineWidth = maj ? 1.6 : 1;
    g.beginPath(); g.moveTo(x, padY); g.lineTo(x, h - padY); g.stroke();
  }
  for (let j = 0; j <= rows; j++) {
    const y = padY + (j / rows) * ih, maj = j % 3 === 0;
    g.strokeStyle = maj ? 'rgba(235,244,232,0.24)' : 'rgba(235,244,232,0.09)';
    g.lineWidth = maj ? 1.6 : 1;
    g.beginPath(); g.moveTo(padX, y); g.lineTo(w - padX, y); g.stroke();
  }
  g.strokeStyle = 'rgba(238,246,236,0.28)'; g.lineWidth = 2.2;
  g.beginPath(); g.arc(w * 0.5, h * 0.5, Math.min(iw, ih) * 0.28, 0, Math.PI * 2); g.stroke();
  // Soft inner cushion shadow around all 4 edges where the felt meets the walnut rail
  const edgeW = Math.round(w * 0.022);
  for (const [x0, y0, x1, y1, rx, ry, rw, rh] of [
    [0, 0, 0, edgeW, 0, 0, w, edgeW],
    [0, h, 0, h - edgeW, 0, h - edgeW, w, edgeW],
    [0, 0, edgeW, 0, 0, 0, edgeW, h],
    [w, 0, w - edgeW, 0, w - edgeW, 0, edgeW, h],
  ]) {
    const eg = g.createLinearGradient(x0, y0, x1, y1);
    eg.addColorStop(0, 'rgba(4,16,10,0.58)'); eg.addColorStop(1, 'rgba(4,16,10,0)');
    g.fillStyle = eg; g.fillRect(rx, ry, rw, rh);
  }
  return c;
}

function walnutWood(w = 512, h = 256) {
  const c = cv(w, h), g = c.getContext('2d'), r = rng(42);
  g.fillStyle = '#5a3a23'; g.fillRect(0, 0, w, h);
  for (let i = 0; i < 420; i++) {
    const y = r() * h, x = r() * w, l = 70 + r() * 260, a = 0.05 + r() * 0.12;
    g.strokeStyle = r() > 0.45 ? `rgba(38,21,10,${a})` : `rgba(128,86,52,${a * 0.85})`;
    g.lineWidth = 1 + r() * 2.2;
    g.beginPath();
    g.moveTo(x, y);
    g.bezierCurveTo(x + l * 0.33, y + (r() - 0.5) * 5, x + l * 0.66, y + (r() - 0.5) * 5, x + l, y + (r() - 0.5) * 3);
    g.stroke();
  }
  return c;
}

function pegboard(w, h) {
  const c = cv(w, h), g = c.getContext('2d');
  g.fillStyle = '#252d30'; g.fillRect(0, 0, w, h);
  const r = rng(3); for (let i = 0; i < 600; i++) { g.fillStyle = `rgba(${r() > 0.5 ? '255,255,255' : '0,0,0'},${r() * 0.04})`; g.fillRect(r() * w, r() * h, 60 + r() * 120, 2); }
  g.fillStyle = 'rgba(5,8,10,.78)'; for (let x = 12; x < w; x += 24) for (let y = 12; y < h; y += 24) { g.beginPath(); g.arc(x, y, 3.2, 0, 6.28); g.fill(); }
  return c;
}

function screen(seed, hue) {
  const c = cv(512, 300), g = c.getContext('2d'), r = rng(seed);
  g.fillStyle = `hsl(${hue},45%,10%)`; g.fillRect(0, 0, 512, 300);
  g.strokeStyle = `hsl(${hue},80%,62%)`; g.lineWidth = 3; g.beginPath(); let y = 150;
  for (let x = 0; x <= 512; x += 8) { y = Math.min(260, Math.max(50, y + (r() - 0.5) * 34)); x ? g.lineTo(x, y) : g.moveTo(x, y); } g.stroke();
  g.fillStyle = `hsla(${hue},70%,70%,.7)`; for (let i = 0; i < 12; i++) g.fillRect(16, 14 + i * 7, 20 + r() * 110, 3);
  return c;
}

const cardboard = (n) => { n.mat = [0.95, 0, 0]; return n; };
const metal = (n, r = 0.4) => { n.mat = [r, 0.9, 0]; return n; };

function shelves(g, r) {
  const z = -2.12, X = [-2.9, -0.9, 1.1, 3.1];
  for (const x of X) g.add(metal(box(0.05, 2.0, 0.05, [0.2, 0.22, 0.24, 1], x, 1.0, z - 0.14)), metal(box(0.05, 2.0, 0.05, [0.2, 0.22, 0.24, 1], x, 1.0, z + 0.14)));
  for (const y of [0.55, 1.1, 1.65]) {
    g.add(box(6.1, 0.03, 0.32, [0.62, 0.48, 0.32, 1], 0.1, y, z));
    for (let k = 0, x = -2.8; x < 3; k++) {
      const t = r(), w = 0.22 + r() * 0.3; x += w / 2 + 0.05;
      if (t < 0.34) { const h = 0.16 + r() * 0.2, b = cardboard(box(w, h, 0.26, r() > 0.5 ? 'kraft' : 'kraft_dark', x, y + 0.015 + h / 2, z)); g.add(b, label(['PARTS', 'SERVOS', 'CABLES', 'SPARES', 'BEARINGS'][k % 5], 0.045, { font: 'stencil', color: '#2a2018' }).at(x, y + 0.03 + h * 0.5, z + 0.135)); }
      else if (t < 0.6) { const s = asset('spool'); s.pos = [x, y + 0.016, z]; const wire = [[0.78, 0.2, 0.17, 1], [0.15, 0.4, 0.7, 1], [0.9, 0.75, 0.2, 1], [0.15, 0.15, 0.16, 1]][k % 4]; for (const nm of ['core']) s.parts[nm].color = wire; g.add(s); x += 0.04; }
      else if (t < 0.8) { const h = 0.1 + r() * 0.2, b = box(w * 0.7, h, 0.2, [0.15, 0.17, 0.2, 1], x, y + 0.015 + h / 2, z); b.mat = [0.5, 0.2, 0]; g.add(b); }
      else { const s = box(w, 0.04, 0.22, 'white', x, y + 0.035, z); s.mat = [0.5, 0, 0]; g.add(s, cardboard(box(w * 0.8, 0.09, 0.2, 'kraft', x, y + 0.1, z))); }
      x += w / 2 + 0.05;
    }
  }
}

export function workshop({ w = 7, d = 4, wall = true, mat: showMat = true, props = true } = {}) {
  const g = new Node(), r = rng(11);
  const topTex = plywood(2048, Math.round(2048 * d / w) + 1, 5), top = box(w, 0.2, d, [1, 1, 1, 1], 0, -0.1, -0.3);
  top.tex = topTex; top.mode = 1; top.mat = [0.62, 0, 0]; top.uv = [0, 0, 1, 1];
  g.add(top, metal(box(w + 0.06, 0.07, 0.05, [0.4, 0.42, 0.45, 1], 0, -0.05, -0.3 + d / 2 + 0.03), 0.45), box(w, 1.4, d, [0.3, 0.22, 0.14, 1], 0, -0.9, -0.3));
  if (showMat) { const mat = box(3.6, 0.006, 1.9, [1, 1, 1, 1], 0, 0.003, 0); mat.tex = cuttingMat(2048, 1081); mat.mode = 1; mat.mat = [0.8, 0, 0]; g.add(mat); }
  if (!wall) return g;
  const wl = box(14, 4.4, 0.1, [1, 1, 1, 1], 0, 1.6, -d / 2 - 0.4); wl.tex = pegboard(2048, 640); wl.mode = 1; wl.mat = [0.9, 0, 0]; wl.shadow = false; g.add(wl);
  shelves(g, r);
  if (props) {
    for (const [x, h, sd] of [[-2.5, 205, 1], [2.45, 18, 2]]) { // glowing monitors
      const m = asset('monitor'); m.pos = [x, 0, -1.85]; m.rot = quat.euler(0, -x * 0.04, 0);
      const sc = box(0.46, 0.28, 0.004, [1, 1, 1, 1], 0, 0.26, 0.021); sc.tex = screen(sd, h); sc.mode = 1; sc.mat = [0.3, 0, 1.3]; sc.shadow = false; m.add(sc); g.add(m);
    }
  }
  const notes = [[-1.4, 1.3, '#f4d35e', 'TODO\nlabels'], [-1.05, 1.18, '#f2a6b8', '73 ms?'], [0.7, 1.4, '#9fd8cb', 'ask\nNoah'], [1.1, 1.25, '#f4d35e', '4 GB\nhard cap']];
  for (const [x, y, c, t] of notes) { const n = box(0.12, 0.12, 0.002, c, x, y, -2.33); n.rot = quat.euler(0, 0, (r() - 0.5) * 0.2); n.shadow = false; g.add(n, label(t, 0.028, { color: '#3a3226' }).at(x, y, -2.328)); }
  if (props) { const pl = asset('pliers'); pl.pos = [-2.2, 0.0, 0.7]; pl.rot = quat.euler(0, 0.6, 0); pl.scale = [1.4, 1.4, 1.4]; g.add(pl); }
  return g;
}

export { cuttingMat as cuttingMatTex, pegboard as pegboardTex, walnutWood as walnutWoodTex };
