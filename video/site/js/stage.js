// Scene helpers: keyframes, the bowl-on-plate task, lighting moods.
import { Node } from './node.js';
import { bench, bowl, plate, arm, box, cyl, rod, setRod, label, sprite, C, textCanvas } from './props.js';
import { smooth, lerp, quat } from './math.js';

export const GB = 0.067; // metres of tower per gigabyte (so the 4 GB rim is 0.268 high)
export const mix = (a, b, t) => (typeof a === 'number' ? lerp(a, b, t) : a.map((x, i) => lerp(x, b[i], t)));

// keys: [[t, value], ...] sorted by t; eased between neighbours.
export function kf(keys, u) {
  if (u <= keys[0][0]) return keys[0][1];
  for (let i = 1; i < keys.length; i++) if (u <= keys[i][0]) return mix(keys[i - 1][1], keys[i][1], smooth((u - keys[i - 1][0]) / (keys[i][0] - keys[i - 1][0])));
  return keys[keys.length - 1][1];
}
// Monotone cubic Hermite interpolation (C1 smooth velocity through interior keys, zero overshoot).
function spline1(ts, vs, u) {
  const n = ts.length;
  if (u <= ts[0]) return vs[0];
  if (u >= ts[n - 1]) return vs[n - 1];
  let i = 0; while (i < n - 2 && u > ts[i + 1]) i++;
  const h = ts[i + 1] - ts[i], s = (u - ts[i]) / h;
  const d = (k) => (vs[k + 1] - vs[k]) / (ts[k + 1] - ts[k]);
  const m = (k) => {
    if (k === 0 || k === n - 1) return 0;
    const d0 = d(k - 1), d1 = d(k);
    return d0 * d1 <= 0 ? 0 : 2 / (1 / d0 + 1 / d1);
  };
  const m0 = m(i), m1 = m(i + 1), s2 = s * s, s3 = s2 * s;
  return (2 * s3 - 3 * s2 + 1) * vs[i] + (s3 - 2 * s2 + s) * h * m0 + (-2 * s3 + 3 * s2) * vs[i + 1] + (s3 - s2) * h * m1;
}
function kfSmooth(keys, u) {
  if (keys.length <= 2) return kf(keys, u);
  const ts = keys.map((k) => k[0]);
  if (typeof keys[0][1] === 'number') return spline1(ts, keys.map((k) => k[1]), u);
  return keys[0][1].map((_, j) => spline1(ts, keys.map((k) => k[1][j]), u));
}
// Camera path from [[t, eye, target, fov, opt?], ...]; opt may specify { focusPoint, focus, dof }.
export const path = (keys) => {
  const e = keys.map((k) => [k[0], k[1]]), tg = keys.map((k) => [k[0], k[2]]), f = keys.map((k) => [k[0], k[3] ?? 38]);
  const hasFp = keys.some((k) => k[4]?.focusPoint);
  const fp = hasFp ? keys.map((k) => [k[0], k[4]?.focusPoint || k[2]]) : null;
  const hasDof = keys.some((k) => k[4]?.dof !== undefined);
  const df = hasDof ? keys.map((k) => [k[0], k[4]?.dof ?? 4.5]) : null;
  return (u) => {
    const out = { eye: kfSmooth(e, u), target: kfSmooth(tg, u), fov: kfSmooth(f, u) };
    if (fp) out.focusPoint = kfSmooth(fp, u);
    if (df) out.dof = kfSmooth(df, u);
    return out;
  };
};
export const still = (eye, target, fov = 38) => () => ({ eye, target, fov });

export const MOODS = {
  warm: {},
  cold: { sunCol: [0.9, 1.1, 1.6], sky: [0.28, 0.36, 0.55], ground: [0.18, 0.2, 0.28], bg: [0.62, 0.68, 0.74] },
};

// A scene: root group over a bench, plus lighting. `act` fills in cam(u) and tick(u, seconds).
export function stage(mood = 'warm', benchOpts) {
  const root = new Node();
  root.add(bench(benchOpts));
  return { root, sun: [-0.4, 0.9, 0.55], bg: [0.92, 0.87, 0.77], ...MOODS[mood], tick() {}, cam: still([0, 0.6, 1.8], [0, 0.1, 0]) };
}

export const LAYOUT = { arm: [-0.62, 0, 0.05], bowl: [-0.38, 0, 0.38], plate: [-0.3, 0, 0.12], tower: [0.28, 0, -0.1], box: [0.72, 0, -0.1] };

// Arm, bowl and plate. set(u, mode): 'ok' places the bowl on the plate, 'drop' misses and drops it, 'empty' closes on air.
export function task(root, { at = [0, 0, 0] } = {}) {
  const off = (p) => [p[0] + at[0], p[1], p[2] + at[2]];
  const a = arm(), b = bowl(), p = plate();
  a.pos = off(LAYOUT.arm); p.pos = off(LAYOUT.plate); p.pos[1] = 0.004;
  const b0 = off(LAYOUT.bowl), pl = off(LAYOUT.plate), arm0 = off(LAYOUT.arm);
  const park = [arm0[0] + 0.17, 0.17, arm0[2] + 0.08];
  const api = { arm: a, bowl: b, plate: p };

  // Single pick-and-place half-cycle from `src` to `dst` (starts and ends smoothly at `park` via 2-link IK)
  const moveBowl = (v, src, dst, srcY, dstY, dropMode = false) => {
    const pick = [src[0], srcY + 0.014, src[2]], pickUp = [src[0], 0.145, src[2]];
    const tgt = [dst[0], dstY + 0.014, dst[2] + (dropMode ? 0.2 : 0)], placeUp = [tgt[0], 0.155, tgt[2]];
    const grip = kf([
      [0.00, park],
      [0.16, pickUp],
      [0.27, pick],
      [0.35, pick],
      [0.48, pickUp],
      [0.66, placeUp],
      [0.77, tgt],
      [0.85, tgt],
      [0.92, [tgt[0] - 0.05, 0.16, tgt[2] + 0.02]],
      [1.00, park],
    ], v);
    // Smooth continuous jaw squeeze (0.28..0.34) & release (0.79..0.85) so fingers physically clamp the bowl rim before lift
    const squeeze = smooth((v - 0.28) / 0.06);
    const release = smooth((v - 0.79) / 0.06);
    const gripAmt = squeeze * (1 - release);
    const held = v >= 0.34 && v < 0.80;
    a.reach(grip, gripAmt);
    b.rot = quat.id();
    if (v < 0.34) b.pos = [src[0], srcY, src[2]];
    else if (held) {
      b.pos = [grip[0], grip[1] - 0.014, grip[2]];
      // Subtle physical carry inertia tilt during horizontal transit
      const carry = Math.sin(((v - 0.34) / 0.46) * Math.PI);
      b.rot = quat.euler(carry * 0.03, 0, -carry * 0.045);
    } else if (dropMode) {
      const f = smooth((v - 0.80) / 0.14);
      b.pos = [tgt[0], lerp(dstY + 0.01, 0.02, f), tgt[2] + f * 0.06];
      b.rot = quat.euler(0.5 * f, 0, 0.7 * f);
    } else b.pos = [dst[0], dstY, dst[2]];
    if (b.ao) {
      const restY = v < 0.5 ? srcY : dstY;
      const liftFade = 1 - smooth((b.pos[1] - restY) / 0.028);
      b.ao.color = [1, 1, 1, liftFade];
    }
  };

  api.set = (u, mode = 'ok') => {
    if (mode === 'empty') {
      const e = [b0[0] - 0.13, 0.05, b0[2] + 0.02], hov = [e[0], 0.14, e[2]];
      a.reach(kf([[0, park], [0.3, hov], [0.5, e], [0.62, e], [0.8, hov], [1, park]], u), u < 0.5 || u > 0.62);
      b.pos = [b0[0], 0.016, b0[2]]; b.rot = quat.id(); return;
    }
    if (mode === 'loop') {
      // Continuous round-trip starting & ending at (park, bowl on plate):
      // first half returns bowl plate -> mat, second half places mat -> plate. Zero snaps!
      const cyc = ((u % 1) + 1) % 1;
      if (cyc < 0.5) moveBowl(cyc * 2, pl, b0, 0.024, 0.016, false);
      else moveBowl((cyc - 0.5) * 2, b0, pl, 0.016, 0.024, false);
      return;
    }
    moveBowl(u, b0, pl, 0.016, 0.024, mode === 'drop');
  };
  root.add(a, b, p);
  api.set(0);
  return api;
}

export function pencil(w, text, color = 'ink') { // pencil line with a handwritten value at its right end
  const g = new Node();
  g.add(box(w, 0.0025, 0.002, color), label(text, 0.024, { color: '#1c1a17' }).at(w / 2 + 0.06, 0, 0));
  return g;
}
export { C, Node, box, cyl, rod, setRod, label, sprite, textCanvas, smooth, lerp, quat };
