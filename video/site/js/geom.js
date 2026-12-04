// Procedural meshes as {pos, nrm, uv, idx} arrays.
function make() { return { pos: [], nrm: [], uv: [], idx: [] }; }
function quad(g, p0, p1, p2, p3, n, uv = [[0, 0], [1, 0], [1, 1], [0, 1]]) {
  const o = g.pos.length / 3;
  for (const [i, p] of [p0, p1, p2, p3].entries()) { g.pos.push(...p); g.nrm.push(...n); g.uv.push(...uv[i]); }
  g.idx.push(o, o + 1, o + 2, o, o + 2, o + 3);
}

// Box with chamfered edges: bevel `e` is a fraction of each axis, strip normals blend the two faces.
export function boxGeom(w, h, d, e = 0.02) {
  const g = make(), S = [w, h, d], k = 1 - 2 * e, H = 0.5 - e;
  const uvOf = (a, s, p) => { // texture coordinates per face, matching the sharp box
    const [x, y, z] = p.map((v) => v / k);
    return ({ 2: s > 0 ? [x + 0.5, y + 0.5] : [0.5 - x, y + 0.5], 0: s > 0 ? [0.5 - z, y + 0.5] : [z + 0.5, y + 0.5], 1: s > 0 ? [x + 0.5, 0.5 - z] : [x + 0.5, z + 0.5] })[a];
  };
  const pt = (a, sa, sb, sc) => { // corner of the inset face (a, sa); sb, sc pick the other two axes in order
    const o = [0, 1, 2].filter((i) => i !== a), p = [0, 0, 0];
    p[a] = 0.5 * sa; p[o[0]] = H * sb; p[o[1]] = H * sc;
    const n = [0, 0, 0]; n[a] = sa;
    return { p, n, uv: uvOf(a, sa, p) };
  };
  const emit = (vs, want) => {
    const [A, B, C] = vs.map((v) => v.p.map((q, i) => q * S[i])), cr = [(B[1] - A[1]) * (C[2] - A[2]) - (B[2] - A[2]) * (C[1] - A[1]), (B[2] - A[2]) * (C[0] - A[0]) - (B[0] - A[0]) * (C[2] - A[2]), (B[0] - A[0]) * (C[1] - A[1]) - (B[1] - A[1]) * (C[0] - A[0])];
    const flip = cr[0] * want[0] / S[0] + cr[1] * want[1] / S[1] + cr[2] * want[2] / S[2] < 0, o = g.pos.length / 3;
    for (const v of vs) { g.pos.push(v.p[0] * S[0], v.p[1] * S[1], v.p[2] * S[2]); const n = v.n, L = Math.hypot(n[0] / S[0], n[1] / S[1], n[2] / S[2]); g.nrm.push(n[0] / S[0] / L, n[1] / S[1] / L, n[2] / S[2] / L); g.uv.push(...v.uv); }
    const t = vs.length === 3 ? (flip ? [0, 2, 1] : [0, 1, 2]) : flip ? [0, 2, 1, 0, 3, 2] : [0, 1, 2, 0, 2, 3]; g.idx.push(...t.map((q) => o + q));
  };
  const sg = [-1, 1];
  for (const a of [0, 1, 2]) for (const sa of sg) emit([pt(a, sa, -1, -1), pt(a, sa, 1, -1), pt(a, sa, 1, 1), pt(a, sa, -1, 1)], pt(a, sa, 0, 0).n);
  for (const [a, b] of [[0, 1], [0, 2], [1, 2]]) for (const sa of sg) for (const sb of sg) {
    const c = 3 - a - b, edge = (face, sf, other, so, sc) => { const q = [0, 0, 0], n = [0, 0, 0]; q[face] = 0.5 * sf; q[other] = H * so; q[c] = H * sc; n[face] = sf; return { p: q, n, uv: uvOf(face, sf, q) }; };
    emit([edge(a, sa, b, sb, -1), edge(a, sa, b, sb, 1), edge(b, sb, a, sa, 1), edge(b, sb, a, sa, -1)], (() => { const n = [0, 0, 0]; n[a] = sa; n[b] = sb; return n; })());
  }
  for (const sx of sg) for (const sy of sg) for (const sz of sg) {
    const sgn = [sx, sy, sz], v = [0, 1, 2].map((f) => { const p = sgn.map((s) => s * H), n = [0, 0, 0]; p[f] = 0.5 * sgn[f]; n[f] = sgn[f]; return { p, n, uv: uvOf(f, sgn[f], p) }; });
    emit(v, sgn);
  }
  return g;
}

// Cylinder along y, radius r at the bottom and r2 at the top.
export function cylGeom(r, h, seg = 28, r2 = r) {
  const g = make(), slope = (r - r2) / h;
  for (let i = 0; i <= seg; i++) {
    const a = (i / seg) * Math.PI * 2, c = Math.cos(a), s = Math.sin(a), n = [c, slope, s], l = Math.hypot(...n);
    for (const [rr, y, v] of [[r, -h / 2, 0], [r2, h / 2, 1]]) { g.pos.push(c * rr, y, s * rr); g.nrm.push(n[0] / l, n[1] / l, n[2] / l); g.uv.push(i / seg, v); }
    if (i < seg) { const o = i * 2; g.idx.push(o, o + 2, o + 1, o + 1, o + 2, o + 3); }
  }
  for (const [rr, y, ny] of [[r, -h / 2, -1], [r2, h / 2, 1]]) {
    const o = g.pos.length / 3; g.pos.push(0, y, 0); g.nrm.push(0, ny, 0); g.uv.push(0.5, 0.5);
    for (let i = 0; i <= seg; i++) { const a = (i / seg) * Math.PI * 2; g.pos.push(Math.cos(a) * rr, y, Math.sin(a) * rr); g.nrm.push(0, ny, 0); g.uv.push(0.5 + Math.cos(a) / 2, 0.5 + Math.sin(a) / 2); }
    for (let i = 0; i < seg; i++) g.idx.push(...(ny > 0 ? [o, o + 2 + i, o + 1 + i] : [o, o + 1 + i, o + 2 + i]));
  }
  return g;
}

// Upright sheet w x h in the xy plane (facing +z), bent into a curl: `curl` radians over its height.
export function sheetGeom(w, h, curl = 0, rows = 24) {
  const g = make();
  for (let j = 0; j <= rows; j++) {
    const v = j / rows, a = curl * v, R = curl ? h / curl : 0;
    const y = curl ? R * Math.sin(a) : v * h, z = curl ? R * (1 - Math.cos(a)) : 0;
    const nz = Math.cos(a), ny = -Math.sin(a);
    for (const u of [0, 1]) { g.pos.push((u - 0.5) * w, y, z); g.nrm.push(0, ny, nz); g.uv.push(u, v); }
    if (j < rows) { const o = j * 2; g.idx.push(o, o + 1, o + 3, o, o + 3, o + 2); }
  }
  return g;
}

// Unit quad centred on the origin, facing +z.
export function planeGeom() {
  const g = make();
  quad(g, [-0.5, -0.5, 0], [0.5, -0.5, 0], [0.5, 0.5, 0], [-0.5, 0.5, 0], [0, 0, 1]);
  return g;
}

// Surface of revolution around Y from [[r, y], ...] profile (bottom to top), with smooth analytic normals.
export function latheGeom(pts, seg = 36) {
  const g = make(), n = pts.length;
  const nrm2 = pts.map(([r, y], i) => {
    const p0 = pts[Math.max(0, i - 1)], p1 = pts[Math.min(n - 1, i + 1)];
    const dr = p1[0] - p0[0], dy = p1[1] - p0[1];
    const l = Math.hypot(dr, dy) || 1;
    // Outward normal for bottom-to-top profile: (+dy, -dr)
    return [dy / l, -dr / l];
  });
  for (let j = 0; j < n; j++) {
    const [r, y] = pts[j], [nr, ny] = nrm2[j], v = j / (n - 1);
    for (let i = 0; i <= seg; i++) {
      const a = (i / seg) * Math.PI * 2, c = Math.cos(a), s = Math.sin(a);
      g.pos.push(c * r, y, s * r);
      g.nrm.push(c * nr, ny, s * nr);
      g.uv.push(i / seg, v);
    }
  }
  const stride = seg + 1;
  for (let j = 0; j < n - 1; j++) {
    for (let i = 0; i < seg; i++) {
      const a = j * stride + i, b = a + 1, c = a + stride, d = c + 1;
      g.idx.push(a, c, b, b, c, d);
    }
  }
  return g;
}

// Realistic two-piece telescoping pharmaceutical gelatin capsule along Y (total length `len`, body radius `r`, cap radius `r * 1.055`).
export function capsuleShellGeom(r, len, seg = 36, rings = 12) {
  const rCap = r * 1.055, half = len * 0.5;
  const yBot = -half + r, yTop = half - rCap;
  const pts = [];
  // Bottom hemisphere (body)
  for (let i = 0; i <= rings; i++) {
    const t = -Math.PI / 2 + (i / rings) * (Math.PI / 2);
    pts.push([Math.max(0.00001, Math.cos(t) * r), yBot + Math.sin(t) * r]);
  }
  // Body barrel up to telescoping cap seam
  const ySeam = -len * 0.04;
  pts.push([r, ySeam - r * 0.06]);
  // Crisp rounded bevel lip where the wider cap slips over the body
  pts.push([r * 1.015, ySeam]);
  pts.push([rCap * 0.992, ySeam + r * 0.04]);
  pts.push([rCap, ySeam + r * 0.12]);
  // Cap barrel up to top hemisphere
  pts.push([rCap, yTop]);
  // Top hemisphere (cap)
  for (let i = 1; i <= rings; i++) {
    const t = (i / rings) * (Math.PI / 2);
    pts.push([Math.max(0.00001, Math.cos(t) * rCap), yTop + Math.sin(t) * rCap]);
  }
  return latheGeom(pts, seg);
}

// Subtle internal double-wall gelatin overlap sleeve around the telescoping seam.
export function capsuleSeamBandGeom(r, len, seg = 32) {
  const rIn = r * 0.985, y0 = -len * 0.04, y1 = len * 0.085;
  return latheGeom([[rIn, y0], [rIn, (y0 + y1) * 0.5], [rIn, y1]], seg);
}

// Deterministic packed microbeads ("balls") merged into two color-varied meshes inside a capsule cavity.
export function capsuleBeadsGeom(r, len, seed = 1, seg = 10, rings = 7) {
  let s = seed | 0;
  const rnd = () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
  const rCav = r * 0.87, halfCyl = len * 0.5 - r * 1.02;
  const placed = [];
  // Deterministic 3D close-packing inside the capsule cavity (cylinder + hemispherical ends)
  const inside = (x, y, z, br) => {
    const yc = Math.max(-halfCyl, Math.min(halfCyl, y));
    const dy = y - yc;
    return Math.hypot(x, dy, z) + br <= rCav;
  };
  for (let attempt = 0; attempt < 5200 && placed.length < 118; attempt++) {
    const br = r * (0.14 + rnd() * 0.055);
    const y = (rnd() * 2 - 1) * (len * 0.5 - r * 0.28);
    const ang = rnd() * Math.PI * 2, rad = Math.sqrt(rnd()) * (rCav - br);
    const x = Math.cos(ang) * rad, z = Math.sin(ang) * rad;
    if (!inside(x, y, z, br)) continue;
    let ok = true;
    for (let i = 0; i < placed.length; i++) {
      const p = placed[i], minD = (br + p[3]) * 0.94;
      const dx = x - p[0], dy = y - p[1], dz = z - p[2];
      if (dx * dx + dy * dy + dz * dz < minD * minD) { ok = false; break; }
    }
    if (ok) placed.push([x, y, z, br, rnd() < 0.28 ? 1 : 0]);
  }
  const gs = [make(), make()];
  for (const [cx, cy, cz, br, grp] of placed) {
    const g = gs[grp], base = g.pos.length / 3;
    for (let j = 0; j <= rings; j++) {
      const phi = -Math.PI / 2 + (j / rings) * Math.PI, cp = Math.cos(phi), sp = Math.sin(phi);
      for (let i = 0; i <= seg; i++) {
        const th = (i / seg) * Math.PI * 2, ct = Math.cos(th), st = Math.sin(th);
        const nx = cp * ct, ny = sp, nz = cp * st;
        g.pos.push(cx + nx * br, cy + ny * br, cz + nz * br);
        g.nrm.push(nx, ny, nz);
        g.uv.push(i / seg, j / rings);
      }
    }
    const stride = seg + 1;
    for (let j = 0; j < rings; j++) {
      for (let i = 0; i < seg; i++) {
        const a = base + j * stride + i, b = a + 1, c = a + stride, d = c + 1;
        g.idx.push(a, c, b, b, c, d);
      }
    }
  }
  return gs;
}

// Smoothly beveled 2D profile [[z, y], ...] (CCW in Z-Y plane) extruded along X width `w` with chamfered side edges.
export function wedgeGeom(pts, w, bevel = 0.008) {
  const g = make(), n = pts.length, hw = w * 0.5, hi = hw - bevel;
  // Compute centroid for inward bevel shrink
  let cz = 0, cy = 0;
  for (const [z, y] of pts) { cz += z; cy += y; }
  cz /= n; cy /= n;
  const inset = pts.map(([z, y]) => {
    const dz = z - cz, dy = y - cy, l = Math.hypot(dz, dy) || 1;
    return [z - (dz / l) * bevel * 0.75, y - (dy / l) * bevel * 0.75];
  });
  const emitQuad = (p0, p1, p2, p3) => {
    const ux = p1[0] - p0[0], uy = p1[1] - p0[1], uz = p1[2] - p0[2];
    const vx = p2[0] - p0[0], vy = p2[1] - p0[1], vz = p2[2] - p0[2];
    let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const l = Math.hypot(nx, ny, nz) || 1; nx /= l; ny /= l; nz /= l;
    quad(g, p0, p1, p2, p3, [nx, ny, nz]);
  };
  // Main extruded perimeter wall (x from -hi to +hi) + left/right bevel skirts
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    const [z0, y0] = pts[i], [z1, y1] = pts[j];
    const [iz0, iy0] = inset[i], [iz1, iy1] = inset[j];
    emitQuad([-hi, y0, z0], [hi, y0, z0], [hi, y1, z1], [-hi, y1, z1]);
    emitQuad([hi, y0, z0], [hw, iy0, iz0], [hw, iy1, iz1], [hi, y1, z1]);
    emitQuad([-hw, iy0, iz0], [-hi, y0, z0], [-hi, y1, z1], [-hw, iy1, iz1]);
  }
  // Flat left (-hw) and right (+hw) side caps (fan from centroid)
  for (const [sx, nx] of [[hw, 1], [-hw, -1]]) {
    const o = g.pos.length / 3;
    g.pos.push(sx, cy, cz); g.nrm.push(nx, 0, 0); g.uv.push(0.5, 0.5);
    for (let i = 0; i < n; i++) {
      g.pos.push(sx, inset[i][1], inset[i][0]); g.nrm.push(nx, 0, 0); g.uv.push(0.5, 0.5);
    }
    for (let i = 0; i < n; i++) {
      const a = o + 1 + i, b = o + 1 + ((i + 1) % n);
      g.idx.push(...(nx > 0 ? [o, a, b] : [o, b, a]));
    }
  }
  return g;
}
