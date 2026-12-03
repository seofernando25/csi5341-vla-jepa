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
