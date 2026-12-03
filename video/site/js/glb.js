// Minimal GLB reader for Forma exports: flat nodes, one primitive each, baked transforms.
import { Node } from './node.js';

const reg = new Map();
const COMP = { 5120: Int8Array, 5121: Uint8Array, 5122: Int16Array, 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array };
const NCOMP = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 };

export function parseGLB(buf) {
  const dv = new DataView(buf);
  if (dv.getUint32(0, true) !== 0x46546c67) throw new Error('not a GLB');
  let off = 12, json = null, bin = null;
  while (off < dv.byteLength) {
    const len = dv.getUint32(off, true), type = dv.getUint32(off + 4, true), start = off + 8;
    if (type === 0x4e4f534a) json = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, start, len)));
    else if (type === 0x004e4942) bin = buf.slice(start, start + len);
    off = start + len;
  }
  const read = (i) => {
    const a = json.accessors[i], v = json.bufferViews[a.bufferView], T = COMP[a.componentType], n = NCOMP[a.type];
    return new T(bin, (v.byteOffset || 0) + (a.byteOffset || 0), a.count * n);
  };
  const parts = [];
  for (const node of json.nodes) {
    if (node.mesh === undefined) continue;
    const prim = json.meshes[node.mesh].primitives[0], at = prim.attributes, m = json.materials?.[prim.material]?.pbrMetallicRoughness || {};
    const pos = read(at.POSITION), nrm = at.NORMAL !== undefined ? read(at.NORMAL) : new Float32Array(pos.length);
    parts.push({
      name: node.name || '', mesh: { pos, nrm, uv: at.TEXCOORD_0 !== undefined ? read(at.TEXCOORD_0) : new Float32Array((pos.length / 3) * 2), idx: read(prim.indices) },
      color: m.baseColorFactor || [0.8, 0.8, 0.8, 1], rough: m.roughnessFactor ?? 0.6, metal: m.metallicFactor ?? 0,
    });
  }
  return parts;
}

export async function loadAssets(names, base = './assets/') {
  await Promise.all(names.map(async (n) => { reg.set(n, parseGLB(await (await fetch(`${base}${n}.glb?v=${Date.now() % 1e7}`)).arrayBuffer())); }));
}

// A fresh Node group for the asset; meshes are shared. `tint` maps part-name prefix -> rgba override.
export function asset(name, tint = {}) {
  const parts = reg.get(name);
  if (!parts) throw new Error(`asset ${name} not loaded`);
  const g = new Node(); g.parts = {};
  for (const p of parts) {
    const hit = Object.keys(tint).find((k) => p.name.startsWith(k)), n = new Node(p.mesh, hit ? tint[hit] : p.color);
    n.mat = [p.rough, p.metal, 0]; n.name = p.name; g.add(n); g.parts[p.name] = n;
  }
  return g;
}

export const assetParts = (name) => reg.get(name) || [];
export const loaded = () => [...reg.keys()];
