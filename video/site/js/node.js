import { m4 } from './math.js';

// Scene-graph node. `mesh` is a raw geometry object (the renderer uploads it lazily).
// `inst`, when set, is {data: Float32Array(20 per instance: model matrix + rgba), count}
// in world space and replaces the node's own transform.
export class Node {
  constructor(mesh = null, color = [1, 1, 1, 1]) {
    this.mesh = mesh; this.color = color;
    this.pos = [0, 0, 0]; this.rot = [0, 0, 0, 1]; this.scale = [1, 1, 1];
    this.kids = []; this.visible = true; this.shadow = true;
    this.tex = null; this.mode = 0; this.uv = [0, 0, 1, 1]; this.inst = null; this.mat = [0.8, 0, 0];
    this.local = m4.id(); this.world = m4.id();
  }
  add(...nodes) { this.kids.push(...nodes); return this; }
  at(x, y, z) { this.pos = [x, y, z]; return this; }
  size(x, y = x, z = x) { this.scale = [x, y, z]; return this; }
  update(parent) {
    m4.trs(this.pos, this.rot, this.scale, this.local);
    if (parent) m4.mul(parent, this.local, this.world); else this.world.set(this.local);
    for (const k of this.kids) k.update(this.world);
  }
  collect(out, ov = false) {
    if (!this.visible) return;
    const o = ov || !!this.overlay;
    if (this.mesh) { this._ov = o; out.push(this); }
    for (const k of this.kids) k.collect(out, o);
  }
}

// A growable batch of instances sharing one mesh; each instance has its own colour.
export class Batch extends Node {
  constructor(mesh, capacity) {
    super(mesh); this.cap = capacity;
    this.inst = { data: new Float32Array(capacity * 20), count: 0 };
    this._m = new Float32Array(16);
  }
  clear() { this.inst.count = 0; }
  push(pos, rot, scale, color) {
    const i = this.inst.count++, d = this.inst.data;
    m4.trs(pos, rot, scale, this._m); d.set(this._m, i * 20); d.set(color, i * 20 + 16);
    return i;
  }
}
