// Plays the beats: audio drives a smooth display-rate clock; each beat is split into acts by share.
import { Renderer } from './gl.js';
import { A } from './scenes_a.js';
import { B } from './scenes_b.js';
import { Cc } from './scenes_c.js';

const SCENES = { ...A, ...B, ...Cc };

// Exact critically-damped spring step (framerate-independent, zero overshoot).
function spring(x, v, tgt, w, dt) {
  const e = Math.exp(-w * dt), d0 = x - tgt, c2 = v + w * d0;
  return [tgt + (d0 + c2 * dt) * e, (v - w * c2 * dt) * e];
}
function stabilize(st, raw, dt, snap) {
  if (snap || !st) return { eye: [...raw.eye], target: [...raw.target], fov: raw.fov ?? 38, ve: [0, 0, 0], vt: [0, 0, 0], vf: 0, settled: true };
  let err = 0;
  const eye = [0, 0, 0], ve = [0, 0, 0], target = [0, 0, 0], vt = [0, 0, 0];
  for (let i = 0; i < 3; i++) {
    [eye[i], ve[i]] = spring(st.eye[i], st.ve[i], raw.eye[i], 7.5, dt);
    [target[i], vt[i]] = spring(st.target[i], st.vt[i], raw.target[i], 9.5, dt);
    err = Math.max(err, Math.abs(eye[i] - raw.eye[i]), Math.abs(ve[i]), Math.abs(target[i] - raw.target[i]), Math.abs(vt[i]));
  }
  const [fov, vf] = spring(st.fov, st.vf, raw.fov ?? 38, 7.5, dt);
  err = Math.max(err, Math.abs(fov - (raw.fov ?? 38)), Math.abs(vf));
  return { eye, target, fov, ve, vt, vf, settled: err < 1e-4 };
}

export class Player extends EventTarget {
  constructor(canvas, timeline) {
    super();
    this.r = new Renderer(canvas); this.tl = timeline; this.beat = 0; this.gentle = false; this.speed = 1; this.volume = 1; this.muted = false; this.paused = true; this.started = false;
    this.cache = new Map(); this.audio = timeline.map((b) => Object.assign(new Audio(b.audio), { preload: 'auto' }));
    this.pauseAt = null; this.lastFrame = -1; this.act = null; this.cur = null;
    this.audio.forEach((a, i) => {
      a.addEventListener('ended', () => this.beat === i && this.go(i + 1));
      a.addEventListener('loadedmetadata', () => this._applyAudio(a));
      a.addEventListener('play', () => this._applyAudio(a));
    });
    requestAnimationFrame(this.loop.bind(this));
  }
  get b() { return this.tl[this.beat]; }
  get t() { return this.audio[this.beat].currentTime; }
  get total() { return this.tl.at(-1).start + this.tl.at(-1).duration; }
  get global() { return this.b.start + this.t; }
  sentenceIndex(t = this.t) { const s = this.b.sentences; let k = -1; s.forEach((x, i) => { if (t >= x.t - 0.05) k = i; }); return k; }
  _applyAudio(a) {
    const silent = this.muted || this.volume <= 0;
    a.muted = silent;
    a.volume = silent ? 0 : this.volume;
    a.playbackRate = this.speed;
  }
  setVolume(vol, muted = false) {
    const v = Number.isFinite(vol) ? Math.min(1, Math.max(0, vol)) : 1;
    this.volume = v; this.muted = Boolean(muted);
    this.audio.forEach((a) => this._applyAudio(a));
  }
  play() { this.started = true; this.paused = false; this.pauseAt = null; const a = this.audio[this.beat]; this._applyAudio(a); a.play(); this.emit(); }
  pause() { this.paused = true; this.audio[this.beat].pause(); this.emit(); }
  toggle() { this.paused ? this.play() : this.pause(); }
  go(i, t = 0) {
    this.audio.forEach((a) => a.pause());
    if (i >= this.tl.length) { this.beat = this.tl.length - 1; this.paused = true; this.audio[this.beat].currentTime = this.b.duration; this.emit('end'); return; }
    this.beat = Math.max(0, i); const a = this.audio[this.beat]; a.currentTime = t; this._applyAudio(a); this.pauseAt = null;
    if (this.started && !this.paused) a.play(); this.emit(); this.dip();
  }
  seek(g) { const i = this.tl.findIndex((b) => g < b.start + b.duration); this.go(i < 0 ? this.tl.length - 1 : i, g - this.tl[Math.max(i, 0)].start); }
  next() { // advance to the next speech segment
    const s = this.b.sentences, k = this.sentenceIndex(); this.started = true;
    if (k + 1 < s.length && s[k + 1].t < this.b.duration - 0.3) { const a = this.audio[this.beat]; a.currentTime = s[k + 1].t - 0.05; this._applyAudio(a); this.paused ? this.play() : (this.pauseAt = null); a.play(); }
    else this.go(this.beat + 1, 0), this.paused && this.play();
    this.paused = false; this.emit();
  }
  prev() { const s = this.b.sentences, k = this.sentenceIndex(); if (k > 0 && this.t - s[k].t < 1.2) this.audio[this.beat].currentTime = s[k - 1].t - 0.05; else if (k > 0) this.audio[this.beat].currentTime = s[k].t - 0.05; else this.go(this.beat - 1, 0); this.emit(); }
  setSpeed(v) { this.speed = v; this.audio.forEach((a) => (a.playbackRate = v)); this.emit(); }
  emit(type = 'state') { this.dispatchEvent(new Event(type)); }
  dip() { this.dispatchEvent(new Event('dip')); }
  actAt(t) { // pick act builder and local progress
    const specs = SCENES[this.b.beat], u = Math.min(0.9999, t / this.b.duration); let acc = 0;
    for (let i = 0; i < specs.length; i++) { const [sh, fn] = specs[i]; if (u < acc + sh || i === specs.length - 1) return { key: this.b.beat + ':' + i, fn, u: Math.min(1, (u - acc) / sh) }; acc += sh; }
  }
  loop(now) {
    requestAnimationFrame(this.loop.bind(this));
    const a = this.audio[this.beat], t = a.currentTime;
    if (!this.paused && this.gentle) { const s = this.b.sentences, k = this.sentenceIndex(); if (k >= 0 && t >= s[k].e + 0.15 && k < s.length - 1 && this.pauseAt !== k) { this.pauseAt = k; a.pause(); this.waiting = true; this.emit(); } }
    // Smooth monotonic display-rate clock; gently locks to audio without audio-buffer sawtooth judder.
    const still = this.paused || this.waiting;
    this.r.still = still;
    const dt = Math.min(0.05, Math.max(0, (now - (this.lastMs ?? now)) / 1000));
    this.lastMs = now;
    const jumped = this.ts === undefined || Math.abs(this.ts - t) > 0.35 || this.tsBeat !== this.beat;
    const scrubbed = still && this.ts !== undefined && Math.abs(this.ts - t) > 1e-4;
    if (still || jumped) {
      this.ts = t;
    } else {
      const drift = t - this.ts;
      const corr = Math.abs(drift) > 0.08 ? drift * Math.min(1, dt * 2.5) : 0;
      this.ts = Math.max(this.ts, this.ts + dt * this.speed + corr);
    }
    this.tsBeat = this.beat;
    const ts = Math.max(0, Math.min(this.b.duration, this.ts));
    const { key, fn, u } = this.actAt(ts);
    const snap = jumped || scrubbed || this.camKey !== key;
    const sig = `${this.beat}:${key}:${ts.toFixed(4)}:${this.r.canvas.clientWidth}x${this.r.canvas.clientHeight}`;
    if (still && !snap && this.camS?.settled && this.lastSig === sig && this.cache.has(key)) return;
    if (!this.cache.has(key)) { try { this.cache.set(key, fn()); } catch (e) { console.error(key, e); this.cache.set(key, null); } }
    const sc = this.cache.get(key); if (!sc) return;
    const rawCam = sc.cam(u), camFn = (uu) => sc.cam(uu);
    this.camS = stabilize(this.camS, rawCam, dt, snap);
    this.camKey = key;
    const cam = { ...rawCam, eye: this.camS.eye, target: this.camS.target, fov: this.camS.fov };
    try { sc.tick(u, ts, camFn); this.r.render(sc, cam); this.lastSig = sig; } catch (e) { console.error(key, e); }
    this.cur = { key, u };
  }
  resume() { this.waiting = false; this.pauseAt = this.pauseAt; const a = this.audio[this.beat]; this._applyAudio(a); a.play(); this.emit(); }
}
