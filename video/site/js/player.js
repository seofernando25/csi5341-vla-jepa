// Plays the 10-beat film + 2-minute calm Q&A camera tour inside ONE unified zero-cut 3D world (`world.js`).
import { Renderer } from './gl.js';
import { buildWorld } from './world.js';

// Exact critically-damped spring step (framerate-independent, zero overshoot).
function spring(x, v, tgt, w, dt) {
  const e = Math.exp(-w * dt), d0 = x - tgt, c2 = v + w * d0;
  return [tgt + (d0 + c2 * dt) * e, (v - w * c2 * dt) * e];
}
function stabilize(st, raw, dt, snap, wEye = 7.5, wTgt = 9.5) {
  if (snap || !st) return { eye: [...raw.eye], target: [...raw.target], fov: raw.fov ?? 38, focusPoint: raw.focusPoint, dof: raw.dof, ve: [0, 0, 0], vt: [0, 0, 0], vf: 0, settled: true };
  let err = 0;
  const eye = [0, 0, 0], ve = [0, 0, 0], target = [0, 0, 0], vt = [0, 0, 0];
  for (let i = 0; i < 3; i++) {
    [eye[i], ve[i]] = spring(st.eye[i], st.ve[i], raw.eye[i], wEye, dt);
    [target[i], vt[i]] = spring(st.target[i], st.vt[i], raw.target[i], wTgt, dt);
    err = Math.max(err, Math.abs(eye[i] - raw.eye[i]), Math.abs(ve[i]), Math.abs(target[i] - raw.target[i]), Math.abs(vt[i]));
  }
  const [fov, vf] = spring(st.fov, st.vf, raw.fov ?? 38, wEye, dt);
  err = Math.max(err, Math.abs(fov - (raw.fov ?? 38)), Math.abs(vf));
  return { eye, target, fov, focusPoint: raw.focusPoint, dof: raw.dof, ve, vt, vf, settled: err < 1e-4 };
}

export class Player extends EventTarget {
  constructor(canvas, timeline) {
    super();
    this.r = new Renderer(canvas); this.tl = timeline; this.beat = 0; this.autoStop = 'off'; this.speed = 1; this.volume = 1; this.muted = true; this.paused = true; this.started = false;
    this.waiting = false; this.waitReason = null; this._prevT = null; this._lastStopKey = null;
    this.world = buildWorld();
    this.r.warmup(this.world);
    this.qaDuration = this.world.qaDuration || 120.0;
    this.audio = timeline.map((b) => Object.assign(new Audio(b.audio), { preload: 'auto' }));
    this.cur = null; this._manualJump = true; this.qa = false; this.qaTime = 0;
    this.audio.forEach((a, i) => {
      // Natural beat-to-beat handoff: pause cleanly at beat end when autoStop is enabled, otherwise glide straight on.
      a.addEventListener('ended', () => {
        if (this.beat !== i) return;
        if (this.autoStop !== 'off') {
          this.waiting = true;
          this.waitReason = 'beat';
          this.emit();
          return;
        }
        this.go(i + 1, 0, true);
      });
      a.addEventListener('loadedmetadata', () => this._applyAudio(a));
      a.addEventListener('play', () => this._applyAudio(a));
    });
    requestAnimationFrame(this.loop.bind(this));
  }
  get gentle() { return this.autoStop !== 'off'; }
  set gentle(v) {
    if (v === 'off' || v === 'beat' || v === 'cue') this.autoStop = v;
    else this.autoStop = v ? 'beat' : 'off';
  }
  setAutoStop(mode) {
    const next = (mode === 'beat' || mode === 'cue') ? mode : 'off';
    if (this.autoStop === next) return;
    this.autoStop = next;
    if (next === 'off' && this.waiting) { this.resume(); return; }
    this.emit();
  }
  beatStops(beatIdx = this.beat) {
    const b = this.tl[beatIdx];
    if (!b || !b.sentences) return [];
    const stops = [];
    for (let i = 1; i < b.sentences.length; i++) {
      const stopT = Math.min(b.sentences[i - 1].e, b.sentences[i].t);
      if (Number.isFinite(stopT) && stopT > 0.4 && stopT < b.duration - 0.4) {
        if (!stops.length || stopT - stops[stops.length - 1] > 0.4) stops.push(stopT);
      }
    }
    return stops;
  }
  get b() { return this.tl[this.beat]; }
  get t() { return this.audio[this.beat].currentTime; }
  get audioTotal() { return this.tl.at(-1).start + this.tl.at(-1).duration; }
  get total() { return this.audioTotal + this.qaDuration; }
  get global() { return this.qa ? this.audioTotal + (this.qaTime % this.qaDuration) : this.b.start + this.t; }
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
  startQA(offset = 0, snap = false) {
    this.audio.forEach((a) => a.pause());
    this.beat = this.tl.length - 1;
    this.started = true; this.paused = false; this.waiting = false; this.waitReason = null; this._prevT = null; this._lastStopKey = null;
    this.qa = true; this.qaTime = Math.max(0, offset);
    if (snap) this._manualJump = true;
    this.emit();
  }
  play() {
    if (this.waiting) return this.resume();
    this.started = true; this.paused = false; this.waiting = false; this.waitReason = null;
    if (!this.qa) { const a = this.audio[this.beat]; this._applyAudio(a); a.play(); }
    this.emit();
  }
  pause() { this.paused = true; this.waiting = false; this.waitReason = null; if (!this.qa) this.audio[this.beat].pause(); this.emit(); }
  toggle() {
    if (this.waiting) return this.resume();
    this.paused ? this.play() : this.pause();
  }
  go(i, t = 0, autoAdvance = false) {
    this.audio.forEach((a) => a.pause());
    this.waiting = false; this.waitReason = null; this._prevT = null; this._lastStopKey = null;
    if (i >= this.tl.length) {
      this.beat = this.tl.length - 1;
      this.audio[this.beat].currentTime = this.b.duration;
      this.qa = true; this.qaTime = Math.max(0, t);
      this.paused = false;
      if (!autoAdvance) this._manualJump = true;
      this.emit('end'); this.emit();
      return;
    }
    this.qa = false; this.beat = Math.max(0, i); const a = this.audio[this.beat]; a.currentTime = t; this._applyAudio(a);
    if (!autoAdvance) this._manualJump = true;
    if (this.started && !this.paused) a.play(); this.emit();
  }
  seek(g) {
    const clamped = Math.max(0, Math.min(this.total - 0.05, g));
    if (clamped >= this.audioTotal) {
      this.audio.forEach((a) => a.pause());
      this.beat = this.tl.length - 1;
      this.qa = true; this.qaTime = clamped - this.audioTotal;
      this.waiting = false; this.waitReason = null; this._prevT = null; this._lastStopKey = null;
      this._manualJump = true;
      this.emit();
      return;
    }
    const i = this.tl.findIndex((b) => clamped < b.start + b.duration);
    this.go(i < 0 ? this.tl.length - 1 : i, clamped - this.tl[Math.max(i, 0)].start, false);
  }
  next() {
    if (this.qa) { this.qaTime = (this.qaTime + 15) % this.qaDuration; this._manualJump = true; this.emit(); return; }
    if (this.waiting) return this.resume();
    const s = this.b.sentences, k = this.sentenceIndex(); this.started = true;
    this.waiting = false; this.waitReason = null; this._prevT = null; this._lastStopKey = null;
    if (k + 1 < s.length && s[k + 1].t < this.b.duration - 0.3) { const a = this.audio[this.beat]; a.currentTime = s[k + 1].t - 0.05; this._applyAudio(a); this._manualJump = true; this.paused = false; a.play(); }
    else { this.paused = false; this.go(this.beat + 1, 0, false); }
    this.emit();
  }
  prev() {
    if (this.qa) {
      if (this.qaTime > 5) { this.qaTime = Math.max(0, this.qaTime - 15); this._manualJump = true; this.emit(); }
      else this.go(this.tl.length - 1, 0, false);
      return;
    }
    this.waiting = false; this.waitReason = null; this._prevT = null; this._lastStopKey = null;
    const s = this.b.sentences, k = this.sentenceIndex(); if (k > 0 && this.t - s[k].t < 1.2) { this.audio[this.beat].currentTime = s[k - 1].t - 0.05; this._manualJump = true; } else if (k > 0) { this.audio[this.beat].currentTime = s[k].t - 0.05; this._manualJump = true; } else this.go(this.beat - 1, 0, false); this.emit();
  }
  setSpeed(v) { this.speed = v; this.audio.forEach((a) => (a.playbackRate = v)); this.emit(); }
  emit(type = 'state') { this.dispatchEvent(new Event(type)); }
  loop(now) {
    requestAnimationFrame(this.loop.bind(this));
    const dt = Math.min(0.05, Math.max(0, (now - (this.lastMs ?? now)) / 1000));
    this.lastMs = now;
    if (this.qa) {
      const still = this.paused;
      this.r.still = still;
      if (!still) this.qaTime += dt * this.speed;
      const snap = this._manualJump;
      this._manualJump = false;
      const q = (this.qaTime / this.qaDuration) % 1;
      const sc = this.world;
      const rawCam = sc.qaCam(q), camFn = (qq) => sc.qaCam(qq);
      // Soft reflective camera spring during Q&A walk
      this.camS = stabilize(this.camS, rawCam, dt, snap, 4.2, 5.2);
      const cam = { ...rawCam, eye: this.camS.eye, target: this.camS.target, fov: this.camS.fov, dof: 6.2 };
      try { sc.qaTick(q, this.qaTime, camFn); this.r.render(sc, cam); } catch (e) { console.error('qa', e); }
      return;
    }
    const a = this.audio[this.beat];
    let t = a.currentTime;
    const beatChanged = this.tsBeat !== undefined && this.tsBeat !== this.beat;
    if (beatChanged) { this._prevT = null; this._lastStopKey = null; }
    if (!this.paused && !this.waiting && this.autoStop === 'cue') {
      const prevT = this._prevT ?? t;
      const stops = this.beatStops(this.beat);
      for (const st of stops) {
        const key = `${this.beat}:${st.toFixed(2)}`;
        if (this._lastStopKey !== key && prevT < st && t >= st - 0.02) {
          this._lastStopKey = key;
          a.pause();
          a.currentTime = st;
          t = st;
          this.ts = st;
          this.waiting = true;
          this.waitReason = 'cue';
          this.emit();
          break;
        }
      }
    }
    this._prevT = t;
    const still = this.paused || this.waiting;
    this.r.still = still;
    const jumped = this.ts === undefined || this._manualJump || (!beatChanged && Math.abs(this.ts - t) > 0.35);
    const scrubbed = still && this.ts !== undefined && Math.abs(this.ts - t) > 1e-4;
    if (still || jumped || beatChanged) {
      this.ts = t;
    } else {
      const drift = t - this.ts;
      const corr = Math.abs(drift) > 0.08 ? drift * Math.min(1, dt * 2.5) : 0;
      this.ts = Math.max(this.ts, this.ts + dt * this.speed + corr);
    }
    this.tsBeat = this.beat;
    const snap = jumped || scrubbed;
    this._manualJump = false;

    const ts = Math.max(0, Math.min(this.b.duration, this.ts));
    const u = Math.min(0.9999, ts / Math.max(0.01, this.b.duration));
    const g = this.beat + u; // continuous global beat progress in [0, 10]
    const globalSec = this.b.start + ts;

    const sig = `${g.toFixed(5)}:${this.r.canvas.clientWidth}x${this.r.canvas.clientHeight}`;
    if (still && !snap && this.camS?.settled && this.lastSig === sig) return;

    const sc = this.world;
    const rawCam = sc.cam(g), camFn = (gg) => sc.cam(gg);
    this.camS = stabilize(this.camS, rawCam, dt, snap);
    const cam = { ...rawCam, eye: this.camS.eye, target: this.camS.target, fov: this.camS.fov };
    try { sc.tick(g, globalSec, camFn); this.r.render(sc, cam); this.lastSig = sig; } catch (e) { console.error('world', e); }
    this.cur = { key: `${this.b.beat}:0`, u, g };
  }
  resume() {
    const reason = this.waitReason;
    this.waiting = false; this.waitReason = null; this.paused = false; this.started = true;
    if (reason === 'beat') {
      // Glide seamlessly into the next beat (or Q&A after beat 10) without snapping the camera.
      this.go(this.beat + 1, 0, true);
      return;
    }
    if (!this.qa) { const a = this.audio[this.beat]; this._applyAudio(a); a.play(); }
    this.emit();
  }
}
