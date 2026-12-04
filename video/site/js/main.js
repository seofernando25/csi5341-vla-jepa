import { Player } from './player.js';
import { loadAssets } from './glb.js';
await Promise.all([document.fonts.ready, loadAssets(['arm_base','arm_joint','arm_hand','bowl','plate','spool','monitor','pliers','studio_wall'])]);

const $ = (id) => document.getElementById(id), tl = await (await fetch('data/timeline.json')).json(), p = new Player($('gl'), tl);
const fmt = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
const q = new URLSearchParams(location.search); let idle, hintT;
const hint = (m) => { $('hint').textContent = m; $('hint').classList.add('on'); clearTimeout(hintT); hintT = setTimeout(() => $('hint').classList.remove('on'), 2600); };
$('ticks').innerHTML = tl.map((b) => `<i style="left:${(b.start / p.total) * 100}%"></i>`).join('');

function caption() {
  if (p.qa || (!p.started && p.global < 0.05)) return $('capText').replaceChildren();
  const k = p.sentenceIndex(), s = p.b.sentences[k]; if (!s || !s.words?.length) return $('capText').replaceChildren();
  const t = p.t, words = s.words;
  // Split long sentences into compact single-line chunks (<= 6 words, <= 42 chars)
  const chunks = [];
  let cur = [], chars = 0;
  for (let i = 0; i < words.length; i++) {
    const w = words[i], len = w.w.length + (cur.length ? 1 : 0);
    if (cur.length && (cur.length >= 6 || chars + len > 42)) { chunks.push(cur); cur = []; chars = 0; }
    cur.push(w); chars += w.w.length + 1;
  }
  if (cur.length) chunks.push(cur);
  // Pick active chunk containing the current word
  let ci = 0;
  for (let i = 0; i < chunks.length; i++) {
    if (t >= chunks[i][0].t - 0.06) ci = i;
  }
  const chunk = chunks[ci];
  let activeIdx = -1;
  for (let i = 0; i < chunk.length; i++) {
    if (t >= chunk[i].t - 0.05) activeIdx = i;
  }
  $('capText').innerHTML = chunk.map((w, i) => {
    if (i === activeIdx) return `<span class="cw-now">${w.w}</span>`;
    if (i < activeIdx) return `<span class="cw-past">${w.w}</span>`;
    return `<span class="cw-next">${w.w}</span>`;
  }).join(' ');
}
function ui() {
  $('fill').style.width = `${(p.global / p.total) * 100}%`; $('time').textContent = `${fmt(p.global)} / ${fmt(p.total)}`; $('title').textContent = p.qa ? 'Q&A Camera Tour' : `${p.b.beat}. ${p.b.title}`;
  $('play').textContent = p.paused ? '▶' : '❚❚'; $('gentle').textContent = `gentle: ${p.gentle ? 'on' : 'off'}`; $('spd').textContent = `${p.speed}×`;
  $('titleCard').classList.toggle('on', p.global < 4.8);
  const ec = $('endCard'); if (ec) { ec.classList.toggle('on', p.qa || p.global > p.total - 7.5); ec.classList.toggle('qa', !!p.qa); }
  if (p.waiting) $('hint').textContent = 'Enter to continue', $('hint').classList.add('on'); else if (!$('hint').dataset.keep) { /* auto-hides */ }
}
(function tick() { caption(); ui(); requestAnimationFrame(tick); })();
p.addEventListener('state', () => { if (!p.waiting) $('hint').classList.remove('on'); });

const begin = () => p.play();
const adv = () => { if (!p.started) return begin(); if (p.waiting) { p.waiting = false; p.audio[p.beat].play(); p.emit(); return; } p.next(); hint('next segment'); };
$('play').onclick = () => (p.started ? p.toggle() : begin());
$('next').onclick = adv; $('prev').onclick = () => p.prev();
$('gentle').onclick = () => { p.gentle = !p.gentle; hint(p.gentle ? 'gentle mode: pauses after each segment' : 'continuous'); p.emit(); };
$('cc').onclick = () => $('cap').classList.toggle('off'); $('fs').onclick = () => (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen());
$('spd').onclick = () => p.setSpeed({ 1: 1.25, 1.25: 0.85, 0.85: 1 }[p.speed] ?? 1);
$('bar').onclick = (e) => p.seek((e.offsetX / $('bar').clientWidth) * p.total);
const storeGet = (k) => { try { const v = localStorage.getItem(k); if (v !== null) return v; } catch {} try { return sessionStorage.getItem(k); } catch {} return null; };
const storeSet = (k, v) => { try { localStorage.setItem(k, v); } catch {} try { sessionStorage.setItem(k, v); } catch {} };
const rawVol = storeGet('vla-vol');
let vol = rawVol === null || rawVol === '' ? 1 : Number(rawVol);
if (!Number.isFinite(vol)) vol = 1;
vol = Math.min(1, Math.max(0, vol));
let muted = storeGet('vla-mute') === '1';
const ICO_ON = '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.5 8.5a5 5 0 0 1 0 7"/><path d="M19 5a10 10 0 0 1 0 14"/></svg>';
const ICO_OFF = '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><line x1="23" y1="9" x2="17" y2="15"/><line x1="17" y1="9" x2="23" y2="15"/></svg>';
const applyVol = () => {
  const silent = muted || vol <= 0;
  p.setVolume(vol, muted);
  $('mute').innerHTML = silent ? ICO_OFF : ICO_ON;
  $('mute').setAttribute('aria-pressed', String(silent));
  const shown = String(silent ? 0 : vol);
  if ($('vol').value !== shown) $('vol').value = shown;
  storeSet('vla-vol', String(vol));
  storeSet('vla-mute', muted ? '1' : '0');
};
$('mute').onclick = () => { const wasMuted = muted || vol <= 0; muted = !wasMuted; if (!muted && vol <= 0) vol = 0.8; applyVol(); hint(muted ? 'muted (M)' : 'sound on'); };
const onVol = (e) => { const v = Number(e.target.value); if (!Number.isFinite(v)) return; vol = Math.min(1, Math.max(0, v)); muted = vol <= 0; applyVol(); };
$('vol').addEventListener('input', onVol);
$('vol').addEventListener('change', (e) => { onVol(e); e.target.blur(); });
applyVol();
document.querySelectorAll('#row button').forEach((b) => b.addEventListener('click', () => b.blur()));
addEventListener('keydown', (e) => {
  const k = e.key, kl = k.toLowerCase(); if (e.target.closest?.('button,input')) e.target.blur(); if (k === ' ' || k === 'Enter') e.preventDefault(); if (k === 'Enter') adv(); else if (k === ' ') { e.preventDefault(); p.started ? p.toggle() : begin(); } else if (k === 'ArrowRight') p.seek(Math.min(p.total - 0.1, p.global + 5)); else if (k === 'ArrowLeft') p.seek(Math.max(0, p.global - 5));
  else if (k === 'ArrowDown') p.next(); else if (k === 'ArrowUp') p.prev(); else if (kl === 'g') $('gentle').click(); else if (kl === 'c') $('cc').click(); else if (kl === 'm') $('mute').click(); else if (kl === 'f') $('fs').click(); else if (kl === 'q') { p.qa ? p.seek(0) : p.startQA(); hint(p.qa ? 'Q&A camera tour (Q)' : 'back to start'); }
});
addEventListener('mousemove', () => { document.body.classList.add('ui'); clearTimeout(idle); idle = setTimeout(() => document.body.classList.remove('ui'), 2500); });
document.body.classList.add('ui'); idle = setTimeout(() => document.body.classList.remove('ui'), 4000);

// Live sync through the server relay: ?present broadcasts this player's position, ?follow tracks the presenter.
if (q.has('present')) { const send = () => fetch('/__sync', { method: 'POST', body: JSON.stringify({ g: p.global, paused: p.paused, gentle: p.gentle }) }).catch(() => {}); setInterval(send, 1000); p.addEventListener('state', send); }
if (q.has('follow')) { new EventSource('/__sync').onmessage = (m) => { const d = JSON.parse(m.data); if (!p.started) return; if (Math.abs(d.g - p.global) > 1.2) p.seek(d.g); p.gentle = d.gentle; if (d.paused !== p.paused) p.toggle(); }; }
if (q.has('debug')) window.p = p;
window.__p = p;
// Dev hot reload (tools/dev.mjs or /?dev=1) stores the position before reloading; restore it immediately.
const dev = sessionStorage.getItem('vla-dev');
if (dev) { sessionStorage.removeItem('vla-dev'); const d = JSON.parse(dev); p.gentle = d.gentle; p.started = true; p.seek(d.g); if (!d.paused) p.audio[p.beat].play().then(() => { p.paused = false; p.emit(); }).catch(() => hint('press Space to resume')); else p.emit(); }
