// Dev server with hot reload:  node tools/dev.mjs [port]
// Serves site/, rebuilds Forma assets on .fp change, and pushes changes over SSE.
// .glb changes reload assets in place (timeline untouched); js/css/html reload the page and restore the position.
import { createServer } from 'node:http';
import { readFileSync, existsSync, statSync, watch } from 'node:fs';
import { join, extname, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from './build_assets.mjs';
import { sync } from './sync.mjs';

const root = join(fileURLToPath(new URL('.', import.meta.url)), '../site'), port = +process.argv[2] || 8765;
const types = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.glb': 'model/gltf-binary', '.m4a': 'audio/mp4', '.png': 'image/png', '.svg': 'image/svg+xml' };
const clients = new Set(), send = (kind, file) => clients.forEach((c) => c.write(`data: ${JSON.stringify({ kind, file })}\n\n`));
const DEV = `<script type="module">
const es = new EventSource('/__dev'), P = () => window.__p;
es.onmessage = async (m) => { const { kind, file } = JSON.parse(m.data), p = P(); console.log('[dev]', kind, file);
  if (kind === 'asset' && p) { const g = await import('/js/glb.js'); await g.loadAssets(g.loaded(), './assets/'); p.cache.clear(); return; }
  if (p) sessionStorage.setItem('vla-dev', JSON.stringify({ g: p.global, paused: p.paused, gentle: p.gentle }));
  location.reload(); };
</script>`;

createServer((req, res) => {
  const url = new URL(req.url, 'http://x'), path = decodeURIComponent(url.pathname);
  if (path === '/__sync') return sync(req, res);
  if (path === '/__dev') { res.writeHead(200, { 'content-type': 'text/event-stream', 'cache-control': 'no-store' }); res.write(': hi\n\n'); clients.add(res); req.on('close', () => clients.delete(res)); return; }
  let f = normalize(join(root, path === '/' ? 'index.html' : path));
  if (!f.startsWith(root) || !existsSync(f) || statSync(f).isDirectory()) { res.writeHead(404).end('404'); return; }
  let body = readFileSync(f);
  if (f.endsWith('index.html')) body = Buffer.from(body.toString().replace('</body>', `${DEV}</body>`));
  res.writeHead(200, { 'content-type': types[extname(f)] || 'application/octet-stream', 'cache-control': 'no-store', 'accept-ranges': 'bytes' });
  res.end(body);
}).listen(port, () => console.log(`dev: http://localhost:${port}/`));

let timer; const pending = new Map();
const fire = (kind, file) => { pending.set(file, kind); clearTimeout(timer); timer = setTimeout(() => {
  const forma = [...pending].filter(([, k]) => k === 'forma').map(([f]) => f.replace(/\.fp$/, ''));
  if (forma.length) { build(forma); send('asset', forma.join(',')); }
  const rest = [...pending].map(([f, k]) => [f, k]).filter(([, k]) => k !== 'forma'); if (rest.length) send(rest.some(([, k]) => k === 'page') ? 'page' : 'asset', rest.map(([f]) => f).join(','));
  pending.clear(); }, 120); };
for (const [dir, kind] of [['js', 'page'], ['forma', 'forma'], ['assets', 'asset'], ['.', 'page'], ['data', 'page']]) {
  watch(join(root, dir), { recursive: false }, (_, name) => { if (!name) return; if (dir === '.' && !/\.(html|css)$/.test(name)) return; if (dir === 'forma' && !name.endsWith('.fp')) return; if (dir === 'assets' && !name.endsWith('.glb')) return; fire(kind, name); });
}
