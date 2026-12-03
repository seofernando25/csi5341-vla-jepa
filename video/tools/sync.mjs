// Presenter sync relay: the presenter POSTs {g, paused, gentle} to /__sync; followers hold an SSE stream on it.
const clients = new Set(); let last = null;
export function sync(req, res) {
  if (req.method === 'POST') {
    let b = ''; req.on('data', (d) => { b += d; if (b.length > 2000) req.destroy(); });
    req.on('end', () => { try { last = JSON.stringify({ ...JSON.parse(b), at: Date.now() }); clients.forEach((c) => c.write(`data: ${last}\n\n`)); res.writeHead(204).end(); } catch { res.writeHead(400).end(); } });
    return true;
  }
  res.writeHead(200, { 'content-type': 'text/event-stream', 'cache-control': 'no-store', 'x-accel-buffering': 'no' });
  res.write(last ? `data: ${last}\n\n` : ': waiting\n\n'); clients.add(res);
  const ping = setInterval(() => res.write(': ping\n\n'), 15000); req.on('close', () => { clearInterval(ping); clients.delete(res); });
  return true;
}
