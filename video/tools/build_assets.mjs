// Builds site/assets/*.glb from site/forma/*.fp with the vendored Forma CLI.
//   node tools/build_assets.mjs [name ...]     (no names: build everything)
import { spawnSync } from 'node:child_process';
import { readdirSync, readFileSync, mkdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const cli = join(root, 'vendor/forma-3d/bin/forma.mjs');
const src = join(root, 'site/forma'), out = join(root, 'site/assets');
mkdirSync(out, { recursive: true });

export function build(names = []) {
  const files = readdirSync(src).filter((f) => f.endsWith('.fp') && (!names.length || names.includes(f.slice(0, -3))));
  let bad = 0;
  for (const f of files) {
    const name = f.slice(0, -3);
    const r = spawnSync('node', [cli, 'eval', '--strict', '--scene', '--out', join(out, `${name}.glb`)], { input: readFileSync(join(src, f)), encoding: 'utf8' });
    const head = (r.stdout || '').split('\n').filter((l) => /^OK|^ERR|WARN|error/i.test(l)).join(' | ');
    if (r.status !== 0 || /ERR/.test(r.stdout + r.stderr)) { bad++; console.error(`✗ ${name}\n${r.stdout}${r.stderr}`); } else console.log(`✓ ${name}  ${head.slice(0, 110)}`);
  }
  return bad;
}
if (process.argv[1] === fileURLToPath(import.meta.url)) process.exit(build(process.argv.slice(2)) ? 1 : 0);
