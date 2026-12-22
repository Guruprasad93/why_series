/**
 * build-standalone.mjs — bundle the film into one self-contained HTML file.
 *
 *     node tools/build-standalone.mjs
 *     → dist/transformers-as-dynamical-systems.html
 *
 * The modular source needs an http:// origin, because browsers refuse ES
 * modules over file://. This inlines everything — three.js, every module,
 * the stylesheet — into a single document that opens by double-clicking,
 * which is what you want when handing the file to an editor.
 *
 * Uses esbuild, fetched on demand by npx. Everything else here is stdlib.
 */

import { readFile, writeFile, mkdir, rm } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';

const run = promisify(execFile);
const root = dirname(dirname(fileURLToPath(import.meta.url)));
const dist = join(root, 'dist');
const tmp = join(dist, '.bundle.js');

const esc = (s) => s.replace(/<\/script>/gi, '<\\/script>');

async function main() {
  await mkdir(dist, { recursive: true });

  console.log('bundling js…');
  await run('npx', [
    '--yes', 'esbuild@0.24.0',
    join(root, 'js/main.js'),
    '--bundle', '--format=esm', '--target=es2022',
    '--legal-comments=inline',
    `--outfile=${tmp}`,
  ], { cwd: root });

  const [html, css, js] = await Promise.all([
    readFile(join(root, 'index.html'), 'utf8'),
    readFile(join(root, 'css/stage.css'), 'utf8'),
    readFile(tmp, 'utf8'),
  ]);

  const out = html
    .replace(
      /<link rel="stylesheet" href="css\/stage\.css">/,
      `<style>\n${css}\n  </style>`,
    )
    .replace(
      /<script type="module" src="js\/main\.js"><\/script>/,
      `<script type="module">\n${esc(js)}\n  </script>`,
    );

  const file = join(dist, 'transformers-as-dynamical-systems.html');
  await writeFile(file, out, 'utf8');
  await rm(tmp, { force: true });
  console.log(`→ ${file}  (${(out.length / 1048576).toFixed(2)} MB)`);
}

main().catch((e) => { console.error(e.stderr || e.message); process.exit(1); });
