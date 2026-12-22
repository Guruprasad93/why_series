/**
 * check.mjs — parse every module without running it.
 *
 * A syntax slip otherwise shows up only as a blank page, so this runs in a
 * second and is worth doing before every reload:
 *     node --experimental-vm-modules tools/check.mjs
 */
import { readFile, readdir } from 'node:fs/promises';
import { join, dirname, relative } from 'node:path';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

const root = dirname(dirname(fileURLToPath(import.meta.url)));

async function* walk(dir) {
  for (const e of await readdir(dir, { withFileTypes: true })) {
    if (e.name === 'vendor' || e.name === 'node_modules' || e.name.startsWith('.')) continue;
    const p = join(dir, e.name);
    if (e.isDirectory()) yield* walk(p);
    else if (e.name.endsWith('.js') || e.name.endsWith('.mjs')) yield p;
  }
}

let bad = 0, n = 0;
for await (const file of walk(root)) {
  const src = await readFile(file, 'utf8');
  n++;
  try {
    new vm.SourceTextModule(src, { identifier: file });
  } catch (err) {
    bad++;
    console.error(`✗ ${relative(root, file)}\n  ${err.message}`);
  }
}
console.log(bad ? `${bad} of ${n} files failed to parse` : `✓ ${n} files parse`);
process.exit(bad ? 1 : 0);
