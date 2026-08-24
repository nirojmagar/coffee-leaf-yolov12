import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');

// The service worker is served raw from public/ and cannot import from src/,
// so the shell-cache name is necessarily duplicated. If the two drift, the
// page precaches into a name the SW's activate cleanup then deletes, silently
// breaking first-visit-then-offline. This test is the only thing that catches it.
describe('shell cache name', () => {
  it('is identical in public/sw.js and src/main.js', () => {
    const sw = readFileSync(join(root, 'public/sw.js'), 'utf8');
    const main = readFileSync(join(root, 'src/main.js'), 'utf8');

    const prefix = sw.match(/SHELL_PREFIX\s*=\s*'([^']+)'/)?.[1];
    const version = sw.match(/CACHE\s*=\s*`\$\{SHELL_PREFIX\}([^`]+)`/)?.[1];
    expect(prefix, 'SHELL_PREFIX not found in public/sw.js').toBeTruthy();
    expect(version, 'CACHE version suffix not found in public/sw.js').toBeTruthy();

    const swName = `${prefix}${version}`;
    const mainName = main.match(/SHELL_CACHE\s*=\s*'([^']+)'/)?.[1];
    expect(mainName, 'SHELL_CACHE not found in src/main.js').toBeTruthy();
    expect(mainName).toBe(swName);
  });
});
