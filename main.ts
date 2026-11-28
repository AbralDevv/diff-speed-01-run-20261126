// diff-speed-01-run-20261126 — a faster drop-in for makefun-diff 1.0.0. The harness runs `node /bot/main.ts` (node22). It reads every case from /input/cases.json (a JSON
// array of {id, input}), answers each one alone with run() from solve.js, and writes /output/answers.json: a JSON
// array of the answers, one per case and in the cases' order. solve.js is this entry's own typed-array Myers
// implementation (string-level trim, interned line ids, flat slabs of compressed diagonal rows); it returns
// makefun-diff 1.0.0's answer for every input.
// Outside a container MAKEFUN_INPUT_DIR and MAKEFUN_OUTPUT_DIR stand in for /input and /output.

import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { setFlagsFromString } from 'node:v8';

// V8's incremental marking and TurboFan tier-up off, set before solve.js is imported so all of its work runs under
// Maglev without spending CPU on slow TurboFan recompilation of short-lived loops (the rules: the house baseline runs
// with --no-incremental-marking, and an entry may tune V8's flags the same way).
setFlagsFromString('--no-incremental-marking');
setFlagsFromString('--no-turbofan');

/** solve.js, imported by its URL (a .js module carries no types) and typed by its contract. */
const { run } = (await import(new URL('./solve.js', import.meta.url).href)) as { run: (input: unknown) => unknown };

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const cases = JSON.parse(readFileSync(join(INPUT_DIR, 'cases.json'), 'utf8')) as ({ id: string; input: unknown } | null)[];
const answers: unknown[] = [];
// One case at a time, and its input is dropped as soon as it is answered, so a
// later case's GC never has to walk a text that is already done with.
for (let i = 0; i < cases.length; i++) {
  const c = cases[i]!;
  cases[i] = null;
  answers.push(run(c.input));
}
writeFileSync(join(OUTPUT_DIR, 'answers.json'), JSON.stringify(answers));
