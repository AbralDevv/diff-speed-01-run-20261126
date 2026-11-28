// diff-speed-01-run-20261126 — v3 native lane. The harness runs `node /bot/main.ts` (node22). It reads every case from
// /input/cases.json and writes /output/answers.json: a JSON array of the answers, one per case and in the cases' order.
// Outside a container MAKEFUN_INPUT_DIR and MAKEFUN_OUTPUT_DIR stand in for /input and /output.
//
// The whole file goes through solve.js's runAll as one raw Buffer: the native module parses the cases, diffs each one
// alone (nothing cached from one case to the next), and hands back the answers bytes — no JSON.parse, no
// JSON.stringify, no per-case JS string. That is the speed win: v2 spent ~45 ms locally just parsing the 8.5 MB
// cases.json and ~28 ms stringifying the answers, before any diffing. If the native module is absent, runAll falls
// back to parse + run + stringify per case (same answers, slower).
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { setFlagsFromString } from 'node:v8';

// V8's incremental marking and TurboFan tier-up off, set before solve.js is imported so all of its work runs under
// Maglev without spending CPU on slow TurboFan recompilation of short-lived loops (the rules: the house baseline runs
// with --no-incremental-marking, and an entry may tune V8's flags the same way).
setFlagsFromString('--no-incremental-marking');
setFlagsFromString('--no-turbofan');

/** solve.js, imported by its URL (a .js module carries no types) and typed by its contract. */
const { runAll } = (await import(new URL('./solve.js', import.meta.url).href)) as { runAll: (buf: Buffer) => Buffer };

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const casesBuf = readFileSync(join(INPUT_DIR, 'cases.json'));
const answersBuf = runAll(casesBuf);
writeFileSync(join(OUTPUT_DIR, 'answers.json'), answersBuf);
