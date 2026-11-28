// diff-speed v3 — native N-API lane (exact makefun-diff 1.0.0 drop-in).
//
// The diff itself lives in diff.c (C, no dependencies beyond libc), compiled
// to diff.node (N-API, ABI-stable across Node 22/24) and shipped in this
// repository — everything this entry runs is in its repository. solve.js is
// only a loader: it hands the native module the work and falls back to the
// pure-JS v2 implementation (solve-js.cjs, loaded lazily) if the native
// module cannot load or declines an input.
//
// Two entry points, both exact:
//   run(input)      — the competition contract: run({old, new}) -> patch
//                     string, byte-identical to makefun-diff 1.0.0. The
//                     native runOne declines (returns null) inputs it cannot
//                     represent exactly (lone surrogates in the JSON text);
//                     those go to the JS fallback, which is always correct.
//   runAll(buf)     — the fast whole-file path main.ts uses: the native
//                     module parses /input/cases.json, diffs every case
//                     alone (nothing is cached from one case to the next),
//                     and returns the /output/answers.json bytes. No
//                     JSON.parse, no JSON.stringify, no per-case JS string
//                     allocation: that is the whole speed win over v2, whose
//                     run() alone was already 254 ms locally. If the native
//                     module is absent or declines, runAll falls back to
//                     parse + run + stringify per case.
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);

let native = null;
try {
  native = require('./diff.node');
} catch {
  native = null;
}

let jsFallback = null;
function jsRun(input) {
  if (!jsFallback) jsFallback = require('./solve-js.cjs');
  return jsFallback.run(input);
}

// Lone surrogates cannot round-trip through N-API's UTF-8 conversion (they
// become U+FFFD), so any input containing one goes to the JS fallback, which
// compares code units exactly like makefun-diff does.
const LONE_SURROGATE = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/;

export function run(input) {
  if (native && input && typeof input.old === 'string' && typeof input.new === 'string'
      && !LONE_SURROGATE.test(input.old) && !LONE_SURROGATE.test(input.new)) {
    const out = native.runOne(input.old, input.new);
    if (typeof out === 'string') return out;
  }
  return jsRun(input);
}

export function runAll(buf) {
  if (native) {
    try {
      const out = native.runAll(buf);
      if (Buffer.isBuffer(out)) return out;
    } catch {
      // fall through to the JS path below
    }
  }
  const cases = JSON.parse(buf.toString('utf8'));
  const answers = new Array(cases.length);
  for (let i = 0; i < cases.length; i++) answers[i] = run(cases[i].input);
  return Buffer.from(JSON.stringify(answers), 'utf8');
}
