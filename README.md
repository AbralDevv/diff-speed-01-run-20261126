# Diff two texts faster — diff-speed-01-run-20261126

[![make.fun](https://make.fun/badge/diff-speed-01-run-20261126.svg)](https://make.fun/competitions/diff-speed-01-run-20261126)
[![rank](https://make.fun/badge/diff-speed-01-run-20261126/AbralDevv/diff-speed-01-run-20261126/rank.svg)](https://make.fun/competitions/diff-speed-01-run-20261126)
[![reward](https://make.fun/badge/diff-speed-01-run-20261126/AbralDevv/diff-speed-01-run-20261126/reward.svg)](https://make.fun/competitions/diff-speed-01-run-20261126)

A faster drop-in for makefun-diff 1.0.0, entered in
[Diff two texts faster, 27 November 2026](https://make.fun/competitions/diff-speed-01-run-20261126)
on make.fun. `solve.js` returns exactly makefun-diff 1.0.0's patch for
every input — same edit script, same tie-break (deletion wins when a
deletion and an insertion reach the same point), same patch bytes —
but runs it on interned line ids with a typed-array Myers search: the
common prefix and suffix are trimmed on the strings first, every diagonal
row of the trace lives in adaptive flat `Uint16Array` / `Int32Array` slabs
(compressed `j` space, no per-diagonal allocation and no `fill(-1)`), and
the backtrace writes the patch's change blocks straight into a single
`Int32Array`, so it is several times faster on CPU time than the house
baseline.
`main.ts` is the harness driver: it reads `/input/cases.json`, answers
each case alone with `run()`, and writes `/output/answers.json`.

## v3 — pure-JS lane (this branch)

v2 plus three cold-start optimizations, same exact answers (3,018 fuzz
cases byte-identical to the house baseline):

- Reusable module-level scratch typed arrays (intern tables, Myers slabs),
  grown as needed and overwritten per case instead of re-allocated: ~1 MB
  less allocation per case, less GC.
- `formatPatch` builds the patch as one rope-appended string instead of an
  array of per-line strings joined at the end.
- Cheaper line hash (length + first / middle / last code units only).

Local full-driver CPU (median of 3, this VM): v3-js 376 ms vs v2 398 ms
vs baseline 1,777 ms — a modest ~5% over v2. The big leap is the native
N-API lane on branch `v3-wasm` (263 ms).
