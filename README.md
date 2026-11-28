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
