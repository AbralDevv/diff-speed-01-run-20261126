# Diff two texts faster — diff-speed-01-run-20261126

[![make.fun](https://make.fun/badge/diff-speed-01-run-20261126.svg)](https://make.fun/competitions/diff-speed-01-run-20261126)
[![rank](https://make.fun/badge/diff-speed-01-run-20261126/AbralDevv/diff-speed-01-run-20261126/rank.svg)](https://make.fun/competitions/diff-speed-01-run-20261126)
[![reward](https://make.fun/badge/diff-speed-01-run-20261126/AbralDevv/diff-speed-01-run-20261126/reward.svg)](https://make.fun/competitions/diff-speed-01-run-20261126)

A faster drop-in for makefun-diff 1.0.0, entered in
[Diff two texts faster, 27 November 2026](https://make.fun/competitions/diff-speed-01-run-20261126)
on make.fun. `solve.js` returns exactly makefun-diff 1.0.0's patch for
every input — same edit script, same tie-break (deletion wins when a
deletion and an insertion reach the same point), same patch bytes.

## v5 — SIMD Myers/escape/CRC32C, compressed trace, faster JSON parse (this branch)

Same exact makefun-diff 1.0.0 algorithm and byte-identical output as v4,
~30% faster in-process `runAll` locally (22.6 ms steady / 28.1 ms cold
vs 31.8 ms steady / 40.6 ms cold in v4; C bench: parse 4.5 ms vs 8.3–8.5 ms,
`run_all` 15.9–16.0 ms vs 20.9–22.1 ms; driver-level `node main.ts`
trimmed mean 208.5 ms vs 227.1 ms for v4). What changed:

- **AVX2 Myers + compressed trace rows.** `myers_forward_avx2` and
  `h_guided_beam_ub_avx2` (CPUID + XCR0-gated `target("avx2")`, scalar
  fallback byte-identical) vectorize 8x int32 max-select (`vpmaxsd` +
  unsigned-min bounds checks) while keeping the rare snake loop scalar.
  Each trace row packs only its trimmed `[jMin..jMax]` window instead of
  triangular `d*(d+1)/2`, shrinking V-trace memory ~12x (6.9 MB → 0.66 MB)
  and cutting ~1,500 cold page faults.
- **CPUID-gated SSE4.2 CRC32C + lockstep interning.** `intern_lines_sse42`
  (`target("sse4.2")`, scalar fallback) uses 3-lane hardware `crc32` over
  the same sampled lanes, pre-sizes ID arrays to `na + nb` (zero reallocs),
  and predicts sequential lockstep matches on the `new` side (~85–90% hit
  rate, verified byte-for-byte via `memcmp`).
- **Direct-store AVX2 JSON parser.** `j_text_string_avx2` writes loaded
  32-byte YMM vectors straight to the bump arena (removing per-line
  `memcpy`), keeps cursors in local registers, adds `\r\n` and consecutive
  escape fast paths, and pre-sizes `LineRef` tables — cutting parse from
  ~8.3 ms to ~4.5 ms.
- **Direct Change backtrace, deferred Fenwick scores, AVX2 JSON escape.**
  `myers_backtrace_changes` emits full-coordinate `Change` runs directly
  without intermediate `kind/oa/ob` or `fk/fa/fb` arrays; `format_patch`
  uses fast integer emission and tight reserve sizing; `compute_side_score`
  uses a single `posOther` table and exact deferred Fenwick updates;
  `json_escape_into_avx2` scans/stores 32 bytes/iter into a pre-sized
  output buffer handed to Node via `napi_create_external_buffer` (with
  fallback to `napi_create_buffer_copy`).

All SIMD instructions remain strictly confined to CPUID-gated `target(...)`
functions (verified via `objdump -d`, 0 leaked instructions); shipped
`diff.node` stays baseline x86-64 with the same GLIBC symbol ceiling as v4.
Verified: 4/4 practice cases byte-identical to `expected.json`, 3,038
`run()` + 203 `runAll` + 38 edge fuzz cases (0 failures on both SIMD and
forced-scalar builds), `makefun grade-local --driver process` 4/4 with
L1 regrade reproduced byte for byte, and `makefun check` 0 failed.

## v4 — native N-API lane, faster parse + diff

Same exact algorithm and output as v3, ~25% faster `runAll` locally
(31–32 ms vs 40–45 ms in-process on the practice set). What changed:

- **Fused parse + tokenize.** The JSON reader unescapes each case's
  `old`/`new` straight into one bump arena (capacity = input length,
  no per-string realloc) and records the line table as the bytes are
  emitted — every `\n` escape closes a line — so the separate tokenize
  pass over the unescaped text is gone.
- **AVX2 scan for the JSON strings** (32 bytes per iteration, one pass
  for both `\\` and `"`), with a `\n`-escape fast path; a memchr scanner
  is the fallback. The AVX2 code lives in one function marked
  `target("avx2")` and runs only after a CPUID + XCR0 check, so the
  shipped `.node` stays baseline x86-64 (all vector instructions are
  confined to that function; GLIBC versions required: ≤ 2.4).
- **Direct-pointer format + escape.** `format_patch` and
  `json_escape_into` write through a raw cursor into a pre-reserved
  buffer instead of a `buf_put` call per byte-run.
- **Segmented Myers forward loop.** The per-row j-window is split into
  an insertion-only first cell, a deletion-only last cell, and a middle
  loop where only the data checks remain (cmov-friendly selects, deletion
  still wins ties). Same cells, same trace, same output.

Verified: 4/4 practice cases byte-identical to the reference, 3,038
random/edge fuzz cases + 203 `runAll` cases byte-identical to the house
baseline (0 failures), and `makefun grade-local --driver process`
passes 4/4 with 0 failed checks and an L1 regrade reproduced byte for
byte. Local driver CPU is statistically indistinguishable from a
do-nothing null control (net ≈ 0 ms; v3 was +38 ms).

## v3 — native N-API lane

The diff is implemented in C (`diff.c`, no dependencies beyond libc),
compiled to a Node-API addon (`diff.node`, ABI-stable across Node 22/24/26)
and shipped in this repository. `solve.js` is only a loader: it hands the
native module the work and falls back to the pure-JS v2 implementation
(`solve-js.cjs`, loaded lazily) if the native module cannot load or declines
an input (e.g. lone surrogates, which cannot round-trip through N-API's
UTF-8 conversion).

`main.ts` sends the whole `/input/cases.json` through `solve.js`'s `runAll`
as one raw Buffer: the native module parses the cases, diffs each one alone
(nothing cached from one case to the next), and returns the
`/output/answers.json` bytes — no `JSON.parse`, no `JSON.stringify`, no
per-case JS string allocation. That is the speed win: v2 spent ~45 ms locally
just parsing the 8.5 MB practice cases and ~28 ms stringifying the answers.

Algorithm (exact, no heuristics): common prefix, then common suffix, then
exact unmatched-line reduction, then greedy Myers over interned line ids
with an admissible-bound A* prune (sliding-beam upper bound, Fenwick
unique-anchor lower bound, U-diamond window, boundary trimming) — the same
pruning v2 proved exact — then the makefun-diff patch format, byte for byte.

Verified: 4/4 practice cases byte-identical to the reference, 3,038
random/edge fuzz cases byte-identical to the house baseline, and
`makefun grade-local` passes 4/4 with 0 failed checks.

## v2 — pure-JS lane (branch `v3-js`)

The same pruning in pure JavaScript (`solve.js` on the `v3-js` branch):
string-level prefix/suffix trim, open-addressing interned line ids, flat
slabs of compressed diagonal rows, and a backtrace that writes the patch's
change blocks straight into a single `Int32Array`.
