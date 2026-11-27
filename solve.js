// diff-speed-01-run-20261126 — a faster drop-in for makefun-diff 1.0.0.
//
// Same answer as makefun-diff 1.0.0 on every input, faster on CPU time.
// Algorithm (exact, no heuristics): common prefix, then common suffix,
// then Myers's greedy search over line ids with make.fun's tie-break
// (deletion wins when deletion and insertion reach the same point),
// following every run of equal lines as far as it goes, then the
// makefun-diff patch format, byte for byte.
//
// Speed comes from three things, all of them exact:
//   1. Interning: every distinct line becomes a small integer once per
//      run() call (one Map, local to the call, never cached between
//      cases). The hot Myers loop then compares integers, not strings.
//   2. Typed-array Myers: V is an Int32Array per d, with one snapshot
//      per d kept for reconstruction. No object is allocated per
//      diagonal or per d, unlike the baseline's linked path objects.
//   3. Prefix/suffix trimming on ids before the search, so the search
//      only covers the lines that can actually change.
//
// No caching between cases, no sleep, no async, no I/O, no randomness:
// run() is pure and deterministic.

const KEEP = 0;
const DELETE = 1;
const INSERT = 2;
const CONTEXT = 3;
const FORMAT = 'makefun-diff/1';

/** A text's lines, each with its "\n" (the last one without, when the text does not end in one). */
function tokenize(text) {
  const parts = text.split('\n');
  const lines = [];
  const last = parts.length - 1;
  for (let i = 0; i < last; i++) lines.push(`${parts[i]}\n`);
  if (parts[last] !== '') lines.push(parts[last]);
  return lines;
}

/** The furthest old-line count reached from (x, y) by following equal lines. */
function snake(a, b, x, y, n, m) {
  while (x < n && y < m && a[x] === b[y]) {
    x++;
    y++;
  }
  return x;
}

/**
 * The runs of the edit script of a into b (both Int32Array of line ids):
 * [{ kind, count }], in order. This is makefun-diff's editRuns, with the
 * same tie-break and the same edge rules, re-expressed on integers:
 * for d = 0, 1, 2, ... and each diagonal k = x - y from -d to d in steps
 * of 2, the furthest point on k is one old line past the (d-1)-point on
 * k-1 (deletion) or one new line past the (d-1)-point on k+1 (insertion),
 * whichever reaches further into the old text, deletion on a tie; a move
 * past either text's end is no candidate; no edge diagonal is pruned.
 * The first path to reach both ends is the script.
 */
function editRuns(a, b) {
  const n = a.length;
  const m = b.length;
  if (n === 0 && m === 0) return [];
  if (n === 0) return [{ kind: INSERT, count: m }];
  if (m === 0) return [{ kind: DELETE, count: n }];

  // snaps[d] is an Int32Array of length 2*d+1: snaps[d][k+d] is the
  // furthest old-line count reached on diagonal k after d edits and
  // its snake, or -1 when diagonal k is unreachable at d.
  const snaps = [];
  const v0 = new Int32Array(1);
  v0[0] = snake(a, b, 0, 0, n, m);
  snaps[0] = v0;
  if (v0[0] === n && v0[0] === m) return [{ kind: KEEP, count: n }];

  let finalD = -1;
  let finalK = 0;
  outer: for (let d = 1; d <= n + m; d++) {
    const cur = new Int32Array(2 * d + 1);
    cur.fill(-1);
    const prev = snaps[d - 1];
    const prevLen = prev.length;
    for (let k = -d; k <= d; k += 2) {
      // Candidates from the (d-1) points on k-1 (deletion) and k+1 (insertion).
      let candDel = -1;
      let candIns = -1;
      const iDel = k + d - 2; // index of k-1 in prev
      if (iDel >= 0 && iDel < prevLen) {
        const xDel = prev[iDel];
        if (xDel >= 0 && xDel < n) candDel = xDel + 1;
      }
      const iIns = k + d; // index of k+1 in prev
      if (iIns >= 0 && iIns < prevLen) {
        const xIns = prev[iIns];
        if (xIns >= 0) {
          const yIns = xIns - (k + 1);
          if (yIns >= 0 && yIns < m) candIns = xIns;
        }
      }
      if (candDel < 0 && candIns < 0) continue;
      // Deletion wins the tie: candDel >= candIns is exactly
      // byDeletion >= byInsertion in the baseline (both are the
      // pre-snake old-line count; deletion's is one past its source).
      let x = candDel >= candIns ? candDel : candIns;
      const y = x - k;
      x = snake(a, b, x, y, n, m);
      cur[k + d] = x;
      if (x === n && x - k === m) {
        finalD = d;
        finalK = k;
        snaps[d] = cur;
        break outer;
      }
    }
    snaps[d] = cur;
  }
  if (finalD < 0) throw new Error('makefun-diff: the search ended without reaching both ends');

  // Reconstruct backwards from (finalD, finalK): at each d, recompute
  // the move the forward pass chose (same rule, same snapshots), take
  // the snake that followed it as KEEP, then the one edit line.
  const segs = [];
  let d = finalD;
  let k = finalK;
  let x = n;
  while (d > 0) {
    const prev = snaps[d - 1];
    const prevLen = prev.length;
    let candDel = -1;
    let candIns = -1;
    const iDel = k + d - 2;
    if (iDel >= 0 && iDel < prevLen) {
      const xDel = prev[iDel];
      if (xDel >= 0 && xDel < n) candDel = xDel + 1;
    }
    const iIns = k + d;
    if (iIns >= 0 && iIns < prevLen) {
      const xIns = prev[iIns];
      if (xIns >= 0) {
        const yIns = xIns - (k + 1);
        if (yIns >= 0 && yIns < m) candIns = xIns;
      }
    }
    const byDeletion = candDel >= candIns;
    const xPre = byDeletion ? candDel : candIns;
    const yPre = xPre - k;
    const snakeLen = x - xPre;
    if (snakeLen > 0) segs.push({ kind: KEEP, count: snakeLen });
    segs.push({ kind: byDeletion ? DELETE : INSERT, count: 1 });
    if (byDeletion) {
      k = k - 1;
      x = xPre - 1;
    } else {
      k = k + 1;
      x = xPre;
    }
    // y follows from x and k; it is xPre - 1 on insertion, yPre on deletion.
    d--;
  }
  const firstSnake = snaps[0][0];
  if (firstSnake > 0) segs.push({ kind: KEEP, count: firstSnake });

  segs.reverse();
  const runs = [];
  for (const s of segs) {
    const last = runs[runs.length - 1];
    if (last !== undefined && last.kind === s.kind) last.count += s.count;
    else runs.push({ kind: s.kind, count: s.count });
  }
  return runs;
}

/** A line as the patch writes it: its op, the line, a newline, and "%" on a line of its own when it had none. */
function written(op, line) {
  return line.endsWith('\n') ? `${op}${line}` : `${op}${line}\n%\n`;
}

/** makefun-diff 1.0.0's answer for one case's input, faster. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const a = tokenize(input.old);
  const b = tokenize(input.new);
  const n = a.length;
  const m = b.length;

  // Intern both texts with one Map local to this call: equal lines get
  // equal ids, different lines different ids, so id equality is line
  // equality (newline, or its absence, included in the line string).
  const ids = new Map();
  let nextId = 0;
  const aId = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    let id = ids.get(a[i]);
    if (id === undefined) {
      id = nextId++;
      ids.set(a[i], id);
    }
    aId[i] = id;
  }
  const bId = new Int32Array(m);
  for (let i = 0; i < m; i++) {
    let id = ids.get(b[i]);
    if (id === undefined) {
      id = nextId++;
      ids.set(b[i], id);
    }
    bId[i] = id;
  }

  // The common prefix, then the common suffix of what is left (on ids).
  let prefix = 0;
  while (prefix < n && prefix < m && aId[prefix] === bId[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && aId[n - 1 - suffix] === bId[m - 1 - suffix]) suffix++;

  const runs = [];
  if (prefix > 0) runs.push({ kind: KEEP, count: prefix });
  runs.push(...editRuns(aId.subarray(prefix, n - suffix), bId.subarray(prefix, m - suffix)));
  if (suffix > 0) runs.push({ kind: KEEP, count: suffix });

  // The change runs: each a stretch of deletions and insertions between two kept lines, at old line o and new line p.
  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (const r of runs) {
    if (r.kind === KEEP) {
      o += r.count;
      p += r.count;
      continue;
    }
    let c = changes[changes.length - 1];
    if (c === undefined || c.o + c.dels !== o || c.p + c.ins !== p) {
      c = { o, p, dels: 0, ins: 0 };
      changes.push(c);
    }
    if (r.kind === DELETE) {
      c.dels += r.count;
      o += r.count;
      deleted += r.count;
    } else {
      c.ins += r.count;
      p += r.count;
      inserted += r.count;
    }
  }

  // The hunks: change runs at most 2 * CONTEXT kept lines apart share one.
  const hunks = [];
  for (const c of changes) {
    const h = hunks[hunks.length - 1];
    const prev = h !== undefined ? h[h.length - 1] : undefined;
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 2 * CONTEXT) h.push(c);
    else hunks.push([c]);
  }
  const out = [`${FORMAT} old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  for (const h of hunks) {
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = Math.max(0, first.o - CONTEXT);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(CONTEXT, n - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (const c of h) {
      for (; at < c.o; at++) out.push(written('=', a[at]));
      for (let i = 0; i < c.dels; i++) out.push(written('-', a[c.o + i]));
      for (let i = 0; i < c.ins; i++) out.push(written('+', b[c.p + i]));
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) out.push(written('=', a[at]));
  }
  return out.join('');
}
