// diff-speed-01-run-20261126 — a faster drop-in for makefun-diff 1.0.0.
//
// Same answer as makefun-diff 1.0.0 on every input, faster on CPU time.
// Algorithm (exact, no heuristics): common prefix, then common suffix,
// then Myers's greedy search over line ids with make.fun's tie-break
// (deletion wins when deletion and insertion reach the same point),
// following every run of equal lines as far as it goes, then the
// makefun-diff patch format, byte for byte.
//
// Speed comes from these things, all of them exact:
//   1. Interning: every distinct line becomes a small integer once per
//      run() call (one Map, local to the call, never cached between
//      cases). The hot Myers loop then compares integers, not strings.
//   2. Typed-array Myers in compressed diagonal space: j = (k + d) / 2,
//      so row d holds d + 1 slots instead of 2 * d + 1, and every slot
//      is written, so no fill(-1) is needed. Rows are carved out of flat
//      Int32Array slabs that are never copied or grown.
//   3. Exact diagonal range k in [-m, n] (a point of the grid can never
//      lie outside it), never a heuristic prune.
//   4. Prefix/suffix trimming on ids before the search, so the search
//      only covers the lines that can actually change.
//
// No caching between cases, no sleep, no async, no I/O, no randomness:
// run() is pure and deterministic.

const CONTEXT = 3;
const FORMAT = 'makefun-diff/1';

/** Slab size in ints (1 MiB) for the trace rows. */
const SLAB = 262144;

/**
 * A text's lines, each WITHOUT its "\n": split on the one separator the
 * format knows (0x0A; a "\r" is ordinary line content), then drop the
 * empty tail a trailing "\n" leaves behind. A text's last line is the
 * one that has no "\n"; run() gives it its own id.
 */
function tokenize(text) {
  const lines = text.split('\n');
  if (lines[lines.length - 1] === '') lines.pop();
  return lines;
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
 *
 * Diagonal k is stored at j = (k + d) >> 1, so a row is indexed 0..d with
 * no odd slots, and only the diagonals that can hold a grid point
 * (-m <= k <= n) are stored: jMin..jMax. Every stored slot is written
 * exactly once, so a row needs no fill(-1).
 */
function editRuns(a, b) {
  const n = a.length;
  const m = b.length;
  if (n === 0 && m === 0) return { chg: new Int32Array(0), numChg: 0, deleted: 0, inserted: 0 };
  if (n === 0) return { chg: Int32Array.of(0, 0, 0, m), numChg: 1, deleted: 0, inserted: m };
  if (m === 0) return { chg: Int32Array.of(0, 0, n, 0), numChg: 1, deleted: n, inserted: 0 };

  const delta = n - m;

  // Row 0: the snake from (0, 0) (empty in practice, run() has trimmed the
  // common prefix already, but it is exact for any input).
  const rowBuf = [];
  const rowOff = [];
  const rowJMin = [];
  const rowJMax = [];
  let slab = new Int32Array(SLAB);
  let slabPos = 0;
  let v0 = 0;
  while (v0 < n && v0 < m && a[v0] === b[v0]) v0++;
  rowBuf[0] = slab;
  rowOff[0] = 0;
  rowJMin[0] = 0;
  rowJMax[0] = 0;
  slab[0] = v0;
  slabPos = 1;
  if (v0 === n && v0 === m) return { chg: new Int32Array(0), numChg: 0, deleted: 0, inserted: 0 };

  let finalD = -1;
  let finalK = 0;
  let prevJMin = 0;
  let prevJMax = 0;
  let prevBuf = slab;
  let prevOff = 0;

  outer: for (let d = 1; d <= n + m; d++) {
    // Exact valid diagonal range: k in [-m, n] maps to j in [jMin, jMax].
    const jMin = d > m ? ((d - m + 1) >> 1) : 0;
    const jMax = d > n ? ((d + n) >> 1) : d;
    const need = jMax - jMin + 1;
    if (slabPos + need > slab.length) {
      slab = new Int32Array(need > SLAB ? need : SLAB);
      slabPos = 0;
    }
    const off = slabPos - jMin;
    rowBuf[d] = slab;
    rowOff[d] = off;
    rowJMin[d] = jMin;
    rowJMax[d] = jMax;
    slabPos += need;

    let k = 2 * jMin - d;
    // prev[j - 1] carried across iterations: it is prev[j] read as the
    // insertion candidate one step earlier, so only one load per diagonal.
    let xPrev = jMin - 1 >= prevJMin && jMin - 1 <= prevJMax ? prevBuf[prevOff + jMin - 1] : -2;
    for (let j = jMin; j <= jMax; j++, k += 2) {
      // Deletion: one old line past the (d-1)-point on diagonal k-1.
      let candDel = -1;
      if (xPrev >= 0 && xPrev < n) candDel = xPrev + 1;
      // Insertion: the (d-1)-point on diagonal k+1, whose new line must exist.
      const xIns = j <= prevJMax ? prevBuf[prevOff + j] : -2;
      let candIns = -1;
      const mk = m + k;
      if (xIns >= 0 && xIns <= mk) candIns = xIns;
      xPrev = xIns;
      if (candDel < 0 && candIns < 0) {
        slab[off + j] = -1;
        continue;
      }
      // Deletion wins the tie: candDel >= candIns is exactly
      // byDeletion >= byInsertion in the baseline (both are the
      // pre-snake old-line count; deletion's is one past its source).
      let x = candDel >= candIns ? candDel : candIns;
      let y = x - k;
      const xLimit = n < mk ? n : mk;
      while (x < xLimit && a[x] === b[y]) {
        x++;
        y++;
      }
      slab[off + j] = x;
      if (k === delta && x === n) {
        finalD = d;
        finalK = k;
        break outer;
      }
    }
    prevJMin = jMin;
    prevJMax = jMax;
    prevBuf = slab;
    prevOff = off;
  }
  if (finalD < 0) throw new Error('makefun-diff: the search ended without reaching both ends');

  // Reconstruct backwards from (finalD, finalK): at each d, recompute the
  // move the forward pass chose (same rule, same snapshots). A run of edits
  // between two snakes is one block (o, p, dels, ins): it starts at old line
  // o and new line p and deletes/inserts that many lines. Blocks come out
  // last-first, so they are stored last-first and read back to front.
  let chg = new Int32Array(256);
  let numChg = 0;
  let curDels = 0;
  let curIns = 0;
  let deleted = 0;
  let inserted = 0;
  let d = finalD;
  let k = finalK;
  let x = n;
  while (d > 0) {
    const pjMin = rowJMin[d - 1];
    const pjMax = rowJMax[d - 1];
    const pBuf = rowBuf[d - 1];
    const pOff = rowOff[d - 1];
    const j = (k + d) >> 1;
    let candDel = -1;
    if (j - 1 >= pjMin && j - 1 <= pjMax) {
      const xDel = pBuf[pOff + j - 1];
      if (xDel >= 0 && xDel < n) candDel = xDel + 1;
    }
    let candIns = -1;
    if (j >= pjMin && j <= pjMax) {
      const xIns = pBuf[pOff + j];
      if (xIns >= 0 && xIns <= m + k) candIns = xIns;
    }
    const byDeletion = candDel >= candIns;
    const xPre = byDeletion ? candDel : candIns;
    if (x - xPre > 0 && (curDels | curIns) !== 0) {
      if (numChg * 4 === chg.length) {
        const bigger = new Int32Array(chg.length * 2);
        bigger.set(chg);
        chg = bigger;
      }
      const w = numChg * 4;
      chg[w] = x;
      chg[w + 1] = x - k;
      chg[w + 2] = curDels;
      chg[w + 3] = curIns;
      numChg++;
      curDels = 0;
      curIns = 0;
    }
    if (byDeletion) {
      curDels++;
      deleted++;
      k = k - 1;
      x = xPre - 1;
    } else {
      curIns++;
      inserted++;
      k = k + 1;
      x = xPre;
    }
    d--;
  }
  if ((curDels | curIns) !== 0) {
    if (numChg * 4 === chg.length) {
      const bigger = new Int32Array(chg.length * 2);
      bigger.set(chg);
      chg = bigger;
    }
    const w = numChg * 4;
    chg[w] = x;
    chg[w + 1] = x - k;
    chg[w + 2] = curDels;
    chg[w + 3] = curIns;
    numChg++;
  }
  return { chg, numChg, deleted, inserted };
}

/** makefun-diff 1.0.0's answer for one case's input, faster. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  // Fast path: identical texts. Count the lines without allocating
  // anything (a text of length 0 has 0 lines; otherwise one line per
  // "\n", plus the last line when the text does not end in one), and
  // answer with the header alone: no hunks, nothing deleted or inserted.
  const oldStr = input.old;
  if (oldStr === input.new) {
    let count = 0;
    for (let p = oldStr.indexOf('\n'); p >= 0; p = oldStr.indexOf('\n', p + 1)) count++;
    if (oldStr.length > 0 && oldStr.charCodeAt(oldStr.length - 1) !== 10) count++;
    return `${FORMAT} old=${count} new=${count} hunks=0 deleted=0 inserted=0\n`;
  }

  const newStr = input.new;
  const oLen = oldStr.length;
  const nLen = newStr.length;

  // The common prefix and the common suffix at the STRING level, before any
  // tokenizing: whole 4096-character slices compared at a time (V8 compares
  // them with memcmp), then character by character inside the one slice that
  // differs. Both ends are then moved to a line start, so the untouched head
  // and tail are whole lines.
  const lim = oLen < nLen ? oLen : nLen;
  let pos = 0;
  while (pos + 4096 <= lim) {
    if (oldStr.slice(pos, pos + 4096) !== newStr.slice(pos, pos + 4096)) break;
    pos += 4096;
  }
  while (pos < lim && oldStr.charCodeAt(pos) === newStr.charCodeAt(pos)) pos++;
  const prefixEnd = pos === 0 ? 0 : oldStr.lastIndexOf('\n', pos - 1) + 1;

  const maxSuf = lim - prefixEnd;
  let suf = 0;
  while (suf + 4096 <= maxSuf) {
    const os = oLen - suf - 4096;
    const ns = nLen - suf - 4096;
    if (oldStr.slice(os, os + 4096) !== newStr.slice(ns, ns + 4096)) break;
    suf += 4096;
  }
  while (suf < maxSuf && oldStr.charCodeAt(oLen - 1 - suf) === newStr.charCodeAt(nLen - 1 - suf)) suf++;
  let oldTail = oLen - suf;
  let newTail = nLen - suf;
  if (oldTail !== 0 || newTail !== 0) {
    // A suffix is only whole lines when BOTH tails begin one; otherwise both
    // move forward to the next line start (the characters match from here on,
    // so one "\n" position serves both). No "\n" left: no suffix at all.
    if (!(oldTail === 0 || oldStr.charCodeAt(oldTail - 1) === 10) || !(newTail === 0 || newStr.charCodeAt(newTail - 1) === 10)) {
      const nl = oldStr.indexOf('\n', oldTail);
      if (nl < 0) {
        oldTail = oLen;
        newTail = nLen;
      } else {
        const step = nl + 1 - oldTail;
        oldTail += step;
        newTail += step;
      }
    }
  }

  // How many whole lines the untouched head and tail hold (the tail's count
  // is the same on both sides: its text is the same).
  let prefixLines = 0;
  for (let q = oldStr.indexOf('\n'); q >= 0 && q < prefixEnd; q = oldStr.indexOf('\n', q + 1)) prefixLines++;
  let suffixLines = 0;
  for (let q = oldStr.indexOf('\n', oldTail); q >= 0; q = oldStr.indexOf('\n', q + 1)) suffixLines++;
  if (oldTail < oLen && oldStr.charCodeAt(oLen - 1) !== 10) suffixLines++;

  const aMid = tokenize(oldStr.slice(prefixEnd, oldTail));
  const bMid = tokenize(newStr.slice(prefixEnd, newTail));
  const na = aMid.length;
  const nb = bMid.length;
  const n = prefixLines + na + suffixLines;
  const m = prefixLines + nb + suffixLines;
  // A middle's last line carries no "\n" exactly when it is the file's last
  // line and the file does not end in one.
  const oldNoNL = oldTail === oLen && oLen > prefixEnd && oldStr.charCodeAt(oLen - 1) !== 10;
  const newNoNL = newTail === nLen && nLen > prefixEnd && newStr.charCodeAt(nLen - 1) !== 10;

  // The lines the patch may print: the middle, plus at most CONTEXT lines
  // from each side (a hunk reaches no further than that). a[global] is
  // aAll[global + aOff].
  const aBefore = [];
  let qb = prefixEnd;
  while (aBefore.length < CONTEXT && qb > 0) {
    const st = oldStr.lastIndexOf('\n', qb - 2) + 1;
    aBefore.push(oldStr.slice(st, qb - 1));
    qb = st;
  }
  aBefore.reverse();
  const aAfter = [];
  let qa = oldTail;
  while (aAfter.length < CONTEXT && qa < oLen) {
    const nl = oldStr.indexOf('\n', qa);
    if (nl < 0) {
      aAfter.push(oldStr.slice(qa));
      break;
    }
    aAfter.push(oldStr.slice(qa, nl));
    qa = nl + 1;
  }
  const a = aBefore.concat(aMid, aAfter);
  const aOff = aBefore.length - prefixLines;

  // Intern both texts with one Map local to this call: equal lines get
  // equal ids, different lines different ids, so id equality is line
  // equality. Lines are split without their "\n"; a line that has one is
  // keyed by its own text, and the file's last line, when it has none, by
  // "\n" + its text, a key no terminated line can have.
  // The Map is built on the SHORTER side only: the other side is read-only,
  // and a line the Map does not hold gets -1. Only one side can hold -1,
  // so -1 never compares equal to anything, which is exactly right.
  const ids = new Map();
  let nextId = 0;
  const aId = new Int32Array(na);
  const bId = new Int32Array(nb);
  const aLast = oldNoNL ? na - 1 : na;
  const bLast = newNoNL ? nb - 1 : nb;
  if (na <= nb) {
    for (let i = 0; i < aLast; i++) {
      let id = ids.get(aMid[i]);
      if (id === undefined) {
        id = nextId++;
        ids.set(aMid[i], id);
      }
      aId[i] = id;
    }
    if (oldNoNL) {
      const key = `\n${aMid[na - 1]}`;
      let id = ids.get(key);
      if (id === undefined) {
        id = nextId++;
        ids.set(key, id);
      }
      aId[na - 1] = id;
    }
    for (let i = 0; i < bLast; i++) {
      const id = ids.get(bMid[i]);
      bId[i] = id === undefined ? -1 : id;
    }
    if (newNoNL) {
      const id = ids.get(`\n${bMid[nb - 1]}`);
      bId[nb - 1] = id === undefined ? -1 : id;
    }
  } else {
    for (let i = 0; i < bLast; i++) {
      let id = ids.get(bMid[i]);
      if (id === undefined) {
        id = nextId++;
        ids.set(bMid[i], id);
      }
      bId[i] = id;
    }
    if (newNoNL) {
      const key = `\n${bMid[nb - 1]}`;
      let id = ids.get(key);
      if (id === undefined) {
        id = nextId++;
        ids.set(key, id);
      }
      bId[nb - 1] = id;
    }
    for (let i = 0; i < aLast; i++) {
      const id = ids.get(aMid[i]);
      aId[i] = id === undefined ? -1 : id;
    }
    if (oldNoNL) {
      const id = ids.get(`\n${aMid[na - 1]}`);
      aId[na - 1] = id === undefined ? -1 : id;
    }
  }

  // The common prefix, then the common suffix of what is left (on ids).
  let prefix = 0;
  while (prefix < na && prefix < nb && aId[prefix] === bId[prefix]) prefix++;
  let suffix = 0;
  while (suffix < na - prefix && suffix < nb - prefix && aId[na - 1 - suffix] === bId[nb - 1 - suffix]) suffix++;

  const res = editRuns(aId.subarray(prefix, na - suffix), bId.subarray(prefix, nb - suffix));
  const chg = res.chg;
  const numChg = res.numChg;
  const deleted = res.deleted;
  const inserted = res.inserted;

  // The change blocks, (old line, new line, deletions, insertions), come out
  // of the backtrace in reverse order in one flat Int32Array. Read them back
  // to front and write the patch straight out: no per-change objects and no
  // per-hunk arrays. A hunk takes every block that starts at most
  // 2 * CONTEXT kept lines after the one before it ends.
  const base = prefixLines + prefix;
  const lastB = numChg - 1;
  // A printed line needs the "%" marker exactly when it is its file's last
  // line AND that file has no trailing newline. That line may sit in the
  // untouched suffix, so the middle's own flag (used for interning) is not
  // the right test here.
  const oldNoNLOut = oLen > 0 && oldStr.charCodeAt(oLen - 1) !== 10;
  const newNoNLOut = nLen > 0 && newStr.charCodeAt(nLen - 1) !== 10;
  const out = [''];
  let numHunks = 0;
  let i = 0;
  while (i < numChg) {
    let j = i;
    let w = (lastB - j) * 4;
    let endO = chg[w] + chg[w + 2];
    while (j + 1 < numChg) {
      const w2 = (lastB - j - 1) * 4;
      const nextO = chg[w2];
      if (nextO - endO > 2 * CONTEXT) break;
      j++;
      endO = nextO + chg[w2 + 2];
    }
    const wf = (lastB - i) * 4;
    const wl = (lastB - j) * 4;
    const firstO = chg[wf] + base;
    const firstP = chg[wf + 1] + base;
    const lastO = chg[wl] + base;
    const lastDels = chg[wl + 2];
    let oldStart = firstO - CONTEXT;
    if (oldStart < 0) oldStart = 0;
    const newStart = firstP - (firstO - oldStart);
    let after = n - (lastO + lastDels);
    if (after > CONTEXT) after = CONTEXT;
    const oldEnd = lastO + lastDels + after;
    const newEnd = chg[wl + 1] + base + chg[wl + 3] + after;
    out.push('@ ' + (oldStart + 1) + ' ' + (oldEnd - oldStart) + ' ' + (newStart + 1) + ' ' + (newEnd - newStart) + '\n');
    let at = oldStart;
    for (let k = i; k <= j; k++) {
      const wk = (lastB - k) * 4;
      const co = chg[wk] + base;
      const cp = chg[wk + 1] + base;
      const cd = chg[wk + 2];
      const ci = chg[wk + 3];
      for (; at < co; at++) out.push('=' + a[at + aOff] + (oldNoNLOut && at === n - 1 ? '\n%\n' : '\n'));
      for (let t = 0; t < cd; t++) {
        const g = co + t;
        out.push('-' + a[g + aOff] + (oldNoNLOut && g === n - 1 ? '\n%\n' : '\n'));
      }
      for (let t = 0; t < ci; t++) {
        const g = cp + t;
        out.push('+' + bMid[g - prefixLines] + (newNoNLOut && g === m - 1 ? '\n%\n' : '\n'));
      }
      at = co + cd;
    }
    for (; at < oldEnd; at++) out.push('=' + a[at + aOff] + (oldNoNLOut && at === n - 1 ? '\n%\n' : '\n'));
    numHunks++;
    i = j + 1;
  }
  out[0] = FORMAT + ' old=' + n + ' new=' + m + ' hunks=' + numHunks + ' deleted=' + deleted + ' inserted=' + inserted + '\n';
  return out.join('');
}
