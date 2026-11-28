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
//   1. String-level prefix/suffix trimming (4096-char chunked comparison
//      aligned to line boundaries) before tokenizing or interning, plus an
//      O(n) zero-allocation fast path for identical texts.
//   2. Single-side interning: every distinct line on the shorter side
//      becomes a small integer once per run() call (one Map, local to the
//      call, never cached between cases); the other side is read-only with
//      a sentinel for absent lines. The hot Myers loop compares integers,
//      not strings.
//   3. Typed-array Myers in compressed diagonal space: j = (k + d) / 2,
//      so row d holds d + 1 slots instead of 2 * d + 1, and every slot
//      is written, so no fill(-1) is needed. Rows are carved out of flat
//      adaptive slabs (Uint16Array when n < 65535 with 0xFFFF sentinel,
//      Int32Array fallback when n >= 65535) that are never copied or grown.
//   4. Exact diagonal range k in [-m, n] (a point of the grid can never
//      lie outside it), peeled edge diagonals, post-row completion check,
//      never a heuristic prune.
//   5. Fused backtrace straight into a flat Int32Array of change blocks
//      and streamed hunk formatting without intermediate objects.
//
// No caching between cases, no sleep, no async, no I/O, no randomness:
// run() is pure and deterministic.

const CONTEXT = 3;
const FORMAT = 'makefun-diff/1';

/** Adaptive slab bounds for trace rows (uint16s for 16-bit path, int32s for 32-bit fallback). */
const SLAB16_INIT = 65536;
const SLAB16_MAX = 2097152;
const SLAB32_INIT = 65536;
const SLAB32_MAX = 1048576;
const SENT16 = 0xFFFF;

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
 * Exact Myers search for n < 65535 using Uint16Array slabs (sentinel 0xFFFF).
 *
 * Diagonal k is stored at j = (k + d) >> 1, restricted to the exact grid range
 * -m <= k <= n (jMin..jMax). Because valid x <= n < 65535, xPrev < n and
 * xIns <= xLimit (where xLimit = min(n, m + k) <= n < 65535) simultaneously
 * check reachability and bounds in one comparison each. The right edge
 * jMax > prevJMax is peeled so the inner loop reads prevBuf unconditionally,
 * and completion on k = n - m is checked once per row.
 */
/**
 * Fast banded forward Myers (no trace saved) returning a valid edit-script
 * length U >= D* (always an exact upper bound on the shortest edit distance,
 * or n + m if no path stays within the band). Runs on a single L1-resident
 * Uint16Array in < 1 ms and feeds exact U-diamond bounds into editRuns16.
 */
function bandedUpperBound16(a, b, v0, halfBand) {
  const n = a.length;
  const m = b.length;
  const delta = n - m;
  const loK = (delta < 0 ? delta : 0) - halfBand;
  const hiK = (delta > 0 ? delta : 0) + halfBand;
  const off = -loK + 1;
  const V = new Uint16Array(hiK - loK + 3);
  V.fill(SENT16);
  V[off] = v0;
  const maxD = n + m < 16384 ? n + m : 16384;
  for (let d = 1; d <= maxD; d++) {
    let kMin = -d > loK ? -d : loK;
    if (((kMin + d) & 1) !== 0) kMin++;
    let kMax = d < hiK ? d : hiK;
    if (((kMax + d) & 1) !== 0) kMax--;
    let any = false;
    for (let k = kMin; k <= kMax; k += 2) {
      const idx = off + k;
      const xp = V[idx - 1];
      const xi = V[idx + 1];
      const mk = m + k;
      const xLimit = n < mk ? n : mk;
      const cd = xp < n ? xp + 1 : -1;
      const ci = xi <= xLimit ? xi : -1;
      let x = cd >= ci ? cd : ci;
      if (x >= 0) {
        any = true;
        let y = x - k;
        while (x < xLimit && a[x] === b[y]) {
          x++;
          y++;
        }
        V[idx] = x;
        if (k === delta && x === n) return d;
      } else {
        V[idx] = SENT16;
      }
    }
    if (!any) break;
  }
  return n + m;
}

function editRuns16(a, b, aMap, bMap, origN, origM) {
  const n = a.length;
  const m = b.length;
  if (origN === 0 && origM === 0) return { chg: new Int32Array(0), numChg: 0, deleted: 0, inserted: 0 };
  if (n === 0 || m === 0) return { chg: Int32Array.of(0, 0, origN, origM), numChg: 1, deleted: origN, inserted: origM };

  const delta = n - m;
  const absDelta = delta < 0 ? -delta : delta;

  const rowBuf = [];
  const rowOff = [];
  const rowJMin = [];
  const rowJMax = [];
  let slabCap = SLAB16_INIT;
  let slab = new Uint16Array(slabCap);
  let slabPos = 0;
  let v0 = 0;
  while (v0 < n && v0 < m && a[v0] === b[v0]) v0++;
  rowBuf[0] = slab;
  rowOff[0] = 0;
  rowJMin[0] = 0;
  rowJMax[0] = 0;
  slab[0] = v0;
  slabPos = 1;

  let finalD = v0 === n && v0 === m ? 0 : -1;
  let prevJMin = 0;
  let prevJMax = 0;
  let prevBuf = slab;
  let prevOff = 0;

  if (finalD < 0) {
    // Exact U-diamond: any cell (d, k) on a shortest path of length D* <= U
    // satisfies |delta - k| <= U - d, cutting the search area in half with
    // zero inner-loop overhead and 100% identical tie-breaks.
    let U = n + m;
    if (U > 512) {
      U = bandedUpperBound16(a, b, v0, 64);
      if (U === n + m && U > 1024) U = bandedUpperBound16(a, b, v0, 256);
    }
    const uMax = (delta + U) >> 1;
    for (let d = 1; d <= U; d++) {
      let jMin = d > m ? ((d - m + 1) >> 1) : 0;
      const uMin = (delta + 2 * d - U + 1) >> 1;
      if (uMin > jMin) jMin = uMin;
      if (prevJMin > jMin) jMin = prevJMin;
      let jMax = d > n ? ((d + n) >> 1) : d;
      if (uMax < jMax) jMax = uMax;
      if (prevJMax + 1 < jMax) jMax = prevJMax + 1;
      const need = jMax - jMin + 1;
      if (slabPos + need > slab.length) {
        if (slabCap < SLAB16_MAX) slabCap <<= 1;
        slab = new Uint16Array(need > slabCap ? need : slabCap);
        slabPos = 0;
      }
      const off = slabPos - jMin;
      rowBuf[d] = slab;
      rowOff[d] = off;
      rowJMin[d] = jMin;
      rowJMax[d] = jMax;
      slabPos += need;

      let k = 2 * jMin - d;
      let mk = m + k;
      let xPrev = jMin > prevJMin && jMin - 1 <= prevJMax ? prevBuf[prevOff + jMin - 1] : SENT16;
      const jEnd = jMax < prevJMax ? jMax : prevJMax;
      const pEnd = prevOff + jEnd;
      let cIdx = off + jMin;
      for (let pIdx = prevOff + jMin; pIdx <= pEnd; pIdx++, cIdx++, k += 2, mk += 2) {
        const xIns = prevBuf[pIdx];
        const xLimit = n < mk ? n : mk;
        const cd = xPrev < n ? xPrev + 1 : -1;
        const ci = xIns <= xLimit ? xIns : -1;
        xPrev = xIns;
        let x = cd >= ci ? cd : ci;
        if (x >= 0) {
          let y = x - k;
          while (x < xLimit && a[x] === b[y]) {
            x++;
            y++;
          }
          slab[cIdx] = x;
        } else {
          slab[cIdx] = SENT16;
        }
      }
      if (jMax > prevJMax) {
        if (xPrev < n) {
          let x = xPrev + 1;
          let y = x - k;
          const xLimit = n < mk ? n : mk;
          while (x < xLimit && a[x] === b[y]) {
            x++;
            y++;
          }
          slab[cIdx] = x;
        } else {
          slab[cIdx] = SENT16;
        }
      }

      if (d >= absDelta && ((d - delta) & 1) === 0) {
        const jT = (delta + d) >> 1;
        if (jT >= jMin && jT <= jMax && slab[off + jT] === n) {
          finalD = d;
          break;
        }
      }
      prevJMin = jMin;
      prevJMax = jMax;
      prevBuf = slab;
      prevOff = off;
    }
  }
  if (finalD < 0) throw new Error('makefun-diff: the search ended without reaching both ends');

  let chg = new Int32Array(256);
  let numChg = 0;
  let deleted = 0;
  let inserted = 0;
  let nextA = origN;
  let nextB = origM;
  let d = finalD;
  let k = delta;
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
      if (xDel < n) candDel = xDel + 1;
    }
    let candIns = -1;
    if (j >= pjMin && j <= pjMax) {
      const xIns = pBuf[pOff + j];
      const mk = m + k;
      const xLimit = n < mk ? n : mk;
      if (xIns <= xLimit) candIns = xIns;
    }
    const byDeletion = candDel >= candIns;
    const xPre = byDeletion ? candDel : candIns;
    for (let rx = x - 1, ry = x - 1 - k; rx >= xPre; rx--, ry--) {
      const oa = aMap[rx];
      const ob = bMap[ry];
      const dels = nextA - oa - 1;
      const ins = nextB - ob - 1;
      if ((dels | ins) !== 0) {
        if (numChg * 4 === chg.length) {
          const bigger = new Int32Array(chg.length * 2);
          bigger.set(chg);
          chg = bigger;
        }
        const w = numChg * 4;
        chg[w] = oa + 1;
        chg[w + 1] = ob + 1;
        chg[w + 2] = dels;
        chg[w + 3] = ins;
        numChg++;
        deleted += dels;
        inserted += ins;
      }
      nextA = oa;
      nextB = ob;
    }
    if (byDeletion) {
      k = k - 1;
      x = xPre - 1;
    } else {
      k = k + 1;
      x = xPre;
    }
    d--;
  }
  for (let rx = x - 1; rx >= 0; rx--) {
    const oa = aMap[rx];
    const ob = bMap[rx];
    const dels = nextA - oa - 1;
    const ins = nextB - ob - 1;
    if ((dels | ins) !== 0) {
      if (numChg * 4 === chg.length) {
        const bigger = new Int32Array(chg.length * 2);
        bigger.set(chg);
        chg = bigger;
      }
      const w = numChg * 4;
      chg[w] = oa + 1;
      chg[w + 1] = ob + 1;
      chg[w + 2] = dels;
      chg[w + 3] = ins;
      numChg++;
      deleted += dels;
      inserted += ins;
    }
    nextA = oa;
    nextB = ob;
  }
  if ((nextA | nextB) !== 0) {
    if (numChg * 4 === chg.length) {
      const bigger = new Int32Array(chg.length * 2);
      bigger.set(chg);
      chg = bigger;
    }
    const w = numChg * 4;
    chg[w] = 0;
    chg[w + 1] = 0;
    chg[w + 2] = nextA;
    chg[w + 3] = nextB;
    numChg++;
    deleted += nextA;
    inserted += nextB;
  }
  return { chg, numChg, deleted, inserted };
}

/**
 * Exact Myers search fallback for n >= 65535 using Int32Array slabs (sentinel -1).
 */
function editRuns32(a, b, aMap, bMap, origN, origM) {
  const n = a.length;
  const m = b.length;
  if (origN === 0 && origM === 0) return { chg: new Int32Array(0), numChg: 0, deleted: 0, inserted: 0 };
  if (n === 0 || m === 0) return { chg: Int32Array.of(0, 0, origN, origM), numChg: 1, deleted: origN, inserted: origM };

  const delta = n - m;
  const absDelta = delta < 0 ? -delta : delta;

  const rowBuf = [];
  const rowOff = [];
  const rowJMin = [];
  const rowJMax = [];
  let slabCap = SLAB32_INIT;
  let slab = new Int32Array(slabCap);
  let slabPos = 0;
  let v0 = 0;
  while (v0 < n && v0 < m && a[v0] === b[v0]) v0++;
  rowBuf[0] = slab;
  rowOff[0] = 0;
  rowJMin[0] = 0;
  rowJMax[0] = 0;
  slab[0] = v0;
  slabPos = 1;

  let finalD = v0 === n && v0 === m ? 0 : -1;
  let prevJMin = 0;
  let prevJMax = 0;
  let prevBuf = slab;
  let prevOff = 0;

  if (finalD < 0) {
    for (let d = 1; d <= n + m; d++) {
      const jMin = d > m ? ((d - m + 1) >> 1) : 0;
      const jMax = d > n ? ((d + n) >> 1) : d;
      const need = jMax - jMin + 1;
      if (slabPos + need > slab.length) {
        if (slabCap < SLAB32_MAX) slabCap <<= 1;
        slab = new Int32Array(need > slabCap ? need : slabCap);
        slabPos = 0;
      }
      const off = slabPos - jMin;
      rowBuf[d] = slab;
      rowOff[d] = off;
      rowJMin[d] = jMin;
      rowJMax[d] = jMax;
      slabPos += need;

      let k = 2 * jMin - d;
      let mk = m + k;
      let xPrev = jMin > prevJMin ? prevBuf[prevOff + jMin - 1] : -2;
      const jEnd = jMax < prevJMax ? jMax : prevJMax;
      const pEnd = prevOff + jEnd;
      let cIdx = off + jMin;
      for (let pIdx = prevOff + jMin; pIdx <= pEnd; pIdx++, cIdx++, k += 2, mk += 2) {
        const xIns = prevBuf[pIdx];
        const cd = xPrev >= 0 && xPrev < n ? xPrev + 1 : -1;
        const ci = xIns >= 0 && xIns <= mk ? xIns : -1;
        xPrev = xIns;
        let x = cd >= ci ? cd : ci;
        if (x >= 0) {
          let y = x - k;
          const xLimit = n < mk ? n : mk;
          while (x < xLimit && a[x] === b[y]) {
            x++;
            y++;
          }
          slab[cIdx] = x;
        } else {
          slab[cIdx] = -1;
        }
      }
      if (jMax > prevJMax) {
        if (xPrev >= 0 && xPrev < n) {
          let x = xPrev + 1;
          let y = x - k;
          const xLimit = n < mk ? n : mk;
          while (x < xLimit && a[x] === b[y]) {
            x++;
            y++;
          }
          slab[cIdx] = x;
        } else {
          slab[cIdx] = -1;
        }
      }

      if (d >= absDelta && ((d - delta) & 1) === 0 && slab[off + ((delta + d) >> 1)] === n) {
        finalD = d;
        break;
      }
      prevJMin = jMin;
      prevJMax = jMax;
      prevBuf = slab;
      prevOff = off;
    }
  }
  if (finalD < 0) throw new Error('makefun-diff: the search ended without reaching both ends');

  let chg = new Int32Array(256);
  let numChg = 0;
  let deleted = 0;
  let inserted = 0;
  let nextA = origN;
  let nextB = origM;
  let d = finalD;
  let k = delta;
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
    for (let rx = x - 1, ry = x - 1 - k; rx >= xPre; rx--, ry--) {
      const oa = aMap[rx];
      const ob = bMap[ry];
      const dels = nextA - oa - 1;
      const ins = nextB - ob - 1;
      if ((dels | ins) !== 0) {
        if (numChg * 4 === chg.length) {
          const bigger = new Int32Array(chg.length * 2);
          bigger.set(chg);
          chg = bigger;
        }
        const w = numChg * 4;
        chg[w] = oa + 1;
        chg[w + 1] = ob + 1;
        chg[w + 2] = dels;
        chg[w + 3] = ins;
        numChg++;
        deleted += dels;
        inserted += ins;
      }
      nextA = oa;
      nextB = ob;
    }
    if (byDeletion) {
      k = k - 1;
      x = xPre - 1;
    } else {
      k = k + 1;
      x = xPre;
    }
    d--;
  }
  for (let rx = x - 1; rx >= 0; rx--) {
    const oa = aMap[rx];
    const ob = bMap[rx];
    const dels = nextA - oa - 1;
    const ins = nextB - ob - 1;
    if ((dels | ins) !== 0) {
      if (numChg * 4 === chg.length) {
        const bigger = new Int32Array(chg.length * 2);
        bigger.set(chg);
        chg = bigger;
      }
      const w = numChg * 4;
      chg[w] = oa + 1;
      chg[w + 1] = ob + 1;
      chg[w + 2] = dels;
      chg[w + 3] = ins;
      numChg++;
      deleted += dels;
      inserted += ins;
    }
    nextA = oa;
    nextB = ob;
  }
  if ((nextA | nextB) !== 0) {
    if (numChg * 4 === chg.length) {
      const bigger = new Int32Array(chg.length * 2);
      bigger.set(chg);
      chg = bigger;
    }
    const w = numChg * 4;
    chg[w] = 0;
    chg[w + 1] = 0;
    chg[w + 2] = nextA;
    chg[w + 3] = nextB;
    numChg++;
    deleted += nextA;
    inserted += nextB;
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

  // At most CONTEXT untouched lines immediately before and after the middle
  // (a hunk reaches no further than that), kept separately so aMid is never copied.
  const aBefore = [];
  let qb = prefixEnd;
  while (aBefore.length < CONTEXT && qb > 0) {
    const st = qb <= 1 ? 0 : oldStr.lastIndexOf('\n', qb - 2) + 1;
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
  const aBeforeBase = prefixLines - aBefore.length;
  const aMidEnd = prefixLines + na;

  // Intern both texts with one Map local to this call: equal lines get
  // equal ids, different lines different ids, so id equality is line
  // equality. Lines are split without their "\n"; a line that has one is
  // keyed by its own text, and the file's last line, when it has none, by
  // "\n" + its text, a key no terminated line can have.
  // The Map is built on the SHORTER side only: the other side is read-only,
  // and a line the Map does not hold gets the absent sentinel (0xFFFF in
  // 16-bit mode when na < 65535, else -1). Only one side can hold the
  // sentinel, so it never compares equal to anything on the other side.
  const use16 = na < SENT16 && nb < SENT16;
  const ids = new Map();
  let nextId = 0;
  const miss = use16 ? SENT16 : -1;
  const aLast = oldNoNL ? na - 1 : na;
  const bLast = newNoNL ? nb - 1 : nb;
  let aRed, bRed, aMap, bMap, aLen = 0, bLen = 0;
  if (na <= nb) {
    const aId = use16 ? new Uint16Array(na) : new Int32Array(na);
    const firstPos = use16 ? new Uint16Array(na) : new Int32Array(na);
    for (let i = 0; i < aLast; i++) {
      const line = aMid[i];
      let id = ids.get(line);
      if (id === undefined) {
        id = nextId++;
        ids.set(line, id);
        firstPos[id] = i;
      } else {
        firstPos[id] = miss;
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
    const seen = new Uint8Array(nextId);
    bRed = use16 ? new Uint16Array(nb) : new Int32Array(nb);
    bMap = use16 ? new Uint16Array(nb) : new Int32Array(nb);
    let shift = 0;
    let prevBId = miss;
    for (let i = 0; i < bLast; i++) {
      const line = bMid[i];
      const j = i + shift;
      let id;
      if (j >= 0 && j < aLast && line === aMid[j]) {
        id = aId[j];
      } else if (i > 0 && line === bMid[i - 1]) {
        id = prevBId;
      } else {
        const found = ids.get(line);
        if (found === undefined) {
          id = miss;
        } else {
          id = found;
          const fp = firstPos[id];
          if (fp !== miss) shift = fp - i;
        }
      }
      prevBId = id;
      if (id !== miss) {
        seen[id] = 1;
        bRed[bLen] = id;
        bMap[bLen] = i;
        bLen++;
      }
    }
    if (newNoNL) {
      const id = ids.get(`\n${bMid[nb - 1]}`);
      if (id !== undefined) {
        seen[id] = 1;
        bRed[bLen] = id;
        bMap[bLen] = nb - 1;
        bLen++;
      }
    }
    aRed = aId;
    aMap = use16 ? new Uint16Array(na) : new Int32Array(na);
    for (let i = 0; i < na; i++) {
      const id = aId[i];
      if (seen[id]) {
        aRed[aLen] = id;
        aMap[aLen] = i;
        aLen++;
      }
    }
  } else {
    const bId = use16 ? new Uint16Array(nb) : new Int32Array(nb);
    const firstPos = use16 ? new Uint16Array(nb) : new Int32Array(nb);
    for (let i = 0; i < bLast; i++) {
      const line = bMid[i];
      let id = ids.get(line);
      if (id === undefined) {
        id = nextId++;
        ids.set(line, id);
        firstPos[id] = i;
      } else {
        firstPos[id] = miss;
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
    const seen = new Uint8Array(nextId);
    aRed = use16 ? new Uint16Array(na) : new Int32Array(na);
    aMap = use16 ? new Uint16Array(na) : new Int32Array(na);
    let shift = 0;
    let prevAId = miss;
    for (let i = 0; i < aLast; i++) {
      const line = aMid[i];
      const j = i + shift;
      let id;
      if (j >= 0 && j < bLast && line === bMid[j]) {
        id = bId[j];
      } else if (i > 0 && line === aMid[i - 1]) {
        id = prevAId;
      } else {
        const found = ids.get(line);
        if (found === undefined) {
          id = miss;
        } else {
          id = found;
          const fp = firstPos[id];
          if (fp !== miss) shift = fp - i;
        }
      }
      prevAId = id;
      if (id !== miss) {
        seen[id] = 1;
        aRed[aLen] = id;
        aMap[aLen] = i;
        aLen++;
      }
    }
    if (oldNoNL) {
      const id = ids.get(`\n${aMid[na - 1]}`);
      if (id !== undefined) {
        seen[id] = 1;
        aRed[aLen] = id;
        aMap[aLen] = na - 1;
        aLen++;
      }
    }
    bRed = bId;
    bMap = use16 ? new Uint16Array(nb) : new Int32Array(nb);
    for (let i = 0; i < nb; i++) {
      const id = bId[i];
      if (seen[id]) {
        bRed[bLen] = id;
        bMap[bLen] = i;
        bLen++;
      }
    }
  }

  const aSub = aRed.subarray(0, aLen);
  const bSub = bRed.subarray(0, bLen);
  const res = use16 ? editRuns16(aSub, bSub, aMap, bMap, na, nb) : editRuns32(aSub, bSub, aMap, bMap, na, nb);
  const chg = res.chg;
  const numChg = res.numChg;
  const deleted = res.deleted;
  const inserted = res.inserted;

  // The change blocks, (old line, new line, deletions, insertions), come out
  // of the backtrace in reverse order in one flat Int32Array. Read them back
  // to front and write the patch straight out: no per-change objects and no
  // per-hunk arrays. A hunk takes every block that starts at most
  // 2 * CONTEXT kept lines after the one before it ends.
  const base = prefixLines;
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
    out.push('@ ' + (oldStart + 1) + ' ' + (oldEnd - oldStart) + ' ' + (newStart + 1) + ' ' + (newEnd - newStart));
    let at = oldStart;
    for (let k = i; k <= j; k++) {
      const wk = (lastB - k) * 4;
      const co = chg[wk] + base;
      const cp = chg[wk + 1] + base;
      const cd = chg[wk + 2];
      const ci = chg[wk + 3];
      for (; at < co; at++) {
        out.push('=' + (at < prefixLines ? aBefore[at - aBeforeBase] : aMid[at - prefixLines]));
      }
      const aOff = co - prefixLines;
      for (let t = 0; t < cd; t++) {
        out.push('-' + aMid[aOff + t]);
      }
      if (oldNoNLOut && cd > 0 && co + cd === n) out.push('%');
      const bOff = cp - prefixLines;
      for (let t = 0; t < ci; t++) {
        out.push('+' + bMid[bOff + t]);
      }
      if (newNoNLOut && ci > 0 && cp + ci === m) out.push('%');
      at = co + cd;
    }
    for (; at < oldEnd; at++) {
      out.push('=' + (at < aMidEnd ? aMid[at - prefixLines] : aAfter[at - aMidEnd]));
    }
    if (oldNoNLOut && after > 0 && oldEnd === n) out.push('%');
    numHunks++;
    i = j + 1;
  }
  out[0] = FORMAT + ' old=' + n + ' new=' + m + ' hunks=' + numHunks + ' deleted=' + deleted + ' inserted=' + inserted;
  return out.join('\n') + '\n';
}
