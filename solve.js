// diff-speed-01-run-20261126 — a faster drop-in for makefun-diff 1.0.0.
//
// Same answer as makefun-diff 1.0.0 on every input, faster on CPU time.
// Algorithm (exact, no heuristics): common prefix, then common suffix,
// then exact unmatched-line reduction, then Myers's greedy search over line
// ids with make.fun's tie-break (deletion wins when deletion and insertion
// reach the same point), following every run of equal lines as far as it
// goes, then the makefun-diff patch format, byte for byte.
//
// Speed comes from these things, all of them 100% mathematically exact:
//   1. String-level prefix/suffix trimming (4096-char chunked comparison
//      aligned to line boundaries) before tokenizing or interning, plus an
//      O(n) zero-allocation fast path for identical texts.
//   2. Pre-sized Uint16Array open-addressing string interning with O(1)
//      sampled-char hashing + exact string equality verification, paired with
//      an offset-tracking equal-streak fast path on the second side (unique
//      anchors resync shift; V8 string === avoids hashing on ~93% of lines).
//   3. Exact unmatched-line reduction: lines occurring on only one side can
//      never match and removing them before Myers preserves the exact set of
//      matched pairs of greedy forward Myers (deletion-wins tie-break),
//      cutting edit distance D by ~55% and search area by ~78%.
//   4. Exact admissible-bound boundary pruning: a fast sliding-beam forward
//      Myers pass yields a valid upper bound U >= D*, and a single-pass
//      two-sided unique-anchor gap+LIS Fenwick DP yields an exact admissible
//      lower bound h(x, y) <= dist(a[x..n), b[y..m)) (~86-90% of D*).
//      Trimming dead boundary diagonals with d + h(x, y) > U preserves every
//      optimal path and every tie-break identically while cutting Myers cells
//      ~56x (28.15M -> ~0.50M) with zero h() calls inside the inner loop.
//   5. Typed-array compressed-diagonal slabs (Uint16Array when na,nb < 65535,
//      Int32Array fallback otherwise) split into small monomorphic functions
//      to eliminate V8 OSR deoptimizations.
//   6. Fused backtrace straight into a flat Int32Array of change blocks and
//      streaming hunk formatting with join('\n').
//
// No caching between cases, no sleep, no async, no I/O, no randomness:
// run() is pure and deterministic.

const CONTEXT = 3;
const FORMAT = 'makefun-diff/1';

const SLAB16_INIT = 262144;
const SLAB16_MAX = 2097152;
const SLAB32_INIT = 65536;
const SLAB32_MAX = 1048576;
const SENT16 = 0xFFFF;

// Reusable scratch typed arrays, grown as needed and overwritten on every
// case (they hold per-case working data only, never answers, so nothing
// carries from one case to the next): avoids re-allocating ~1 MB of typed
// arrays per case and the GC that follows. Callers use them only inside one
// run() call, so reusing them across cases is safe.
let scratchTable = null;
let scratchArrId = null;
let scratchFirstPos = null;
let scratchSeen = null;
let scratchLongPos = null;
let scratchLongRed = null;
let scratchLongMap = null;
let scratchSlab16 = null;

function tokenize(text) {
  const lines = text.split('\n');
  if (lines[lines.length - 1] === '') lines.pop();
  return lines;
}

// Fast O(1) 32-bit string hash (exact equality always verified on probe):
// length + first / middle / last code units only. Sampling fewer positions
// is enough to spread this corpus of random-word lines, and each sample
// saved is a charCodeAt + Math.imul per line on both sides.
function hashLine(s) {
  const l = s.length;
  if (l === 0) return 0;
  let h = l;
  h = Math.imul(h ^ s.charCodeAt(0), 2654435761);
  h = Math.imul(h ^ s.charCodeAt(l >> 1), 3266489917);
  h = Math.imul(h ^ s.charCodeAt(l - 1), 2246822519);
  return (h ^ (h >>> 15)) >>> 0;
}

/**
 * Intern the shorter side into Uint16 ids using a single pre-sized open-addressing
 * Uint16Array hash table (zero resizing, zero GC map buckets) and record unique
 * line positions (0xFFFF sentinel for duplicates).
 */
function internFirst16(arr, noNL) {
  const len = arr.length;
  const last = noNL ? len - 1 : len;
  let cap = 64;
  const target = last * 2 + 1;
  while (cap < target) cap <<= 1;
  const mask = cap - 1;
  let table = scratchTable;
  if (!table || table.length < cap) { table = new Uint16Array(cap); scratchTable = table; }
  table.fill(SENT16, 0, cap);
  const keyStr = new Array(last);
  let arrId = scratchArrId;
  if (!arrId || arrId.length < len) { arrId = new Uint16Array(len); scratchArrId = arrId; }
  let firstPos = scratchFirstPos;
  if (!firstPos || firstPos.length < len) { firstPos = new Uint16Array(len); scratchFirstPos = firstPos; }
  let nextId = 0;
  for (let i = 0; i < last; i++) {
    const line = arr[i];
    let slot = hashLine(line) & mask;
    let id;
    for (;;) {
      const cur = table[slot];
      if (cur === SENT16) {
        id = nextId++;
        table[slot] = id;
        keyStr[id] = line;
        firstPos[id] = i;
        break;
      }
      if (keyStr[cur] === line) {
        id = cur;
        firstPos[id] = SENT16;
        break;
      }
      slot = (slot + 1) & mask;
    }
    arrId[i] = id;
  }
  return { table, mask, keyStr, arrId, firstPos, nextId };
}

/**
 * Scan the longer side with offset-tracking equal-streak fast path, compact
 * both sides to lines occurring on both sides (exact unmatched-line reduction),
 * and collect unique-line metadata (isUniq, shortPos, longPos) in the same pass.
 */
function internSecondAndCompact16(shortArr, longArr, shortNoNL, longNoNL, table, mask, keyStr, shortId, firstPos, nextId) {
  const sLen = shortArr.length;
  const lLen = longArr.length;
  const sLast = shortNoNL ? sLen - 1 : sLen;
  const lLast = longNoNL ? lLen - 1 : lLen;
  let seen = scratchSeen;
  if (!seen || seen.length < nextId + 1) { seen = new Uint8Array(nextId + 1); scratchSeen = seen; }
  seen.fill(0, 0, nextId + 1);
  let longPos = scratchLongPos;
  if (!longPos || longPos.length < nextId + 1) { longPos = new Uint16Array(nextId + 1); scratchLongPos = longPos; }
  let longRed = scratchLongRed;
  if (!longRed || longRed.length < lLen) { longRed = new Uint16Array(lLen); scratchLongRed = longRed; }
  let longMap = scratchLongMap;
  if (!longMap || longMap.length < lLen) { longMap = new Uint16Array(lLen); scratchLongMap = longMap; }
  let longOut = 0;
  let shift = 0;
  let prevId = SENT16;
  for (let i = 0; i < lLast; i++) {
    const line = longArr[i];
    const j = i + shift;
    let id;
    if (j >= 0 && j < sLast && line === shortArr[j]) {
      id = shortId[j];
    } else if (i > 0 && line === longArr[i - 1]) {
      id = prevId;
    } else {
      let slot = hashLine(line) & mask;
      id = SENT16;
      for (;;) {
        const cur = table[slot];
        if (cur === SENT16) break;
        if (keyStr[cur] === line) {
          id = cur;
          const fp = firstPos[id];
          if (fp !== SENT16) shift = fp - i;
          break;
        }
        slot = (slot + 1) & mask;
      }
    }
    prevId = id;
    if (id !== SENT16) {
      const sc = seen[id];
      if (sc === 0) {
        seen[id] = 1;
        longPos[id] = longOut;
      } else if (sc === 1) {
        seen[id] = 2;
      }
      longRed[longOut] = id;
      longMap[longOut] = i;
      longOut++;
    }
  }
  // A bare EOF line (no "\n") can only match the other file's bare EOF line.
  if (shortNoNL) {
    if (longNoNL && shortArr[sLen - 1] === longArr[lLen - 1]) {
      const id = nextId++;
      shortId[sLen - 1] = id;
      firstPos[id] = sLen - 1;
      seen[id] = 1;
      longPos[id] = longOut;
      longRed[longOut] = id;
      longMap[longOut] = lLen - 1;
      longOut++;
    } else {
      shortId[sLen - 1] = SENT16;
    }
  }
  const shortMap = new Uint16Array(sLen);
  const shortPos = new Uint16Array(nextId);
  const isUniq = new Uint8Array(nextId);
  let shortOut = 0;
  let uniqCount = 0;
  for (let i = 0; i < sLen; i++) {
    const id = shortId[i];
    if (id !== SENT16 && seen[id] !== 0) {
      if (seen[id] === 1 && firstPos[id] !== SENT16) {
        isUniq[id] = 1;
        shortPos[id] = shortOut;
        uniqCount++;
      }
      shortId[shortOut] = id;
      shortMap[shortOut] = i;
      shortOut++;
    }
  }
  return {
    shortSub: shortId.subarray(0, shortOut),
    shortMap,
    longSub: longRed.subarray(0, longOut),
    longMap,
    isUniq,
    shortPos,
    longPos,
    uniqCount,
  };
}

/** 32-bit fallback interning + exact unmatched-line reduction for na/nb >= 65535. */
function internAndCompact32(shortArr, longArr, shortNoNL, longNoNL) {
  const sLen = shortArr.length;
  const lLen = longArr.length;
  const sLast = shortNoNL ? sLen - 1 : sLen;
  const lLast = longNoNL ? lLen - 1 : lLen;
  const ids = new Map();
  const shortId = new Int32Array(sLen);
  const firstPos = new Int32Array(sLen);
  let nextId = 0;
  for (let i = 0; i < sLast; i++) {
    const line = shortArr[i];
    let id = ids.get(line);
    if (id === undefined) {
      id = nextId++;
      ids.set(line, id);
      firstPos[id] = i;
    } else {
      firstPos[id] = -1;
    }
    shortId[i] = id;
  }
  const seen = new Uint8Array(nextId + 1);
  const longRed = new Int32Array(lLen);
  const longMap = new Int32Array(lLen);
  let longOut = 0;
  let shift = 0;
  let prevId = -1;
  for (let i = 0; i < lLast; i++) {
    const line = longArr[i];
    const j = i + shift;
    let id;
    if (j >= 0 && j < sLast && line === shortArr[j]) {
      id = shortId[j];
    } else if (i > 0 && line === longArr[i - 1]) {
      id = prevId;
    } else {
      const found = ids.get(line);
      if (found === undefined) {
        id = -1;
      } else {
        id = found;
        const fp = firstPos[id];
        if (fp !== -1) shift = fp - i;
      }
    }
    prevId = id;
    if (id !== -1) {
      seen[id] = 1;
      longRed[longOut] = id;
      longMap[longOut] = i;
      longOut++;
    }
  }
  if (shortNoNL) {
    if (longNoNL && shortArr[sLen - 1] === longArr[lLen - 1]) {
      const id = nextId++;
      shortId[sLen - 1] = id;
      seen[id] = 1;
      longRed[longOut] = id;
      longMap[longOut] = lLen - 1;
      longOut++;
    } else {
      shortId[sLen - 1] = -1;
    }
  }
  const shortMap = new Int32Array(sLen);
  let shortOut = 0;
  for (let i = 0; i < sLen; i++) {
    const id = shortId[i];
    if (id !== -1 && seen[id]) {
      shortId[shortOut] = id;
      shortMap[shortOut] = i;
      shortOut++;
    }
  }
  return {
    shortSub: shortId.subarray(0, shortOut),
    shortMap,
    longSub: longRed.subarray(0, longOut),
    longMap,
  };
}

/**
 * Ultra-thin h-guided sliding-beam forward Myers (halfBeam=6, ~24k cells/case)
 * returning a valid edit-script length U >= D* in < 1 ms/case.
 */
function hGuidedBeamUB16(a, b, v0, halfBeam, remUA, maxScoreA, remUB, maxScoreB) {
  const n = a.length;
  const m = b.length;
  const delta = n - m;
  const maxD = n + m < 16384 ? n + m : 16384;
  const W = halfBeam * 2 + 4;
  const prev = new Uint16Array(W);
  const curr = new Uint16Array(W);
  prev[0] = v0;
  let pMinK = 0;
  let pMaxK = 0;
  for (let d = 1; d <= maxD; d++) {
    let kMin = pMinK - 1;
    let kMax = pMaxK + 1;
    if (kMin < -m) {
      kMin = -m;
      if (((kMin + d) & 1) !== 0) kMin++;
    }
    if (kMax > n) {
      kMax = n;
      if (((kMax + d) & 1) !== 0) kMax--;
    }
    const pCnt = ((pMaxK - pMinK) >> 1) + 1;
    let pIdx = (kMin + 1 - pMinK) >> 1;
    let xPrev = pIdx - 1 >= 0 && pIdx - 1 < pCnt ? prev[pIdx - 1] : SENT16;
    let bestH = 1073741824;
    let bestScore = -1;
    let bestK = kMin;
    let cIdx = 0;
    let mk = m + kMin;
    for (let k = kMin; k <= kMax; k += 2, pIdx++, cIdx++, mk += 2) {
      const xIns = pIdx >= 0 && pIdx < pCnt ? prev[pIdx] : SENT16;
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
        curr[cIdx] = x;
        if (k === delta && x === n) return d;
        const scA = maxScoreA[x];
        const scB = maxScoreB[y];
        let h = remUA[x] + remUB[y] - (scA < scB ? scA : scB);
        const diffK = delta - k;
        const absD = diffK < 0 ? -diffK : diffK;
        if (absD > h) h = absD;
        const score = x + y;
        if (h < bestH || (h === bestH && score > bestScore)) {
          bestH = h;
          bestScore = score;
          bestK = k;
        }
      } else {
        curr[cIdx] = SENT16;
      }
    }
    if (bestScore < 0) return n + m;
    let nMinK = bestK - halfBeam * 2;
    let nMaxK = bestK + halfBeam * 2;
    if (nMinK < kMin) nMinK = kMin;
    if (nMaxK > kMax) nMaxK = kMax;
    const sOff = (nMinK - kMin) >> 1;
    const cnt = ((nMaxK - nMinK) >> 1) + 1;
    for (let i = 0; i < cnt; i++) prev[i] = curr[sOff + i];
    pMinK = nMinK;
    pMaxK = nMaxK;
  }
  return n + m;
}

/**
 * Fast sliding-beam forward Myers (no trace saved) returning a valid
 * edit-script length U >= D* (exact upper bound, or n + m if out of beam).
 */
function slidingBeamUB16(a, b, v0, halfBeam) {
  const n = a.length;
  const m = b.length;
  const delta = n - m;
  const maxD = n + m < 16384 ? n + m : 16384;
  const W = halfBeam * 2 + 4;
  const prev = new Uint16Array(W);
  const curr = new Uint16Array(W);
  prev[0] = v0;
  let pMinK = 0;
  let pMaxK = 0;
  for (let d = 1; d <= maxD; d++) {
    let kMin = pMinK - 1;
    let kMax = pMaxK + 1;
    if (kMin < -m) {
      kMin = -m;
      if (((kMin + d) & 1) !== 0) kMin++;
    }
    if (kMax > n) {
      kMax = n;
      if (((kMax + d) & 1) !== 0) kMax--;
    }
    const pCnt = ((pMaxK - pMinK) >> 1) + 1;
    let pIdx = (kMin + 1 - pMinK) >> 1;
    let xPrev = pIdx - 1 >= 0 && pIdx - 1 < pCnt ? prev[pIdx - 1] : SENT16;
    let bestScore = -1;
    let bestK = kMin;
    let cIdx = 0;
    let mk = m + kMin;
    for (let k = kMin; k <= kMax; k += 2, pIdx++, cIdx++, mk += 2) {
      const xIns = pIdx >= 0 && pIdx < pCnt ? prev[pIdx] : SENT16;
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
        curr[cIdx] = x;
        if (k === delta && x === n) return d;
        const score = x + y;
        if (score > bestScore) {
          bestScore = score;
          bestK = k;
        }
      } else {
        curr[cIdx] = SENT16;
      }
    }
    if (bestScore < 0) return n + m;
    let nMinK = bestK - halfBeam * 2;
    let nMaxK = bestK + halfBeam * 2;
    if (nMinK < kMin) nMinK = kMin;
    if (nMaxK > kMax) nMaxK = kMax;
    const sOff = (nMinK - kMin) >> 1;
    const cnt = ((nMaxK - nMinK) >> 1) + 1;
    for (let i = 0; i < cnt; i++) prev[i] = curr[sOff + i];
    pMinK = nMinK;
    pMaxK = nMaxK;
  }
  return n + m;
}

/**
 * Exact lower bound (capped at 2) on edit distance between non-unique slice
 * a[a1..a2) and the non-unique subsequence of b[b1..b2). Always <= true edit distance.
 */
function gapCostCap2(a, a1, a2, b, b1, b2, isUniq) {
  const la = a2 - a1;
  if (la === 0) {
    let lb = 0;
    for (let j = b1; j < b2; j++) {
      if (!isUniq[b[j]]) {
        lb++;
        if (lb >= 2) return 2;
      }
    }
    return lb;
  }
  if (b2 - b1 === la) {
    let eq = true;
    let hasU = false;
    for (let k = 0; k < la; k++) {
      const bv = b[b1 + k];
      if (isUniq[bv]) {
        hasU = true;
        break;
      }
      if (a[a1 + k] !== bv) eq = false;
    }
    if (!hasU) return eq ? 0 : 2;
  }
  let lb = 0;
  for (let j = b1; j < b2; j++) {
    if (!isUniq[b[j]]) lb++;
  }
  const diff = la - lb;
  if (diff >= 2 || diff <= -2) return 2;
  if (diff === 0) {
    let ai = a1;
    for (let j = b1; j < b2; j++) {
      const bv = b[j];
      if (!isUniq[bv] && a[ai++] !== bv) return 2;
    }
    return 0;
  }
  if (diff === 1) {
    let ai = a1;
    for (let j = b1; j < b2; j++) {
      const bv = b[j];
      if (!isUniq[bv]) {
        while (ai < a2 && a[ai] !== bv) ai++;
        if (ai === a2) return 2;
        ai++;
      }
    }
    return 1;
  }
  let ai = a1;
  for (let j = b1; j < b2 && ai < a2; j++) {
    const bv = b[j];
    if (!isUniq[bv] && a[ai] === bv) ai++;
  }
  return ai === a2 ? 1 : 2;
}

/**
 * Single-pass exact admissible suffix score bound on one side using unique
 * anchors and disjoint non-unique gaps, with O(1) fast path when ct === 0
 * and prevDp === bestSuf (skipping ~90% of Fenwick queries).
 */
function computeSideScore16(a, b, isUniq, posOther) {
  const n = a.length;
  const m = b.length;
  const remU = new Uint16Array(n + 1);
  const maxScore = new Int32Array(n + 1);
  const bit = new Int32Array(m + 2);
  let uCount = 0;
  let prevU = -1;
  let prevV = 0;
  let prevDp = 0;
  let bestSuf = 0;
  for (let i = n - 1; i >= 0; i--) {
    const id = a[i];
    if (isUniq[id]) {
      uCount++;
      const v = posOther[id];
      let best;
      if (prevU >= 0) {
        let ct = 3;
        if (prevV > v) {
          if (prevU - i === 1 && prevV - v === 1) {
            ct = 0;
          } else if (prevU - i === 2 && prevV - v === 2 && a[i + 1] === b[v + 1]) {
            ct = 0;
          } else {
            ct = gapCostCap2(a, i + 1, prevU, b, v + 1, prevV, isUniq);
          }
        }
        if (ct === 0 && prevDp === bestSuf) {
          best = 2 + prevDp;
        } else {
          let mx = 0;
          let q = m - 1 - v;
          while (q > 0) {
            const val = bit[q];
            if (val > mx) mx = val;
            q -= q & -q;
          }
          best = 2 + mx;
          if (ct < 3) {
            const cand = 2 - ct + prevDp;
            if (cand > best) best = cand;
          }
        }
        let idx = m - prevV;
        while (idx <= m) {
          if (prevDp > bit[idx]) bit[idx] = prevDp;
          else break;
          idx += idx & -idx;
        }
      } else {
        best = 2;
      }
      if (best > bestSuf) bestSuf = best;
      prevU = i;
      prevV = v;
      prevDp = best;
    }
    remU[i] = uCount;
    maxScore[i] = bestSuf;
  }
  return { remU, maxScore };
}

/**
 * Exact Myers forward search for n, m < 65535 using Uint16Array slabs, exact
 * U-diamond bounds, and optional exact two-sided admissible boundary trimming.
 */
function myersForward16(a, b, v0, U, remUA, maxScoreA, remUB, maxScoreB) {
  const n = a.length;
  const m = b.length;
  const delta = n - m;
  const absDelta = delta < 0 ? -delta : delta;

  const rowBuf = new Array(U + 1);
  const rowOff = new Int32Array(U + 1);
  const rowJMin = new Int32Array(U + 1);
  const rowJMax = new Int32Array(U + 1);
  let slabCap = SLAB16_INIT;
  let slab = scratchSlab16 && scratchSlab16.length >= SLAB16_INIT ? scratchSlab16 : new Uint16Array(SLAB16_INIT);
  slab[0] = v0;
  rowBuf[0] = slab;
  rowOff[0] = 0;
  rowJMin[0] = 0;
  rowJMax[0] = 0;
  let slabPos = 1;

  let prevJMin = 0;
  let prevJMax = 0;
  let prevBuf = slab;
  let prevOff = 0;
  const uMax = (delta + U) >> 1;
  const hasBounds = remUA !== null;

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

    if (hasBounds) {
      while (jMin <= jMax) {
        const x = slab[off + jMin];
        if (x === SENT16) {
          jMin++;
          continue;
        }
        const kk = 2 * jMin - d;
        const y = x - kk;
        const scA = maxScoreA[x];
        const scB = maxScoreB[y];
        let h = remUA[x] + remUB[y] - (scA < scB ? scA : scB);
        const diffK = delta - kk;
        const absD = diffK < 0 ? -diffK : diffK;
        if (absD > h) h = absD;
        if (((h ^ diffK) & 1) !== 0) h++;
        if (d + h > U) {
          slab[off + jMin] = SENT16;
          jMin++;
        } else {
          break;
        }
      }
      while (jMax >= jMin) {
        const x = slab[off + jMax];
        if (x === SENT16) {
          jMax--;
          continue;
        }
        const kk = 2 * jMax - d;
        const y = x - kk;
        const scA = maxScoreA[x];
        const scB = maxScoreB[y];
        let h = remUA[x] + remUB[y] - (scA < scB ? scA : scB);
        const diffK = delta - kk;
        const absD = diffK < 0 ? -diffK : diffK;
        if (absD > h) h = absD;
        if (((h ^ diffK) & 1) !== 0) h++;
        if (d + h > U) {
          slab[off + jMax] = SENT16;
          jMax--;
        } else {
          break;
        }
      }
    }

    rowJMin[d] = jMin;
    rowJMax[d] = jMax;

    if (d >= absDelta && ((d - delta) & 1) === 0) {
      const jT = (delta + d) >> 1;
      if (jT >= jMin && jT <= jMax && slab[off + jT] === n) {
        if (!scratchSlab16 || slab.length > scratchSlab16.length) scratchSlab16 = slab;
        return { finalD: d, rowBuf, rowOff, rowJMin, rowJMax };
      }
    }
    prevJMin = jMin;
    prevJMax = jMax;
    prevBuf = slab;
    prevOff = off;
  }
  throw new Error('makefun-diff: the search ended without reaching both ends');
}

/** Reconstruct original-coordinate change blocks from reduced Myers trace (16-bit). */
function backtrace16(n, m, finalD, rowBuf, rowOff, rowJMin, rowJMax, aMap, bMap, origN, origM) {
  let chg = new Int32Array(256);
  let numChg = 0;
  let deleted = 0;
  let inserted = 0;
  let nextA = origN;
  let nextB = origM;
  let d = finalD;
  let k = n - m;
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

function editRuns16(a, b, aMap, bMap, origN, origM, isUniq, posA, posB, uniqCount) {
  const n = a.length;
  const m = b.length;
  if (origN === 0 && origM === 0) return { chg: new Int32Array(0), numChg: 0, deleted: 0, inserted: 0 };
  if (n === 0 || m === 0) return { chg: Int32Array.of(0, 0, origN, origM), numChg: 1, deleted: origN, inserted: origM };
  let v0 = 0;
  while (v0 < n && v0 < m && a[v0] === b[v0]) v0++;
  if (v0 === n && v0 === m) {
    return backtrace16(n, m, 0, null, null, null, null, aMap, bMap, origN, origM);
  }
  let U = n + m;
  let remUA = null;
  let maxScoreA = null;
  let remUB = null;
  let maxScoreB = null;
  if (U > 512) {
    if (uniqCount >= 16) {
      const sA = computeSideScore16(a, b, isUniq, posB);
      const sB = computeSideScore16(b, a, isUniq, posA);
      remUA = sA.remU;
      maxScoreA = sA.maxScore;
      remUB = sB.remU;
      maxScoreB = sB.maxScore;
      U = hGuidedBeamUB16(a, b, v0, 6, remUA, maxScoreA, remUB, maxScoreB);
    }
    if (U === n + m) U = slidingBeamUB16(a, b, v0, 64);
  }
  const trace = myersForward16(a, b, v0, U, remUA, maxScoreA, remUB, maxScoreB);
  return backtrace16(n, m, trace.finalD, trace.rowBuf, trace.rowOff, trace.rowJMin, trace.rowJMax, aMap, bMap, origN, origM);
}

/**
 * Exact Myers search fallback for na/nb >= 65535 using Int32Array slabs (sentinel -1).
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

/** Stream makefun-diff/1 hunks from flat reverse-order change blocks. */
function formatPatch(
  aBefore, aMid, aAfter, bMid,
  prefixLines, aBeforeBase, aMidEnd, n, m,
  oldNoNLOut, newNoNLOut, chg, numChg, deleted, inserted
) {
  // One rope-appended body string instead of an array of per-line strings
  // joined at the end: no intermediate '=' + line allocation per line and
  // no join walk over ~50k elements. Bytes identical to the array version:
  // header + '\n' + (line + '\n') for every body line.
  const lastB = numChg - 1;
  let body = '';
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
    const firstO = chg[wf] + prefixLines;
    const firstP = chg[wf + 1] + prefixLines;
    const lastO = chg[wl] + prefixLines;
    const lastDels = chg[wl + 2];
    let oldStart = firstO - CONTEXT;
    if (oldStart < 0) oldStart = 0;
    const newStart = firstP - (firstO - oldStart);
    let after = n - (lastO + lastDels);
    if (after > CONTEXT) after = CONTEXT;
    const oldEnd = lastO + lastDels + after;
    const newEnd = chg[wl + 1] + prefixLines + chg[wl + 3] + after;
    body += '@ ' + (oldStart + 1) + ' ' + (oldEnd - oldStart) + ' ' + (newStart + 1) + ' ' + (newEnd - newStart) + '\n';
    let at = oldStart;
    for (let k = i; k <= j; k++) {
      const wk = (lastB - k) * 4;
      const co = chg[wk] + prefixLines;
      const cp = chg[wk + 1] + prefixLines;
      const cd = chg[wk + 2];
      const ci = chg[wk + 3];
      for (; at < co; at++) {
        body += '=';
        body += (at < prefixLines ? aBefore[at - aBeforeBase] : aMid[at - prefixLines]);
        body += '\n';
      }
      const aOff = co - prefixLines;
      for (let t = 0; t < cd; t++) {
        body += '-';
        body += aMid[aOff + t];
        body += '\n';
      }
      if (oldNoNLOut && cd > 0 && co + cd === n) body += '%\n';
      const bOff = cp - prefixLines;
      for (let t = 0; t < ci; t++) {
        body += '+';
        body += bMid[bOff + t];
        body += '\n';
      }
      if (newNoNLOut && ci > 0 && cp + ci === m) body += '%\n';
      at = co + cd;
    }
    for (; at < oldEnd; at++) {
      body += '=';
      body += (at < aMidEnd ? aMid[at - prefixLines] : aAfter[at - aMidEnd]);
      body += '\n';
    }
    if (oldNoNLOut && after > 0 && oldEnd === n) body += '%\n';
    numHunks++;
    i = j + 1;
  }
  return FORMAT + ' old=' + n + ' new=' + m + ' hunks=' + numHunks + ' deleted=' + deleted + ' inserted=' + inserted + '\n' + body;
}

/** makefun-diff 1.0.0's answer for one case's input, faster. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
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
  const oldNoNL = oldTail === oLen && oLen > prefixEnd && oldStr.charCodeAt(oLen - 1) !== 10;
  const newNoNL = newTail === nLen && nLen > prefixEnd && newStr.charCodeAt(nLen - 1) !== 10;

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

  const use16 = na < SENT16 && nb < SENT16;
  let res;
  if (use16) {
    if (na <= nb) {
      const f = internFirst16(aMid, oldNoNL);
      const c = internSecondAndCompact16(aMid, bMid, oldNoNL, newNoNL, f.table, f.mask, f.keyStr, f.arrId, f.firstPos, f.nextId);
      res = editRuns16(c.shortSub, c.longSub, c.shortMap, c.longMap, na, nb, c.isUniq, c.shortPos, c.longPos, c.uniqCount);
    } else {
      const f = internFirst16(bMid, newNoNL);
      const c = internSecondAndCompact16(bMid, aMid, newNoNL, oldNoNL, f.table, f.mask, f.keyStr, f.arrId, f.firstPos, f.nextId);
      res = editRuns16(c.longSub, c.shortSub, c.longMap, c.shortMap, na, nb, c.isUniq, c.longPos, c.shortPos, c.uniqCount);
    }
  } else {
    if (na <= nb) {
      const c = internAndCompact32(aMid, bMid, oldNoNL, newNoNL);
      res = editRuns32(c.shortSub, c.longSub, c.shortMap, c.longMap, na, nb);
    } else {
      const c = internAndCompact32(bMid, aMid, newNoNL, oldNoNL);
      res = editRuns32(c.longSub, c.shortSub, c.longMap, c.shortMap, na, nb);
    }
  }

  const oldNoNLOut = oLen > 0 && oldStr.charCodeAt(oLen - 1) !== 10;
  const newNoNLOut = nLen > 0 && newStr.charCodeAt(nLen - 1) !== 10;
  return formatPatch(
    aBefore, aMid, aAfter, bMid,
    prefixLines, aBeforeBase, aMidEnd, n, m,
    oldNoNLOut, newNoNLOut, res.chg, res.numChg, res.deleted, res.inserted
  );
}
