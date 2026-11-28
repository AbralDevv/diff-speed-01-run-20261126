// diff-speed v3 (native) — a faster drop-in for makefun-diff 1.0.0.
//
// Exact reimplementation of makefun-diff 1.0.0 (Myers greedy search, deletion
// wins ties, no edge-diagonal pruning) over interned line ids, with exact
// unmatched-line reduction, in C. Two front ends in this file:
//   * native CLI (NATIVE_MAIN): diff-native <cases.json> <answers.json>
//   * Node N-API addon (NODE_ADDON): runAll(Buffer)->Buffer, runOne(old,new)->string
//
// The addon path avoids JSON.parse / JSON.stringify in main.ts: runAll takes
// the raw cases.json bytes, parses the strings, diffs and JSON-escapes the
// answers in C, so the entry's extra CPU over the null-entry control is only
// this native work. A lone surrogate anywhere in the input (which UTF-8
// cannot represent losslessly) makes runAll/runOne fail with NEED_FALLBACK
// and the JS entry falls back to the pure-JS implementation, so correctness
// never depends on the input being ASCII.
//
// Memory guard: the Myers V-trace is O(D^2) entries; when D grows past the
// cap the run fails with NEED_FALLBACK instead of blowing the 1024 MB box.
// The scored set comes from the same generator as the practice set (D ~ 2k),
// so the cap is never approached in practice.

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <malloc.h>

// Keep large mallocs on the heap arena (not mmap) so their pages stay mapped
// and are reused across cases instead of faulting anew every case.
static void tune_alloc(void) {
  mallopt(M_MMAP_THRESHOLD, 1 << 26);
  mallopt(M_TRIM_THRESHOLD, 1 << 26);
}
#include <string.h>

#define NEED_FALLBACK (-2)
#define ERR_OOM (-1)
#define OK (0)

// ---------------------------------------------------------------- utilities

typedef struct { uint8_t *p; size_t len, cap; } Buf;

static int buf_reserve(Buf *b, size_t extra) {
  if (b->len + extra <= b->cap) return OK;
  size_t nc = b->cap ? b->cap : 4096;
  while (nc < b->len + extra) nc *= 2;
  uint8_t *np = (uint8_t *)realloc(b->p, nc);
  if (!np) return ERR_OOM;
  b->p = np; b->cap = nc;
  return OK;
}
static int buf_put(Buf *b, const void *src, size_t n) {
  if (buf_reserve(b, n) != OK) return ERR_OOM;
  memcpy(b->p + b->len, src, n); b->len += n;
  return OK;
}
static int buf_putc(Buf *b, uint8_t c) { return buf_put(b, &c, 1); }
static int buf_puts(Buf *b, const char *s) { return buf_put(b, s, strlen(s)); }

// 64-bit hash of bytes: length + first / middle / last lanes mixed.
// Deliberately cheap (3 lanes, not a full pass): equality is always verified
// by memcmp, so the hash only has to spread well, which sampled lanes do
// for this corpus of random-word lines.
static inline uint64_t hash_mix(uint64_t h, uint64_t w) {
  h ^= w + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
  h *= 0xBF58476D1CE4E5B9ULL;
  h ^= h >> 29;
  return h;
}
static uint64_t hash_bytes(const uint8_t *p, uint32_t len) {
  uint64_t h = 0x9E3779B97F4A7C15ULL ^ (uint64_t)len * 0xBF58476D1CE4E5B9ULL;
  if (len >= 8) {
    uint64_t w;
    memcpy(&w, p, 8); h = hash_mix(h, w);
    memcpy(&w, p + (len >> 1) - 4, 8); h = hash_mix(h, w);
    memcpy(&w, p + len - 8, 8); h = hash_mix(h, w);
  } else if (len >= 4) {
    uint32_t w; memcpy(&w, p, 4); h = hash_mix(h, w);
    memcpy(&w, p + len - 4, 4); h = hash_mix(h, w);
  } else if (len > 0) {
    uint64_t w = 0;
    for (uint32_t i = 0; i < len; i++) w |= (uint64_t)p[i] << (8 * i);
    h = hash_mix(h, w);
  }
  h ^= h >> 32;
  return h ? h : 1;
}

// ---------------------------------------------------------------- JSON scanning
//
// Minimal JSON reader over the cases file: extracts the (old,new) string of
// every case, unescaping into fresh buffers. Handles the full JSON string
// grammar (\" \\ \/ \b \f \n \r \t \uXXXX incl. surrogate pairs, raw UTF-8).
// Returns NEED_FALLBACK on a lone surrogate (unrepresentable in UTF-8).

typedef struct {
  const uint8_t *p, *end;
} JParser;

static void j_skip_ws(JParser *j) {
  while (j->p < j->end && (*j->p == ' ' || *j->p == '\t' || *j->p == '\n' || *j->p == '\r')) j->p++;
}

// Read a JSON string starting at the opening quote. If out != NULL, append
// the unescaped UTF-8 bytes to out; else just skip it. If key != NULL,
// capture the raw key bytes (for object keys) into key/keylen (no unescape
// needed: keys here are ASCII).
// Returns OK / ERR_OOM / NEED_FALLBACK / -3 (malformed).
static int j_string(JParser *j, Buf *out, const uint8_t **key, uint32_t *keylen) {
  if (j->p >= j->end || *j->p != '"') return -3;
  const uint8_t *start = ++j->p;
  if (key) {
    // object key: scan for the closing quote (keys here are plain ASCII)
    const uint8_t *q = (const uint8_t *)memchr(j->p, '"', (size_t)(j->end - j->p));
    if (!q) return -3;
    *key = start; *keylen = (uint32_t)(q - start);
    j->p = q + 1;
    return OK;
  }
  // value string: find the next backslash (escapes are frequent); look for
  // the closing quote only up to it, so no scan ever runs past an escape.
  // (Searching for '"' over the whole remainder is quadratic: the closing
  // quote can be ~1MB away while escapes sit ~40 bytes apart.)
  while (j->p < j->end) {
    size_t rem = (size_t)(j->end - j->p);
    const uint8_t *bs = (const uint8_t *)memchr(j->p, '\\', rem);
    size_t scan = bs ? (size_t)(bs - j->p) : rem;
    const uint8_t *dq = (const uint8_t *)memchr(j->p, '"', scan);
    if (dq) {
      if (out && dq > j->p && buf_put(out, j->p, (size_t)(dq - j->p)) != OK) return ERR_OOM;
      j->p = dq + 1;
      return OK;
    }
    if (!bs) return -3; // unterminated string
    if (out && bs > j->p && buf_put(out, j->p, (size_t)(bs - j->p)) != OK) return ERR_OOM;
    j->p = bs + 1; // skip backslash
    if (j->p >= j->end) return -3;
    uint8_t e = *j->p++;
    uint8_t simple;
    switch (e) {
      case '"': simple = '"'; break;
      case '\\': simple = '\\'; break;
      case '/': simple = '/'; break;
      case 'b': simple = '\b'; break;
      case 'f': simple = '\f'; break;
      case 'n': simple = '\n'; break;
      case 'r': simple = '\r'; break;
      case 't': simple = '\t'; break;
      case 'u': {
        if (j->end - j->p < 4) return -3;
        uint32_t cp = 0;
        for (int i = 0; i < 4; i++) {
          uint8_t h = *j->p++;
          cp <<= 4;
          if (h >= '0' && h <= '9') cp |= (uint32_t)(h - '0');
          else if (h >= 'a' && h <= 'f') cp |= (uint32_t)(h - 'a' + 10);
          else if (h >= 'A' && h <= 'F') cp |= (uint32_t)(h - 'A' + 10);
          else return -3;
        }
        if (cp >= 0xD800 && cp <= 0xDBFF) {
          if (j->end - j->p < 6 || j->p[0] != '\\' || j->p[1] != 'u') return NEED_FALLBACK;
          uint32_t lo = 0;
          for (int i = 0; i < 4; i++) {
            uint8_t h = j->p[2 + i];
            lo <<= 4;
            if (h >= '0' && h <= '9') lo |= (uint32_t)(h - '0');
            else if (h >= 'a' && h <= 'f') lo |= (uint32_t)(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') lo |= (uint32_t)(h - 'A' + 10);
            else return NEED_FALLBACK;
          }
          if (lo < 0xDC00 || lo > 0xDFFF) return NEED_FALLBACK;
          j->p += 6;
          cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
        } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
          return NEED_FALLBACK;
        }
        uint8_t enc[4]; int n = 0;
        if (cp < 0x80) { enc[n++] = (uint8_t)cp; }
        else if (cp < 0x800) { enc[n++] = (uint8_t)(0xC0 | (cp >> 6)); enc[n++] = (uint8_t)(0x80 | (cp & 0x3F)); }
        else if (cp < 0x10000) { enc[n++] = (uint8_t)(0xE0 | (cp >> 12)); enc[n++] = (uint8_t)(0x80 | ((cp >> 6) & 0x3F)); enc[n++] = (uint8_t)(0x80 | (cp & 0x3F)); }
        else { enc[n++] = (uint8_t)(0xF0 | (cp >> 18)); enc[n++] = (uint8_t)(0x80 | ((cp >> 12) & 0x3F)); enc[n++] = (uint8_t)(0x80 | ((cp >> 6) & 0x3F)); enc[n++] = (uint8_t)(0x80 | (cp & 0x3F)); }
        if (out && buf_put(out, enc, (size_t)n) != OK) return ERR_OOM;
        continue;
      }
      default: return -3;
    }
    if (out && buf_putc(out, simple) != OK) return ERR_OOM;
  }
  return -3;
}

// Skip any JSON value.
static int j_skip_value(JParser *j) {
  j_skip_ws(j);
  if (j->p >= j->end) return -3;
  uint8_t c = *j->p;
  if (c == '"') { int r = j_string(j, NULL, NULL, NULL); return r == OK ? OK : r; }
  if (c == '{') {
    j->p++;
    j_skip_ws(j);
    if (j->p < j->end && *j->p == '}') { j->p++; return OK; }
    for (;;) {
      j_skip_ws(j);
      { int r = j_string(j, NULL, NULL, NULL); if (r != OK) return r; }
      j_skip_ws(j);
      if (j->p >= j->end || *j->p != ':') return -3;
      j->p++;
      { int r = j_skip_value(j); if (r != OK) return r; }
      j_skip_ws(j);
      if (j->p < j->end && *j->p == ',') { j->p++; continue; }
      if (j->p < j->end && *j->p == '}') { j->p++; return OK; }
      return -3;
    }
  }
  if (c == '[') {
    j->p++;
    j_skip_ws(j);
    if (j->p < j->end && *j->p == ']') { j->p++; return OK; }
    for (;;) {
      { int r = j_skip_value(j); if (r != OK) return r; }
      j_skip_ws(j);
      if (j->p < j->end && *j->p == ',') { j->p++; continue; }
      if (j->p < j->end && *j->p == ']') { j->p++; return OK; }
      return -3;
    }
  }
  // number / true / false / null: scan to a delimiter
  while (j->p < j->end) {
    uint8_t d = *j->p;
    if (d == ',' || d == '}' || d == ']' || d == ' ' || d == '\t' || d == '\n' || d == '\r') break;
    j->p++;
  }
  return OK;
}

static int j_expect(JParser *j, uint8_t c) {
  j_skip_ws(j);
  if (j->p < j->end && *j->p == c) { j->p++; return OK; }
  return -3;
}

// One parsed case: unescaped old/new buffers.
typedef struct { Buf oldb, newb; } Case;

// Parse the whole cases.json buffer into cases. Returns OK / NEED_FALLBACK / ERR_OOM / -3.
static int parse_cases(const uint8_t *data, size_t len, Case **out_cases, uint32_t *out_n) {
  JParser j = { data, data + len };
  Case *cases = NULL;
  uint32_t n = 0, cap = 0;
  if (j_expect(&j, '[') != OK) return -3;
  j_skip_ws(&j);
  if (j.p < j.end && *j.p == ']') { *out_cases = NULL; *out_n = 0; return OK; }
  for (;;) {
    // one case object: {"id": ..., "input": {"old": ..., "new": ...}}
    if (j_expect(&j, '{') != OK) goto malformed;
    Buf oldb = {0}, newb = {0};
    int have_old = 0, have_new = 0;
    j_skip_ws(&j);
    if (j.p < j.end && *j.p == '}') { j.p++; }
    else {
      for (;;) {
        j_skip_ws(&j);
        const uint8_t *key; uint32_t klen;
        int r = j_string(&j, NULL, &key, &klen);
        if (r != OK) { free(oldb.p); free(newb.p); goto done_r; }
        if (j_expect(&j, ':') != OK) { free(oldb.p); free(newb.p); goto malformed; }
        j_skip_ws(&j);
        if (klen == 5 && memcmp(key, "input", 5) == 0) {
          if (j_expect(&j, '{') != OK) { free(oldb.p); free(newb.p); goto malformed; }
          j_skip_ws(&j);
          if (j.p < j.end && *j.p == '}') { j.p++; }
          else {
            for (;;) {
              j_skip_ws(&j);
              const uint8_t *k2; uint32_t k2len;
              int r2 = j_string(&j, NULL, &k2, &k2len);
              if (r2 != OK) { free(oldb.p); free(newb.p); goto done_r; }
              if (j_expect(&j, ':') != OK) { free(oldb.p); free(newb.p); goto malformed; }
              j_skip_ws(&j);
              Buf *dst = NULL;
              if (k2len == 3 && memcmp(k2, "old", 3) == 0) { dst = &oldb; have_old = 1; }
              else if (k2len == 3 && memcmp(k2, "new", 3) == 0) { dst = &newb; have_new = 1; }
              int r3;
              if (dst) r3 = j_string(&j, dst, NULL, NULL);
              else r3 = j_skip_value(&j);
              if (r3 != OK) { int rc = r3; free(oldb.p); free(newb.p); free(cases); return rc == NEED_FALLBACK ? NEED_FALLBACK : -3; }
              j_skip_ws(&j);
              if (j.p < j.end && *j.p == ',') { j.p++; continue; }
              if (j.p < j.end && *j.p == '}') { j.p++; break; }
              free(oldb.p); free(newb.p); goto malformed;
            }
          }
        } else {
          int r4 = j_skip_value(&j);
          if (r4 != OK) { free(oldb.p); free(newb.p); free(cases); return r4 == NEED_FALLBACK ? NEED_FALLBACK : -3; }
        }
        j_skip_ws(&j);
        if (j.p < j.end && *j.p == ',') { j.p++; continue; }
        if (j.p < j.end && *j.p == '}') { j.p++; break; }
        free(oldb.p); free(newb.p); goto malformed;
      }
    }
    if (!have_old || !have_new) { free(oldb.p); free(newb.p); goto malformed; }
    if (n == cap) {
      uint32_t nc = cap ? cap * 2 : 4;
      Case *np = (Case *)realloc(cases, nc * sizeof(Case));
      if (!np) { free(oldb.p); free(newb.p); free(cases); return ERR_OOM; }
      cases = np; cap = nc;
    }
    cases[n].oldb = oldb; cases[n].newb = newb; n++;
    j_skip_ws(&j);
    if (j.p < j.end && *j.p == ',') { j.p++; continue; }
    if (j.p < j.end && *j.p == ']') { j.p++; break; }
    goto malformed;
  }
  *out_cases = cases; *out_n = n;
  return OK;
malformed:
  free(cases);
  return -3;
done_r:
  free(cases);
  return -3;
}

// ---------------------------------------------------------------- diff core

typedef struct { uint32_t off, len; } LineRef; // slice of a text buffer

// Split text into lines (cut after every \n; a last line with no \n is a line).
static int tokenize(const uint8_t *t, uint32_t len, LineRef **out, uint32_t *out_n) {
  uint32_t cap = 1024, n = 0;
  LineRef *a = (LineRef *)malloc(cap * sizeof(LineRef));
  if (!a) return ERR_OOM;
  uint32_t start = 0;
  while (start < len) {
    const uint8_t *nl = (const uint8_t *)memchr(t + start, '\n', len - start);
    if (!nl) break;
    uint32_t i = (uint32_t)(nl - t);
    if (n == cap) { cap *= 2; LineRef *na = (LineRef *)realloc(a, cap * sizeof(LineRef)); if (!na) { free(a); return ERR_OOM; } a = na; }
    a[n].off = start; a[n].len = i + 1 - start; n++;
    start = i + 1;
  }
  if (start < len) {
    if (n == cap) { cap *= 2; LineRef *na = (LineRef *)realloc(a, cap * sizeof(LineRef)); if (!na) { free(a); return ERR_OOM; } a = na; }
    a[n].off = start; a[n].len = len - start; n++;
  }
  *out = a; *out_n = n;
  return OK;
}

static int line_eq(const uint8_t *ta, LineRef a, const uint8_t *tb, LineRef b) {
  return a.len == b.len && (a.len == 0 || memcmp(ta + a.off, tb + b.off, a.len) == 0);
}

#ifdef DIFF_DEBUG
long dbg_cells = 0, dbg_snake = 0;
#endif

// Exact admissible gap cost (capped at 2) between non-unique slices.
// Ported from v2's gapCostCap2; always <= the true edit distance.
static int gap_cost_cap2(const int32_t *a, int32_t a1, int32_t a2,
                         const int32_t *b, int32_t b1, int32_t b2,
                         const uint8_t *isUniq) {
  int32_t la = a2 - a1;
  if (la == 0) {
    int32_t lb = 0;
    for (int32_t j = b1; j < b2; j++) { if (!isUniq[b[j]]) { lb++; if (lb >= 2) return 2; } }
    return lb;
  }
  if (b2 - b1 == la) {
    int eq = 1, hasU = 0;
    for (int32_t k = 0; k < la; k++) {
      int32_t bv = b[b1 + k];
      if (isUniq[bv]) { hasU = 1; break; }
      if (a[a1 + k] != bv) eq = 0;
    }
    if (!hasU) return eq ? 0 : 2;
  }
  int32_t lb = 0;
  for (int32_t j = b1; j < b2; j++) if (!isUniq[b[j]]) lb++;
  int32_t diff = la - lb;
  if (diff >= 2 || diff <= -2) return 2;
  if (diff == 0) {
    int32_t ai = a1;
    for (int32_t j = b1; j < b2; j++) { int32_t bv = b[j]; if (!isUniq[bv] && a[ai++] != bv) return 2; }
    return 0;
  }
  if (diff == 1) {
    int32_t ai = a1;
    for (int32_t j = b1; j < b2; j++) { int32_t bv = b[j]; if (!isUniq[bv]) { while (ai < a2 && a[ai] != bv) ai++; if (ai == a2) return 2; ai++; } }
    return 1;
  }
  int32_t ai = a1;
  for (int32_t j = b1; j < b2 && ai < a2; j++) { int32_t bv = b[j]; if (!isUniq[bv] && a[ai] == bv) ai++; }
  return ai == a2 ? 1 : 2;
}

// Exact admissible suffix scores from unique anchors (Fenwick LIS).
// remU[i] = unique lines in a[i..]; maxScore[i] = best suffix score (2 per
// matched unique anchor, gap-adjusted). Ported from v2's computeSideScore16.
static int compute_side_score(const int32_t *a, int32_t n, const int32_t *b, int32_t m,
                              const uint8_t *isUniq, const int32_t *posOther,
                              int32_t *remU, int32_t *maxScore) {
  int32_t *bit = (int32_t *)calloc((size_t)(m + 2), sizeof(int32_t));
  if (!bit) return ERR_OOM;
  int32_t uCount = 0, prevU = -1, prevV = 0, prevDp = 0, bestSuf = 0;
  for (int32_t i = n - 1; i >= 0; i--) {
    int32_t id = a[i];
    if (isUniq[id]) {
      uCount++;
      int32_t v = posOther[id];
      int32_t best;
      if (prevU >= 0) {
        int32_t ct = 3;
        if (prevV > v) {
          if (prevU - i == 1 && prevV - v == 1) ct = 0;
          else if (prevU - i == 2 && prevV - v == 2 && a[i + 1] == b[v + 1]) ct = 0;
          else ct = gap_cost_cap2(a, i + 1, prevU, b, v + 1, prevV, isUniq);
        }
        if (ct == 0 && prevDp == bestSuf) best = 2 + prevDp;
        else {
          int32_t mx = 0;
          int32_t q = m - 1 - v;
          while (q > 0) { if (bit[q] > mx) mx = bit[q]; q -= q & -q; }
          best = 2 + mx;
          if (ct < 3) { int32_t cand = 2 - ct + prevDp; if (cand > best) best = cand; }
        }
        int32_t idx = m - prevV;
        while (idx <= m) { if (prevDp > bit[idx]) bit[idx] = prevDp; else break; idx += idx & -idx; }
      } else best = 2;
      if (best > bestSuf) bestSuf = best;
      prevU = i; prevV = v; prevDp = best;
    }
    remU[i] = uCount;
    maxScore[i] = bestSuf;
  }
  remU[n] = 0; maxScore[n] = 0;
  free(bit);
  return OK;
}

// Sliding-beam forward Myers (no trace): a valid edit-script length U >= D*.
// halfBeam = half-width of the beam in diagonals (v2: 64).
static int32_t sliding_beam_ub(const int32_t *a, int32_t n, const int32_t *b, int32_t m,
                               int32_t v0, int32_t halfBeam) {
  int32_t delta = n - m;
  int32_t maxD = n + m < 16384 ? n + m : 16384;
  int32_t W = halfBeam * 2 + 4;
  int32_t *prev = (int32_t *)malloc((size_t)W * sizeof(int32_t));
  int32_t *curr = (int32_t *)malloc((size_t)W * sizeof(int32_t));
  if (!prev || !curr) { free(prev); free(curr); return n + m; }
  for (int32_t i = 0; i < W; i++) prev[i] = curr[i] = -1;
  prev[0] = v0;
  int32_t pMinK = 0, pMaxK = 0;
  int32_t ret = n + m;
  for (int32_t d = 1; d <= maxD; d++) {
    int32_t kMin = pMinK - 1, kMax = pMaxK + 1;
    if (kMin < -m) { kMin = -m; if (((kMin + d) & 1) != 0) kMin++; }
    if (kMax > n) { kMax = n; if (((kMax + d) & 1) != 0) kMax--; }
    int32_t pCnt = ((pMaxK - pMinK) >> 1) + 1;
    int32_t pIdx = (kMin + 1 - pMinK) >> 1;
    int32_t xPrev = (pIdx - 1 >= 0 && pIdx - 1 < pCnt) ? prev[pIdx - 1] : -1;
    int32_t bestScore = -1, bestK = kMin;
    int32_t cIdx = 0, mk = m + kMin;
    for (int32_t k = kMin; k <= kMax; k += 2, pIdx++, cIdx++, mk += 2) {
      int32_t xIns = (pIdx >= 0 && pIdx < pCnt) ? prev[pIdx] : -1;
      int32_t xLimit = n < mk ? n : mk;
      int32_t cd = (xPrev >= 0 && xPrev < n) ? xPrev + 1 : -1;
      int32_t ci = (xIns >= 0 && xIns <= xLimit) ? xIns : -1;
      xPrev = xIns;
      int32_t x = cd >= ci ? cd : ci;
      if (x >= 0) {
        int32_t y = x - k;
        while (x < xLimit && a[x] == b[y]) { x++; y++; }
        curr[cIdx] = x;
        if (k == delta && x == n) { ret = d; goto done_beam; }
        int32_t score = x + y;
        if (score > bestScore) { bestScore = score; bestK = k; }
      } else curr[cIdx] = -1;
    }
    if (bestScore < 0) goto done_beam;
    int32_t nMinK = bestK - halfBeam * 2; if (nMinK < kMin) nMinK = kMin;
    int32_t nMaxK = bestK + halfBeam * 2; if (nMaxK > kMax) nMaxK = kMax;
    int32_t sOff = (nMinK - kMin) >> 1;
    int32_t cnt = ((nMaxK - nMinK) >> 1) + 1;
    for (int32_t i = 0; i < cnt; i++) prev[i] = curr[sOff + i];
    pMinK = nMinK; pMaxK = nMaxK;
  }
done_beam:
  free(prev); free(curr);
  return ret;
}

// h-guided sliding-beam forward Myers: same, but the beam recenters on the
// diagonal with the lowest admissible remaining cost h (ties: furthest).
static int32_t h_guided_beam_ub(const int32_t *a, int32_t n, const int32_t *b, int32_t m,
                                int32_t v0, int32_t halfBeam,
                                const int32_t *remUA, const int32_t *maxScoreA,
                                const int32_t *remUB, const int32_t *maxScoreB) {
  int32_t delta = n - m;
  int32_t maxD = n + m < 16384 ? n + m : 16384;
  int32_t W = halfBeam * 2 + 4;
  int32_t *prev = (int32_t *)malloc((size_t)W * sizeof(int32_t));
  int32_t *curr = (int32_t *)malloc((size_t)W * sizeof(int32_t));
  if (!prev || !curr) { free(prev); free(curr); return n + m; }
  for (int32_t i = 0; i < W; i++) prev[i] = curr[i] = -1;
  prev[0] = v0;
  int32_t pMinK = 0, pMaxK = 0;
  int32_t ret = n + m;
  for (int32_t d = 1; d <= maxD; d++) {
    int32_t kMin = pMinK - 1, kMax = pMaxK + 1;
    if (kMin < -m) { kMin = -m; if (((kMin + d) & 1) != 0) kMin++; }
    if (kMax > n) { kMax = n; if (((kMax + d) & 1) != 0) kMax--; }
    int32_t pCnt = ((pMaxK - pMinK) >> 1) + 1;
    int32_t pIdx = (kMin + 1 - pMinK) >> 1;
    int32_t xPrev = (pIdx - 1 >= 0 && pIdx - 1 < pCnt) ? prev[pIdx - 1] : -1;
    int32_t bestH = 1073741824, bestScore = -1, bestK = kMin;
    int32_t cIdx = 0, mk = m + kMin;
    for (int32_t k = kMin; k <= kMax; k += 2, pIdx++, cIdx++, mk += 2) {
      int32_t xIns = (pIdx >= 0 && pIdx < pCnt) ? prev[pIdx] : -1;
      int32_t xLimit = n < mk ? n : mk;
      int32_t cd = (xPrev >= 0 && xPrev < n) ? xPrev + 1 : -1;
      int32_t ci = (xIns >= 0 && xIns <= xLimit) ? xIns : -1;
      xPrev = xIns;
      int32_t x = cd >= ci ? cd : ci;
      if (x >= 0) {
        int32_t y = x - k;
        while (x < xLimit && a[x] == b[y]) { x++; y++; }
        curr[cIdx] = x;
        if (k == delta && x == n) { ret = d; goto done_hbeam; }
        int32_t scA = maxScoreA[x], scB = maxScoreB[y];
        int32_t h = remUA[x] + remUB[y] - (scA < scB ? scA : scB);
        int32_t diffK = delta - k; int32_t absD = diffK < 0 ? -diffK : diffK;
        if (absD > h) h = absD;
        int32_t score = x + y;
        if (h < bestH || (h == bestH && score > bestScore)) { bestH = h; bestScore = score; bestK = k; }
      } else curr[cIdx] = -1;
    }
    if (bestScore < 0) goto done_hbeam;
    int32_t nMinK = bestK - halfBeam * 2; if (nMinK < kMin) nMinK = kMin;
    int32_t nMaxK = bestK + halfBeam * 2; if (nMaxK > kMax) nMaxK = kMax;
    int32_t sOff = (nMinK - kMin) >> 1;
    int32_t cnt = ((nMaxK - nMinK) >> 1) + 1;
    for (int32_t i = 0; i < cnt; i++) prev[i] = curr[sOff + i];
    pMinK = nMinK; pMaxK = nMaxK;
  }
done_hbeam:
  free(prev); free(curr);
  return ret;
}

// Admissible remaining-cost bound at reduced position (x, y) on diagonal k.
static inline int32_t h_bound(int32_t x, int32_t y, int32_t k, int32_t delta, int32_t n, int32_t m,
                              const int32_t *remUA, const int32_t *maxScoreA,
                              const int32_t *remUB, const int32_t *maxScoreB) {
  (void)n; (void)m;
  int32_t scA = maxScoreA[x], scB = maxScoreB[y];
  int32_t h = remUA[x] + remUB[y] - (scA < scB ? scA : scB);
  int32_t diffK = delta - k; int32_t absD = diffK < 0 ? -diffK : diffK;
  if (absD > h) h = absD;
  if (((h ^ diffK) & 1) != 0) h++;
  return h;
}

// Myers V-trace: rows d=0..D, row d holds d+1 entries for k=-d..d step 2.
// V[d][j] (j=(k+d)/2) = X (old lines consumed) after the snake, or -1 dead.
typedef struct {
  int32_t *v;      // flat rows
  size_t *row_off; // row_off[d] = d*(d+1)/2
  int32_t *row_jmin, *row_jmax; // computed (post-trim) j window per row
  int32_t D;       // final edit distance
  int32_t n, m;    // reduced lengths
} Trace;

#define VTRACE_MAX_ENTRIES (100000000) // 100M int32 = 400MB cap; else NEED_FALLBACK

// Exact greedy Myers (makefun-diff rule) on id arrays a[0..n), b[0..m),
// with U-diamond window restriction and admissible-bound boundary trimming.
// v0 = the d=0 snake length; U >= D* a valid upper bound; when remUA is NULL
// no bound trimming is done (U still restricts the window).
// Returns OK and fills *tr (caller frees tr->v, tr->row_off, tr->row_jmin,
// tr->row_jmax), or NEED_FALLBACK when the trace would exceed the cap.
static int myers_forward(const int32_t *a, int32_t n, const int32_t *b, int32_t m,
                         int32_t v0, int32_t U,
                         const int32_t *remUA, const int32_t *maxScoreA,
                         const int32_t *remUB, const int32_t *maxScoreB,
                         Trace *tr) {
  const int32_t delta = n - m;
  const int32_t absDelta = delta < 0 ? -delta : delta;
  const int32_t uMax = (delta + U) >> 1;
  const int hasBounds = remUA != NULL;
  size_t cap_entries = (size_t)1 << 21; // 2M int32 = 8MB pre-sized, no realloc churn
  int32_t *v = (int32_t *)malloc(cap_entries * sizeof(int32_t));
  if (!v) return ERR_OOM;
  size_t ro_cap = 64, ro_n = 0;
  size_t *row_off = (size_t *)malloc(ro_cap * sizeof(size_t));
  int32_t *row_jmin = (int32_t *)malloc(ro_cap * sizeof(int32_t));
  int32_t *row_jmax = (int32_t *)malloc(ro_cap * sizeof(int32_t));
  if (!row_off || !row_jmin || !row_jmax) { free(v); free(row_off); free(row_jmin); free(row_jmax); return ERR_OOM; }
  row_off[0] = 0; row_jmin[0] = 0; row_jmax[0] = 0; ro_n = 1;
  v[0] = v0;
  if (v0 == n && v0 == m) {
    tr->v = v; tr->row_off = row_off; tr->row_jmin = row_jmin; tr->row_jmax = row_jmax;
    tr->D = 0; tr->n = n; tr->m = m;
    return OK;
  }
  int32_t D = -1;
  int32_t prevJMin = 0, prevJMax = 0;
  for (int32_t d = 1; d <= n + m; d++) {
    if (ro_n == ro_cap) {
      ro_cap *= 2;
      size_t *nr = (size_t *)realloc(row_off, ro_cap * sizeof(size_t));
      int32_t *nj = (int32_t *)realloc(row_jmin, ro_cap * sizeof(int32_t));
      int32_t *nx = (int32_t *)realloc(row_jmax, ro_cap * sizeof(int32_t));
      if (!nr || !nj || !nx) { free(v); free(nr ? nr : row_off); free(nj ? nj : row_jmin); free(nx ? nx : row_jmax); return ERR_OOM; }
      row_off = nr; row_jmin = nj; row_jmax = nx;
    }
    row_off[d] = row_off[d - 1] + (size_t)d;
    ro_n++;
    size_t need = row_off[d] + (size_t)(d + 1);
    if (need > cap_entries) {
      size_t nc = cap_entries * 2;
      while (nc < need) nc *= 2;
      if (nc > VTRACE_MAX_ENTRIES) { free(v); free(row_off); free(row_jmin); free(row_jmax); return NEED_FALLBACK; }
      int32_t *nv = (int32_t *)realloc(v, nc * sizeof(int32_t));
      if (!nv) { free(v); free(row_off); free(row_jmin); free(row_jmax); return ERR_OOM; }
      v = nv; cap_entries = nc;
    }
    size_t base = row_off[d];
    size_t prev = row_off[d - 1];
    int32_t jMin = d > m ? ((d - m + 1) >> 1) : 0;
    int32_t uMin = (delta + 2 * d - U + 1) >> 1;
    if (uMin > jMin) jMin = uMin;
    if (prevJMin > jMin) jMin = prevJMin;
    int32_t jMax = d > n ? ((d + n) >> 1) : d;
    if (uMax < jMax) jMax = uMax;
    if (prevJMax + 1 < jMax) jMax = prevJMax + 1;
    for (int32_t j = jMin; j <= jMax; j++) {
      int32_t k = 2 * j - d;
      int32_t delX = -1, insX = -1;
      int delValid = 0, insValid = 0;
      if (j > prevJMin && j - 1 <= prevJMax) {
        int32_t pv = v[prev + j - 1];
        if (pv >= 0 && pv < n) { delValid = 1; delX = pv + 1; }
      }
      if (j >= prevJMin && j <= prevJMax) {
        int32_t pv = v[prev + j];
        if (pv >= 0 && pv - (k + 1) < m) { insValid = 1; insX = pv; }
      }
      if (!delValid && !insValid) { v[base + j] = -1; continue; }
      int32_t X = (delValid && (!insValid || delX >= insX)) ? delX : insX;
      int32_t Y = X - k;
#ifdef DIFF_DEBUG
      dbg_cells++;
#endif
      while (X < n && Y < m && a[X] == b[Y]) { X++; Y++;
#ifdef DIFF_DEBUG
        dbg_snake++;
#endif
      }
      v[base + j] = X;
    }
    if (hasBounds) {
      while (jMin <= jMax) {
        int32_t x = v[base + jMin];
        if (x < 0) { jMin++; continue; }
        int32_t kk = 2 * jMin - d;
        int32_t y = x - kk;
        int32_t h = h_bound(x, y, kk, delta, n, m, remUA, maxScoreA, remUB, maxScoreB);
        if (d + h > U) { v[base + jMin] = -1; jMin++; }
        else break;
      }
      while (jMax >= jMin) {
        int32_t x = v[base + jMax];
        if (x < 0) { jMax--; continue; }
        int32_t kk = 2 * jMax - d;
        int32_t y = x - kk;
        int32_t h = h_bound(x, y, kk, delta, n, m, remUA, maxScoreA, remUB, maxScoreB);
        if (d + h > U) { v[base + jMax] = -1; jMax--; }
        else break;
      }
    }
    row_jmin[d] = jMin;
    row_jmax[d] = jMax;
    if (d >= absDelta && ((d - delta) & 1) == 0) {
      int32_t jT = (delta + d) >> 1;
      if (jT >= jMin && jT <= jMax && v[base + jT] == n) { D = d; break; }
    }
    prevJMin = jMin;
    prevJMax = jMax;
  }
  if (D < 0) { free(v); free(row_off); free(row_jmin); free(row_jmax); return -3; }
  tr->v = v; tr->row_off = row_off; tr->row_jmin = row_jmin; tr->row_jmax = row_jmax;
  tr->D = D; tr->n = n; tr->m = m;
  return OK;
}

// Backtrace the trace into ops (kind/a/b) in forward order.
// kind: 0=KEEP (a=old idx, b=new idx), 1=DEL (a=old idx), 2=INS (b=new idx).
// Returns OK; *ops_* arrays allocated (caller frees).
static int myers_backtrace(const int32_t *a, int32_t n, const int32_t *b, int32_t m,
                           const Trace *tr, uint8_t **ops_kind, int32_t **ops_a, int32_t **ops_b, int32_t *ops_n) {
  (void)a; (void)b;
  int32_t cap = n + m + 16;
  uint8_t *kind = (uint8_t *)malloc((size_t)cap);
  int32_t *oa = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
  int32_t *ob = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
  if (!kind || !oa || !ob) { free(kind); free(oa); free(ob); return ERR_OOM; }
  int32_t cnt = 0;
#define PUSH(k, av, bv) do { if (cnt == cap) { cap *= 2; uint8_t *nk = (uint8_t *)realloc(kind, (size_t)cap); int32_t *na = (int32_t *)realloc(oa, (size_t)cap * sizeof(int32_t)); int32_t *nb = (int32_t *)realloc(ob, (size_t)cap * sizeof(int32_t)); if (!nk || !na || !nb) { free(kind); free(oa); free(ob); return ERR_OOM; } kind = nk; oa = na; ob = nb; } kind[cnt] = (uint8_t)(k); oa[cnt] = (av); ob[cnt] = (bv); cnt++; } while (0)
  int32_t D = tr->D;
  int32_t X = n, k = n - m;
  int32_t d = D;
  while (d > 0) {
    size_t prev = tr->row_off[d - 1];
    int32_t j = (k + d) >> 1;
    int32_t delX = -1, insX = -1;
    int delValid = 0, insValid = 0;
    if (j - 1 >= tr->row_jmin[d - 1] && j - 1 <= tr->row_jmax[d - 1]) {
      int32_t pv = tr->v[prev + j - 1];
      if (pv >= 0 && pv < n) { delValid = 1; delX = pv + 1; }
    }
    if (j >= tr->row_jmin[d - 1] && j <= tr->row_jmax[d - 1]) {
      int32_t pv = tr->v[prev + j];
      if (pv >= 0 && pv - (k + 1) < m) { insValid = 1; insX = pv; }
    }
    int byDel = delValid && (!insValid || delX >= insX);
    int32_t Xpre = byDel ? delX : insX;
    // snake [Xpre, X): keeps, in reverse
    for (int32_t xx = X - 1; xx >= Xpre; xx--) PUSH(0, xx, xx - k);
    if (byDel) { PUSH(1, Xpre - 1, -1); X = Xpre - 1; k = k - 1; }
    else { PUSH(2, -1, Xpre - k - 1); X = Xpre; k = k + 1; }
    d--;
  }
  // row-0 snake [0, X)
  for (int32_t xx = X - 1; xx >= 0; xx--) PUSH(0, xx, xx);
  // reverse into forward order
  for (int32_t i = 0, j2 = cnt - 1; i < j2; i++, j2--) {
    uint8_t tk = kind[i]; kind[i] = kind[j2]; kind[j2] = tk;
    int32_t ta = oa[i]; oa[i] = oa[j2]; oa[j2] = ta;
    int32_t tb = ob[i]; ob[i] = ob[j2]; ob[j2] = tb;
  }
  *ops_kind = kind; *ops_a = oa; *ops_b = ob; *ops_n = cnt;
  return OK;
#undef PUSH
}

// Format the patch for one case into out, exactly as makefun-diff's diffPatch.
// oldLines/newLines: full line tables; ops cover the reduced middle in
// original-middle coordinates already merged with prefix/suffix keeps:
// we pass the FULL op list over original line indices (0..n / 0..m).
static int format_patch(const uint8_t *ot, const LineRef *ol, int32_t n,
                        const uint8_t *nt, const LineRef *nl, int32_t m,
                        const uint8_t *kind, const int32_t *oa, int32_t nops,
                        Buf *out) {
  // change runs: {o, p, dels, ins}
  typedef struct { int32_t o, p, dels, ins; } Change;
  Change *ch = NULL; int32_t nch = 0, chcap = 0;
  int32_t o = 0, p = 0, deleted = 0, inserted = 0;
  for (int32_t i = 0; i < nops; i++) {
    if (kind[i] == 0) { o++; p++; continue; }
    if (nch == 0 || ch[nch - 1].o + ch[nch - 1].dels != o || ch[nch - 1].p + ch[nch - 1].ins != p) {
      if (nch == chcap) { chcap = chcap ? chcap * 2 : 16; Change *nc = (Change *)realloc(ch, chcap * sizeof(Change)); if (!nc) { free(ch); return ERR_OOM; } ch = nc; }
      ch[nch].o = o; ch[nch].p = p; ch[nch].dels = 0; ch[nch].ins = 0; nch++;
    }
    if (kind[i] == 1) { ch[nch - 1].dels++; o++; deleted++; }
    else { ch[nch - 1].ins++; p++; inserted++; }
  }
  // hunks: merge runs at most 6 kept lines apart
  int32_t nh = 0;
  for (int32_t i = 0; i < nch; i++) {
    if (i > 0 && ch[i].o - (ch[i - 1].o + ch[i - 1].dels) <= 6) continue;
    nh++;
  }
  char hdr[128];
  int hl = snprintf(hdr, sizeof hdr, "makefun-diff/1 old=%d new=%d hunks=%d deleted=%d inserted=%d\n", n, m, nh, deleted, inserted);
  if (hl < 0 || buf_put(out, hdr, (size_t)hl) != OK) { free(ch); return ERR_OOM; }
  // emit hunks; purely positional, exactly like the reference:
  // keeps [at, change.o), then the change's dels and ins, then trailing keeps.
  int32_t ci = 0;
  while (ci < nch) {
    int32_t cj = ci;
    while (cj + 1 < nch && ch[cj + 1].o - (ch[cj].o + ch[cj].dels) <= 6) cj++;
    const Change *first = &ch[ci], *last = &ch[cj];
    int32_t oldStart = first->o - 3; if (oldStart < 0) oldStart = 0;
    int32_t newStart = first->p - (first->o - oldStart);
    int32_t after = n - (last->o + last->dels); if (after > 3) after = 3;
    int32_t oldEnd = last->o + last->dels + after;
    int32_t newEnd = last->p + last->ins + after;
    char at[128];
    int al = snprintf(at, sizeof at, "@ %d %d %d %d\n", oldStart + 1, oldEnd - oldStart, newStart + 1, newEnd - newStart);
    if (al < 0 || buf_put(out, at, (size_t)al) != OK) { free(ch); return ERR_OOM; }
    int32_t at2 = oldStart;
    for (int32_t c = ci; c <= cj; c++) {
      for (; at2 < ch[c].o; at2++) {
        if (buf_putc(out, '=') != OK) { free(ch); return ERR_OOM; }
        LineRef L = ol[at2];
        if (buf_put(out, ot + L.off, L.len) != OK) { free(ch); return ERR_OOM; }
        if (L.len == 0 || ot[L.off + L.len - 1] != '\n') { if (buf_puts(out, "\n%\n") != OK) { free(ch); return ERR_OOM; } }
      }
      for (int32_t t = 0; t < ch[c].dels; t++) {
        if (buf_putc(out, '-') != OK) { free(ch); return ERR_OOM; }
        LineRef L = ol[ch[c].o + t];
        if (buf_put(out, ot + L.off, L.len) != OK) { free(ch); return ERR_OOM; }
        if (L.len == 0 || ot[L.off + L.len - 1] != '\n') { if (buf_puts(out, "\n%\n") != OK) { free(ch); return ERR_OOM; } }
      }
      for (int32_t t = 0; t < ch[c].ins; t++) {
        if (buf_putc(out, '+') != OK) { free(ch); return ERR_OOM; }
        LineRef L = nl[ch[c].p + t];
        if (buf_put(out, nt + L.off, L.len) != OK) { free(ch); return ERR_OOM; }
        if (L.len == 0 || nt[L.off + L.len - 1] != '\n') { if (buf_puts(out, "\n%\n") != OK) { free(ch); return ERR_OOM; } }
      }
      at2 = ch[c].o + ch[c].dels;
    }
    for (; at2 < oldEnd; at2++) {
      if (buf_putc(out, '=') != OK) { free(ch); return ERR_OOM; }
      LineRef L = ol[at2];
      if (buf_put(out, ot + L.off, L.len) != OK) { free(ch); return ERR_OOM; }
      if (L.len == 0 || ot[L.off + L.len - 1] != '\n') { if (buf_puts(out, "\n%\n") != OK) { free(ch); return ERR_OOM; } }
    }
    ci = cj + 1;
  }
  free(ch);
  return OK;
}

// ---------------------------------------------------------------- per-case diff

// Diff one case (old/new UTF-8 buffers) into out as the patch string.
// Returns OK / NEED_FALLBACK / ERR_OOM / -3.
#ifdef DIFF_DEBUG
static double dbg_now(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec / 1e9; }
#endif

static int diff_one(const uint8_t *ot, uint32_t olen, const uint8_t *nt, uint32_t nlen, Buf *out) {
#ifdef DIFF_DEBUG
  double t_start = dbg_now(), t_tok = 0, t_intern = 0, t_scores = 0, t_myers = 0, t_fmt = 0;
#endif
  LineRef *ol = NULL, *nl = NULL;
  uint32_t n = 0, m = 0;
  if (tokenize(ot, olen, &ol, &n) != OK) return ERR_OOM;
  if (tokenize(nt, nlen, &nl, &m) != OK) { free(ol); return ERR_OOM; }
#ifdef DIFF_DEBUG
  t_tok = dbg_now();
#endif
  int rc = OK;
  // Identical texts: header alone.
  if (olen == nlen && (olen == 0 || memcmp(ot, nt, olen) == 0)) {
    char hdr[128];
    int hl = snprintf(hdr, sizeof hdr, "makefun-diff/1 old=%u new=%u hunks=0 deleted=0 inserted=0\n", n, m);
    if (hl < 0 || buf_put(out, hdr, (size_t)hl) != OK) rc = ERR_OOM;
    free(ol); free(nl);
    return rc;
  }
  // Common prefix / suffix of lines (byte equality).
  uint32_t prefix = 0;
  while (prefix < n && prefix < m && line_eq(ot, ol[prefix], nt, nl[prefix])) prefix++;
  uint32_t suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix &&
         line_eq(ot, ol[n - 1 - suffix], nt, nl[m - 1 - suffix])) suffix++;
  uint32_t na = n - prefix - suffix, nb = m - prefix - suffix;
  // Intern the middle lines.
  uint32_t total = na + nb;
  uint32_t cap = 64;
  while (cap < total * 2 + 1) cap <<= 1;
  int32_t *table = (int32_t *)malloc(cap * sizeof(int32_t));
  int32_t *oldId = (int32_t *)malloc((na ? na : 1) * sizeof(int32_t));
  int32_t *newId = (int32_t *)malloc((nb ? nb : 1) * sizeof(int32_t));
  uint32_t *idOff = NULL, *idLen = NULL;
  uint8_t *idBuf = NULL;
  int32_t *cntA = NULL, *cntB = NULL;
  if (!table || !oldId || !newId) { rc = ERR_OOM; goto done_intern; }
  for (uint32_t i = 0; i < cap; i++) table[i] = -1;
  uint32_t idCap = 64, nextId = 0;
  idOff = (uint32_t *)malloc(idCap * sizeof(uint32_t));
  idLen = (uint32_t *)malloc(idCap * sizeof(uint32_t));
  idBuf = (uint8_t *)malloc(idCap);
  cntA = (int32_t *)malloc(idCap * sizeof(int32_t));
  cntB = (int32_t *)malloc(idCap * sizeof(int32_t));
  if (!idOff || !idLen || !idBuf || !cntA || !cntB) { rc = ERR_OOM; goto done_intern; }
  {
    uint32_t mask = cap - 1;
    for (uint32_t i = 0; i < na; i++) {
      LineRef L = ol[prefix + i];
      uint64_t h = hash_bytes(ot + L.off, L.len);
      uint32_t slot = (uint32_t)h & mask;
      int32_t id;
      for (;;) {
        int32_t cur = table[slot];
        if (cur < 0) {
          id = (int32_t)nextId++;
          if (nextId > idCap) {
            idCap *= 2;
            uint32_t *no = (uint32_t *)realloc(idOff, idCap * sizeof(uint32_t));
            uint32_t *nl2 = (uint32_t *)realloc(idLen, idCap * sizeof(uint32_t));
            uint8_t *nb2 = (uint8_t *)realloc(idBuf, idCap);
            int32_t *na2 = (int32_t *)realloc(cntA, idCap * sizeof(int32_t));
            int32_t *nb3 = (int32_t *)realloc(cntB, idCap * sizeof(int32_t));
            if (!no || !nl2 || !nb2 || !na2 || !nb3) { free(no ? no : idOff); free(nl2 ? nl2 : idLen); free(nb2 ? nb2 : idBuf); free(na2 ? na2 : cntA); free(nb3 ? nb3 : cntB); rc = ERR_OOM; goto done_intern; }
            idOff = no; idLen = nl2; idBuf = nb2; cntA = na2; cntB = nb3;
          }
          table[slot] = id;
          idOff[id] = L.off; idLen[id] = L.len; idBuf[id] = 0; cntA[id] = 1; cntB[id] = 0;
          break;
        }
        if (idLen[cur] == L.len && memcmp(ot + idOff[cur], ot + L.off, L.len) == 0) {
          // idBuf[cur]==0 always here (first occurrence stored from old side)
          id = cur; cntA[id]++;
          break;
        }
        slot = (slot + 1) & mask;
      }
      oldId[i] = id;
    }
    for (uint32_t j = 0; j < nb; j++) {
      LineRef L = nl[prefix + j];
      uint64_t h = hash_bytes(nt + L.off, L.len);
      uint32_t slot = (uint32_t)h & mask;
      int32_t id = -1;
      for (;;) {
        int32_t cur = table[slot];
        if (cur < 0) {
          id = (int32_t)nextId++;
          if (nextId > idCap) {
            idCap *= 2;
            uint32_t *no = (uint32_t *)realloc(idOff, idCap * sizeof(uint32_t));
            uint32_t *nl2 = (uint32_t *)realloc(idLen, idCap * sizeof(uint32_t));
            uint8_t *nb2 = (uint8_t *)realloc(idBuf, idCap);
            int32_t *na2 = (int32_t *)realloc(cntA, idCap * sizeof(int32_t));
            int32_t *nb3 = (int32_t *)realloc(cntB, idCap * sizeof(int32_t));
            if (!no || !nl2 || !nb2 || !na2 || !nb3) { free(no ? no : idOff); free(nl2 ? nl2 : idLen); free(nb2 ? nb2 : idBuf); free(na2 ? na2 : cntA); free(nb3 ? nb3 : cntB); rc = ERR_OOM; goto done_intern; }
            idOff = no; idLen = nl2; idBuf = nb2; cntA = na2; cntB = nb3;
          }
          table[slot] = id;
          idOff[id] = L.off; idLen[id] = L.len; idBuf[id] = 1; cntA[id] = 0; cntB[id] = 1;
          break;
        }
        const uint8_t *bt = idBuf[cur] ? nt : ot;
        if (idLen[cur] == L.len && memcmp(bt + idOff[cur], nt + L.off, L.len) == 0) {
          id = cur; cntB[id]++;
          break;
        }
        slot = (slot + 1) & mask;
      }
      newId[j] = id;
    }
  }
#ifdef DIFF_DEBUG
  t_intern = dbg_now();
#endif
  // Exact unmatched-line reduction: keep only ids occurring on both sides.
  {
    int32_t *aRed = (int32_t *)malloc((na ? na : 1) * sizeof(int32_t));
    int32_t *bRed = (int32_t *)malloc((nb ? nb : 1) * sizeof(int32_t));
    int32_t *aMap = (int32_t *)malloc((na ? na : 1) * sizeof(int32_t));
    int32_t *bMap = (int32_t *)malloc((nb ? nb : 1) * sizeof(int32_t));
    if (!aRed || !bRed || !aMap || !bMap) { free(aRed); free(bRed); free(aMap); free(bMap); rc = ERR_OOM; goto done_intern; }
    int32_t naR = 0, nbR = 0;
    for (uint32_t i = 0; i < na; i++) if (cntB[oldId[i]] > 0) { aRed[naR] = oldId[i]; aMap[naR] = (int32_t)(prefix + i); naR++; }
    for (uint32_t j = 0; j < nb; j++) if (cntA[newId[j]] > 0) { bRed[nbR] = newId[j]; bMap[nbR] = (int32_t)(prefix + j); nbR++; }
    // v0: common prefix of the reduced arrays.
    int32_t v0 = 0;
    while (v0 < naR && v0 < nbR && aRed[v0] == bRed[v0]) v0++;
    int32_t U = naR + nbR;
    int32_t *remUA = NULL, *maxScoreA = NULL, *remUB = NULL, *maxScoreB = NULL;
    int32_t dbgD = -1;
    if (!(v0 == naR && v0 == nbR) && U > 512) {
      // unique-both ids and their reduced positions
      uint8_t *isUniq = (uint8_t *)calloc(nextId ? nextId : 1, 1);
      int32_t *posA = (int32_t *)malloc((nextId ? nextId : 1) * sizeof(int32_t));
      int32_t *posB = (int32_t *)malloc((nextId ? nextId : 1) * sizeof(int32_t));
      int32_t uniqCount = 0;
      if (isUniq && posA && posB) {
        for (uint32_t id = 0; id < nextId; id++) { posA[id] = -1; posB[id] = -1; if (cntA[id] == 1 && cntB[id] == 1) { isUniq[id] = 1; uniqCount++; } }
        for (int32_t i = 0; i < naR; i++) posA[aRed[i]] = i;
        for (int32_t j = 0; j < nbR; j++) posB[bRed[j]] = j;
        if (uniqCount >= 16) {
          remUA = (int32_t *)malloc(((size_t)naR + 1) * sizeof(int32_t));
          maxScoreA = (int32_t *)malloc(((size_t)naR + 1) * sizeof(int32_t));
          remUB = (int32_t *)malloc(((size_t)nbR + 1) * sizeof(int32_t));
          maxScoreB = (int32_t *)malloc(((size_t)nbR + 1) * sizeof(int32_t));
          if (remUA && maxScoreA && remUB && maxScoreB) {
            if (compute_side_score(aRed, naR, bRed, nbR, isUniq, posB, remUA, maxScoreA) == OK &&
                compute_side_score(bRed, nbR, aRed, naR, isUniq, posA, remUB, maxScoreB) == OK) {
              U = h_guided_beam_ub(aRed, naR, bRed, nbR, v0, 6, remUA, maxScoreA, remUB, maxScoreB);
            } else { free(remUA); free(maxScoreA); free(remUB); free(maxScoreB); remUA = maxScoreA = remUB = maxScoreB = NULL; }
          } else { free(remUA); free(maxScoreA); free(remUB); free(maxScoreB); remUA = maxScoreA = remUB = maxScoreB = NULL; }
        }
      }
      free(isUniq); free(posA); free(posB);
      if (U == naR + nbR) U = sliding_beam_ub(aRed, naR, bRed, nbR, v0, 64);
    }
#ifdef DIFF_DEBUG
    t_scores = dbg_now();
#endif
    Trace tr;
    rc = myers_forward(aRed, naR, bRed, nbR, v0, U, remUA, maxScoreA, remUB, maxScoreB, &tr);
    if (rc == OK) dbgD = tr.D;
    free(remUA); free(maxScoreA); free(remUB); free(maxScoreB);
    if (rc == OK) {
      uint8_t *kind = NULL; int32_t *oa = NULL, *ob = NULL, nops = 0;
      rc = myers_backtrace(aRed, naR, bRed, nbR, &tr, &kind, &oa, &ob, &nops);
#ifdef DIFF_DEBUG
      t_myers = dbg_now();
#endif
      if (rc == OK) {
        // Map reduced ops to full-coordinate ops with forced gaps + prefix/suffix keeps.
        int32_t fcap = n + m + 16, fn = 0;
        uint8_t *fk = (uint8_t *)malloc((size_t)fcap);
        int32_t *fa = (int32_t *)malloc((size_t)fcap * sizeof(int32_t));
        int32_t *fb = (int32_t *)malloc((size_t)fcap * sizeof(int32_t));
        if (!fk || !fa || !fb) { free(fk); free(fa); free(fb); rc = ERR_OOM; }
        else {
#define FPUSH(k, av, bv) do { if (rc == OK) { if (fn == fcap) { fcap *= 2; uint8_t *nk = (uint8_t *)realloc(fk, (size_t)fcap); int32_t *na = (int32_t *)realloc(fa, (size_t)fcap * sizeof(int32_t)); int32_t *nb = (int32_t *)realloc(fb, (size_t)fcap * sizeof(int32_t)); if (!nk || !na || !nb) { free(nk ? nk : fk); free(na ? na : fa); free(nb ? nb : fb); fk = NULL; fa = NULL; fb = NULL; rc = ERR_OOM; } else { fk = nk; fa = na; fb = nb; } } if (rc == OK) { fk[fn] = (uint8_t)(k); fa[fn] = (av); fb[fn] = (bv); fn++; } } } while (0)
          int32_t posA = (int32_t)prefix, posB = (int32_t)prefix;
          for (int32_t i = 0; i < (int32_t)prefix; i++) FPUSH(0, i, i);
          for (int32_t i = 0; i < nops && rc == OK; i++) {
            if (kind[i] == 0) {
              int32_t ta = aMap[oa[i]], tb = bMap[ob[i]];
              while (posA < ta) { FPUSH(1, posA, -1); posA++; }
              while (posB < tb) { FPUSH(2, -1, posB); posB++; }
              FPUSH(0, ta, tb); posA = ta + 1; posB = tb + 1;
            } else if (kind[i] == 1) {
              int32_t ta = aMap[oa[i]];
              while (posA < ta) { FPUSH(1, posA, -1); posA++; }
              FPUSH(1, ta, -1); posA = ta + 1;
            } else {
              int32_t tb = bMap[ob[i]];
              while (posB < tb) { FPUSH(2, -1, posB); posB++; }
              FPUSH(2, -1, tb); posB = tb + 1;
            }
          }
          if (rc == OK) {
            int32_t midEndA = (int32_t)(n - suffix), midEndB = (int32_t)(m - suffix);
            while (posA < midEndA) { FPUSH(1, posA, -1); posA++; }
            while (posB < midEndB) { FPUSH(2, -1, posB); posB++; }
            for (int32_t i = (int32_t)(n - suffix); i < (int32_t)n; i++) FPUSH(0, i, i);
          }
#undef FPUSH
          if (rc == OK) rc = format_patch(ot, ol, (int32_t)n, nt, nl, (int32_t)m, fk, fa, fn, out);
        }
        free(fk); free(fa); free(fb);
      }
      free(kind); free(oa); free(ob);
      free(tr.v); free(tr.row_off); free(tr.row_jmin); free(tr.row_jmax);
    }
    free(aRed); free(bRed); free(aMap); free(bMap);
  }
done_intern:
#ifdef DIFF_DEBUG
  t_fmt = dbg_now();
  fprintf(stderr, "case n=%u m=%u cells=%ld snake=%ld rc=%d | tok=%.1f intern=%.1f scores+beams=%.1f myers+bt=%.1f fmt=%.1f total=%.1f ms\n",
          n, m, dbg_cells, dbg_snake, rc,
          (t_tok - t_start) * 1000, (t_intern - t_tok) * 1000, (t_scores - t_intern) * 1000,
          (t_myers - t_scores) * 1000, (t_fmt - t_myers) * 1000, (t_fmt - t_start) * 1000);
  dbg_cells = 0; dbg_snake = 0;
#endif
  free(table); free(oldId); free(newId);
  free(idOff); free(idLen); free(idBuf); free(cntA); free(cntB);
  free(ol); free(nl);
  return rc;
}

// ---------------------------------------------------------------- JSON output

// Append a JSON-escaped string (no surrounding quotes) of the patch bytes.
// One loop: 8 bytes at a time while SWAR says the word is clean (no '"',
// '\\', or < 0x20); a single escaped byte is handled and the fast path
// resumes immediately after it.
static int json_escape_into(Buf *out, const uint8_t *s, size_t len) {
  static const char hexd[] = "0123456789abcdef";
  size_t i = 0;
  while (i < len) {
    if (i + 8 <= len) {
      uint64_t w;
      memcpy(&w, s + i, 8);
      uint64_t masked = w & 0xE0E0E0E0E0E0E0E0ULL;
      uint64_t lt20 = ((masked - 0x0101010101010101ULL) & ~masked) & 0x8080808080808080ULL;
      uint64_t is22 = w ^ 0x2222222222222222ULL;
      uint64_t is5c = w ^ 0x5C5C5C5C5C5C5C5CULL;
      uint64_t has22 = ((is22 - 0x0101010101010101ULL) & ~is22) & 0x8080808080808080ULL;
      uint64_t has5c = ((is5c - 0x0101010101010101ULL) & ~is5c) & 0x8080808080808080ULL;
      if (!(lt20 | has22 | has5c)) {
        if (buf_put(out, s + i, 8) != OK) return ERR_OOM;
        i += 8;
        continue;
      }
    }
    uint8_t c = s[i++];
    switch (c) {
      case '"': if (buf_puts(out, "\\\"") != OK) return ERR_OOM; break;
      case '\\': if (buf_puts(out, "\\\\") != OK) return ERR_OOM; break;
      case '\b': if (buf_puts(out, "\\b") != OK) return ERR_OOM; break;
      case '\f': if (buf_puts(out, "\\f") != OK) return ERR_OOM; break;
      case '\n': if (buf_puts(out, "\\n") != OK) return ERR_OOM; break;
      case '\r': if (buf_puts(out, "\\r") != OK) return ERR_OOM; break;
      case '\t': if (buf_puts(out, "\\t") != OK) return ERR_OOM; break;
      default:
        if (c < 0x20) {
          char e[7] = { '\\', 'u', '0', '0', hexd[c >> 4], hexd[c & 15], 0 };
          if (buf_put(out, e, 6) != OK) return ERR_OOM;
        } else {
          if (buf_putc(out, c) != OK) return ERR_OOM;
        }
    }
  }
  return OK;
}

// Diff every case of the parsed cases array into answers.json bytes.
static int run_all(Case *cases, uint32_t ncases, Buf *out) {
  if (buf_putc(out, '[') != OK) return ERR_OOM;
  for (uint32_t i = 0; i < ncases; i++) {
    Buf patch = {0};
    int rc = diff_one(cases[i].oldb.p, (uint32_t)cases[i].oldb.len,
                      cases[i].newb.p, (uint32_t)cases[i].newb.len, &patch);
    if (rc != OK) { free(patch.p); return rc; }
    if (i > 0 && buf_putc(out, ',') != OK) { free(patch.p); return ERR_OOM; }
    if (buf_putc(out, '"') != OK) { free(patch.p); return ERR_OOM; }
    rc = json_escape_into(out, patch.p, patch.len);
    free(patch.p);
    if (rc != OK) return rc;
    if (buf_putc(out, '"') != OK) return ERR_OOM;
  }
  if (buf_putc(out, ']') != OK) return ERR_OOM;
  return OK;
}

// ---------------------------------------------------------------- front ends

#ifdef NODE_ADDON
#include <node_api.h>

static napi_value throw_err(napi_env env, const char *msg) {
  napi_value e, m;
  napi_create_string_utf8(env, msg, NAPI_AUTO_LENGTH, &m);
  napi_create_error(env, NULL, m, &e);
  napi_throw(env, e);
  return NULL;
}

static napi_value napi_run_all(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value argv[1];
  if (napi_get_cb_info(env, info, &argc, argv, NULL, NULL) != napi_ok) return NULL;
  if (argc < 1) return throw_err(env, "runAll(buffer) needs one argument");
  void *data; size_t len;
  if (napi_get_buffer_info(env, argv[0], &data, &len) != napi_ok) return throw_err(env, "runAll(buffer) needs a Buffer");
  Case *cases = NULL; uint32_t ncases = 0;
  int rc = parse_cases((const uint8_t *)data, len, &cases, &ncases);
  if (rc != OK) {
    if (rc == NEED_FALLBACK) return throw_err(env, "NEED_FALLBACK");
    return throw_err(env, "cases.json does not parse");
  }
  Buf out = {0};
  rc = run_all(cases, ncases, &out);
  for (uint32_t i = 0; i < ncases; i++) { free(cases[i].oldb.p); free(cases[i].newb.p); }
  free(cases);
  if (rc == NEED_FALLBACK) { free(out.p); return throw_err(env, "NEED_FALLBACK"); }
  if (rc != OK) { free(out.p); return throw_err(env, "diff failed"); }
  napi_value ret;
  if (napi_create_buffer_copy(env, out.len, out.p, NULL, &ret) != napi_ok) { free(out.p); return throw_err(env, "buffer copy failed"); }
  free(out.p);
  return ret;
}

// Does the UTF-8 buffer contain U+FFFD (EF BF BD)? If so the input may have
// held a lone surrogate (N-API maps it to U+FFFD), so fall back to JS.
static int has_fffd(const uint8_t *p, size_t len) {
  for (size_t i = 0; i + 2 < len; i++)
    if (p[i] == 0xEF && p[i + 1] == 0xBF && p[i + 2] == 0xBD) return 1;
  return 0;
}

static int get_utf8(napi_env env, napi_value v, uint8_t **out, size_t *out_len) {
  napi_valuetype t;
  if (napi_typeof(env, v, &t) != napi_ok || t != napi_string) return -1;
  size_t len = 0;
  if (napi_get_value_string_utf8(env, v, NULL, 0, &len) != napi_ok) return -1;
  uint8_t *buf = (uint8_t *)malloc(len + 1);
  if (!buf) return -2;
  size_t got = 0;
  if (napi_get_value_string_utf8(env, v, (char *)buf, len + 1, &got) != napi_ok) { free(buf); return -1; }
  *out = buf; *out_len = got;
  return 0;
}

static napi_value napi_run_one(napi_env env, napi_callback_info info) {
  size_t argc = 2;
  napi_value argv[2];
  if (napi_get_cb_info(env, info, &argc, argv, NULL, NULL) != napi_ok) return NULL;
  if (argc < 2) return throw_err(env, "runOne(old, new) needs two strings");
  uint8_t *ob = NULL, *nb = NULL; size_t ol = 0, nl = 0;
  int r1 = get_utf8(env, argv[0], &ob, &ol);
  int r2 = (r1 == 0) ? get_utf8(env, argv[1], &nb, &nl) : -1;
  if (r1 != 0 || r2 != 0) { free(ob); free(nb); return throw_err(env, "makefun-diff: the input is { old, new }, two strings"); }
  if (has_fffd(ob, ol) || has_fffd(nb, nl)) { free(ob); free(nb); return throw_err(env, "NEED_FALLBACK"); }
  Buf patch = {0};
  int rc = diff_one(ob, (uint32_t)ol, nb, (uint32_t)nl, &patch);
  free(ob); free(nb);
  if (rc == NEED_FALLBACK) { free(patch.p); return throw_err(env, "NEED_FALLBACK"); }
  if (rc != OK) { free(patch.p); return throw_err(env, "diff failed"); }
  napi_value ret;
  napi_status st = napi_create_string_utf8(env, (const char *)patch.p, patch.len, &ret);
  free(patch.p);
  if (st != napi_ok) return throw_err(env, "string create failed");
  return ret;
}

static napi_value napi_run_one_buf(napi_env env, napi_callback_info info) {
  size_t argc = 2;
  napi_value argv[2];
  if (napi_get_cb_info(env, info, &argc, argv, NULL, NULL) != napi_ok) return NULL;
  if (argc < 2) return throw_err(env, "runOneBuf(oldBuf, newBuf) needs two Buffers");
  void *od, *nd; size_t ol, nl;
  if (napi_get_buffer_info(env, argv[0], &od, &ol) != napi_ok ||
      napi_get_buffer_info(env, argv[1], &nd, &nl) != napi_ok) return throw_err(env, "runOneBuf needs Buffers");
  Buf patch = {0};
  int rc = diff_one((const uint8_t *)od, (uint32_t)ol, (const uint8_t *)nd, (uint32_t)nl, &patch);
  if (rc == NEED_FALLBACK) { free(patch.p); return throw_err(env, "NEED_FALLBACK"); }
  if (rc != OK) { free(patch.p); return throw_err(env, "diff failed"); }
  napi_value ret;
  if (napi_create_buffer_copy(env, patch.len, patch.p, NULL, &ret) != napi_ok) { free(patch.p); return throw_err(env, "buffer copy failed"); }
  free(patch.p);
  return ret;
}

NAPI_MODULE_INIT() {
  tune_alloc();
  napi_value runAll, runOne, runOneBuf;
  napi_create_function(env, "runAll", NAPI_AUTO_LENGTH, napi_run_all, NULL, &runAll);
  napi_create_function(env, "runOne", NAPI_AUTO_LENGTH, napi_run_one, NULL, &runOne);
  napi_create_function(env, "runOneBuf", NAPI_AUTO_LENGTH, napi_run_one_buf, NULL, &runOneBuf);
  napi_set_named_property(env, exports, "runAll", runAll);
  napi_set_named_property(env, exports, "runOne", runOne);
  napi_set_named_property(env, exports, "runOneBuf", runOneBuf);
  return exports;
}
#endif // NODE_ADDON

#ifdef NATIVE_MAIN
#include <stdio.h>
#include <time.h>

static double now_s(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec / 1e9;
}

int main(int argc, char **argv) {
  tune_alloc();
  if (argc != 3) { fprintf(stderr, "usage: diff-native <cases.json> <answers.json>\n"); return 2; }
  FILE *f = fopen(argv[1], "rb");
  if (!f) { perror("open input"); return 2; }
  fseek(f, 0, SEEK_END);
  long sz = ftell(f);
  fseek(f, 0, SEEK_SET);
  uint8_t *data = (uint8_t *)malloc(sz > 0 ? (size_t)sz : 1);
  if (!data) { fclose(f); return 2; }
  if (sz > 0 && fread(data, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); return 2; }
  fclose(f);
  double t0 = now_s();
  Case *cases = NULL; uint32_t ncases = 0;
  int rc = parse_cases(data, (size_t)sz, &cases, &ncases);
  double t1 = now_s();
  if (rc != OK) { fprintf(stderr, "parse_cases failed: %d\n", rc); return 2; }
  Buf out = {0};
  rc = run_all(cases, ncases, &out);
  double t2 = now_s();
  if (rc != OK) { fprintf(stderr, "run_all failed: %d\n", rc); return 2; }
  FILE *g = fopen(argv[2], "wb");
  if (!g) { perror("open output"); return 2; }
  if (out.len > 0 && fwrite(out.p, 1, out.len, g) != out.len) { fclose(g); return 2; }
  fclose(g);
  fprintf(stderr, "cases=%u parse=%.1fms diff+escape=%.1fms total=%.1fms out=%zu bytes\n",
          ncases, (t1 - t0) * 1000, (t2 - t1) * 1000, (t2 - t0) * 1000, out.len);
  return 0;
}
#endif // NATIVE_MAIN
