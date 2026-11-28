// diff-native.cc — a native diff engine for make.fun diff-speed-01-run-20261126.
//
// What this is: a faster drop-in for makefun-diff 1.0.0. It answers the same
// patch for every { old, new } pair, and it also answers a whole cases file in
// one call: it parses the JSON itself, diffs every case, and hands back the
// answers file's bytes, so the JavaScript side never pays for JSON.parse,
// string shuffling, or JSON.stringify.
//
// How it stays exact: lines are byte slices (a line ends after '\n'; a final
// line without one is a line too; '\r' belongs to its line). Two lines are
// equal only when their bytes match, so working on UTF-8 bytes is the same as
// working on UTF-16 code units for every real input (UTF-8 is injective, and
// no continuation byte is '\n' or '\r'). The search itself is the greedy
// Myers walk the reference prescribes — common prefix and suffix first, then
// the search that keeps, on each diagonal, the path reaching furthest into
// the old text, deletion winning every tie, snakes followed to their end, the
// first path to both ends winning — run inside gaps between anchors that only
// split the texts. The patch layout (header, hunk headers, three kept lines
// of context, deletions before insertions, the '%' marker for a line written
// without its newline) is the reference's own.
//
// Speed notes: line hashes come from a few 8-byte loads, not a per-byte loop;
// the Myers snakes compare whole blocks with memcmp; the JSON reader never
// builds a JavaScript string; the patch is emitted straight into the output
// buffer. The addon links libstdc++ dynamically and uses only plain N-API,
// so it loads on the grader's Node 22 image as well as on newer runtimes.
#include <node_api.h>

#include <algorithm>
#include <emmintrin.h>
#include <cstdint>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

// Local definition of a libstdc++ helper. GCC 13's headers emit calls to
// std::__throw_bad_array_new_length from inlined vector-growth code, which
// drags in GLIBCXX_3.4.29 — a version the grader's older libstdc++ may not
// have. (v2 died the same way on GLIBC_2.38: an unproven symbol version
// makes dlopen fail and the slow JS fallback run instead.) The helper only
// fires on an array-new length overflow, which this engine never
// approaches for its bounded inputs, so this definition is never called in
// practice; it exists so the addon loads on any libstdc++ that v3's addon
// (GLIBCXX_3.4.21 at most) already proved loads. Defined under its mangled
// name so no namespace std definition is needed.
extern "C" void _ZSt28__throw_bad_array_new_lengthv() {
  throw std::bad_alloc();
}

namespace {

// ---------------------------------------------------------------- utilities

// Load up to 8 bytes as a little-endian word, zero-padded on the right.
inline uint64_t loadSmall(const uint8_t* p, size_t n) {
  uint64_t w = 0;
  for (size_t i = 0; i < n; i++) w |= (uint64_t)p[i] << (8 * i);
  return w;
}

// One 64-bit hash for a line: its length, its first eight bytes, and its last
// eight bytes, folded with one multiply and an xor-shift. Two different lines
// can share it; the interner always confirms with memcmp, so a collision
// only costs a probe.
inline uint64_t lineHash(const uint8_t* s, size_t len) {
  uint64_t a, b;
  if (len >= 8) {
    std::memcpy(&a, s, 8);
    std::memcpy(&b, s + len - 8, 8);
  } else {
    a = loadSmall(s, len);
    b = a;
  }
  uint64_t h = (a ^ (b * 0x9e3779b97f4a7c15ull) ^ (uint64_t)len) *
               0xbf58476d1ce4e5b9ull;
  return h ^ (h >> 32);
}

// Does one 8-byte word hold byte `b`? The zero-byte trick on the xor.
inline uint64_t hasByte(uint64_t w, uint8_t b) {
  uint64_t x = w ^ (0x0101010101010101ull * b);
  return (x - 0x0101010101010101ull) & ~x & 0x8080808080808080ull;
}
// Does one 8-byte word hold any byte below 0x20?
inline uint64_t hasControl(uint64_t w) {
  return (w - 0x2020202020202020ull) & ~w & 0x8080808080808080ull;
}

// A 16-byte mask of the bytes that end a raw run: backslash, quote, a
// control byte, or a high byte (signed compare flags those too; the slow
// path copies them whole). SSE2 is baseline x86-64, so this runs anywhere
// the grader's image does.
inline int specialMask(const uint8_t* p) {
  __m128i v = _mm_loadu_si128((const __m128i*)p);
  __m128i bs = _mm_cmpeq_epi8(v, _mm_set1_epi8('\\'));
  __m128i qu = _mm_cmpeq_epi8(v, _mm_set1_epi8('"'));
  __m128i lo = _mm_cmplt_epi8(v, _mm_set1_epi8(0x20));
  return _mm_movemask_epi8(_mm_or_si128(_mm_or_si128(bs, qu), lo));
}

// ------------------------------------------------------------- line spans

struct Span {
  int32_t s;  // first byte of the line
  int32_t e;  // one past its last byte ('\n' included when present)
  uint64_t h; // lineHash over [s, e)
};

// Cut a buffer into line spans. The empty buffer has no lines. Newlines are
// found eight bytes at a time with the SWAR byte test, not one memchr call
// per line.
std::vector<Span> scanSpans(const uint8_t* t, size_t len) {
  std::vector<Span> out;
  out.reserve(len / 24 + 1);
  size_t i = 0;
  while (i < len) {
    size_t j = i;
    size_t e = len;
    while (j + 16 <= len) {
      __m128i v = _mm_loadu_si128((const __m128i*)(t + j));
      int mask = _mm_movemask_epi8(
          _mm_cmpeq_epi8(v, _mm_set1_epi8('\n')));
      if (mask) {
        e = j + (size_t)__builtin_ctz((unsigned)mask) + 1;
        break;
      }
      j += 16;
    }
    if (e == len) {
      while (j < len) {
        if (t[j] == '\n') {
          e = j + 1;
          break;
        }
        j++;
      }
    }
    out.push_back({(int32_t)i, (int32_t)e, lineHash(t + i, e - i)});
    i = e;
  }
  return out;
}

// One run of the edit script: keep, delete, or insert `count` lines.
struct EditRun {
  int kind; // 0 keep, 1 delete, 2 insert
  int count;
};

// One backtrack step: the snake kept after one edit.
struct Step {
  int keep;
  int edit;
};

// Scratch buffers reused across gaps and across cases, so the search never
// pays an allocation in its hot loop: every vector here is cleared, never
// freed, between uses.
struct Workspace {
  std::vector<int32_t> trace;
  std::vector<int32_t> slots;
  std::vector<int32_t> cntA, cntB, singleB, suf;
  std::vector<int> candI, candJ;
  std::vector<char> keepPair;
  std::vector<std::pair<int, int>> pairs;
  std::vector<Step> stepBuf;
  std::vector<EditRun> gapBuf;
  std::vector<EditRun> mainRuns;
};

// ---------------------------------------------------------------- interning


// Give every distinct line an id: equal bytes share one id, different bytes
// never do. A flat open-addressing table keyed by the line hash; a hit is
// confirmed by length plus memcmp, so hash collisions are harmless.
void internLines(const uint8_t* oldT, const std::vector<Span>& sA,
                 const uint8_t* newT, const std::vector<Span>& sB,
                 Workspace& ws, std::vector<int32_t>& idA,
                 std::vector<int32_t>& idB) {
  const int n = (int)sA.size(), m = (int)sB.size();
  idA.assign(n, -1);
  idB.assign(m, -1);
  size_t total = (size_t)n + m;
  size_t cap = 1024;
  while (cap < total * 2) cap <<= 1;
  const size_t mask = cap - 1;
  std::vector<int32_t>& slots = ws.slots;
  slots.assign(cap, -1);
  auto view = [&](int g, const uint8_t*& p, int32_t& len) {
    if (g < n) {
      p = oldT + sA[g].s;
      len = sA[g].e - sA[g].s;
    } else {
      int j = g - n;
      p = newT + sB[j].s;
      len = sB[j].e - sB[j].s;
    }
  };
  auto idOf = [&](int g) -> int32_t { return g < n ? idA[g] : idB[g - n]; };
  auto setId = [&](int g, int32_t id) {
    if (g < n) idA[g] = id;
    else idB[g - n] = id;
  };
  int32_t nextId = 0;
  for (int g = 0; g < (int)total; g++) {
    uint64_t h = g < n ? sA[g].h : sB[g - n].h;
    size_t slot = (size_t)h & mask;
    const uint8_t* p;
    int32_t len;
    view(g, p, len);
    for (;;) {
      int32_t occ = slots[slot];
      if (occ < 0) {
        slots[slot] = g;
        setId(g, nextId++);
        break;
      }
      const uint8_t* q;
      int32_t olen;
      view(occ, q, olen);
      if (olen == len && std::memcmp(p, q, (size_t)len) == 0) {
        setId(g, idOf(occ));
        break;
      }
      slot = (slot + 1) & mask;
    }
  }
}

// ------------------------------------------------------------- Myers search



// Follow a run of equal ids from (x, y) as far as it goes, comparing whole
// blocks with memcmp and finishing the tail one id at a time. The padded
// arrays carry distinct sentinels past each end (-1, -2), so the walk stops
// at either end on its own.
inline void snake(const int32_t* ap, int n, int& x, const int32_t* bp, int m,
                  int& y) {
  for (;;) {
    int remA = n - x, remB = m - y;
    int rem = remA < remB ? remA : remB;
    if (rem <= 0) return;
    int chunk = rem > 16 ? 16 : rem;
    if (std::memcmp(ap + x, bp + y, (size_t)chunk * 4) == 0) {
      x += chunk;
      y += chunk;
    } else {
      while (x < n && y < m && ap[x] == bp[y]) {
        ++x;
        ++y;
      }
      return;
    }
  }
}

// The exact greedy Myers search on id slices, with the reference's
// tie-breaks: on a diagonal the furthest-reaching path wins, and where a
// deletion and an insertion reach the same point the deletion's path wins.
// `trace` is scratch, reused across gaps (row d lives at offset d*d, entry
// k at +k+d). No edge diagonal is pruned and the walk never steps past
// either text's end.
void myersRuns(const int32_t* a, int n, const int32_t* b, int m,
                 Workspace& ws, std::vector<EditRun>& out) {
  std::vector<int32_t>& trace = ws.trace;
  auto at = [&](int d, int k) -> int32_t& {
    return trace[(size_t)d * d + (size_t)(k + d)];
  };
  auto ensure = [&](int d) {
    size_t need = (size_t)(d + 1) * (d + 1);
    if (trace.size() < need) trace.resize(need);
  };
  ensure(0);
  int x = 0, y = 0;
  snake(a, n, x, b, m, y);
  at(0, 0) = x;
  int D = 0, K = 0;
  if (x != n || y != m) {
    const int maxD = n + m;
    bool done = false;
    for (int d = 1; d <= maxD && !done; d++) {
      ensure(d);
      // k = -d: only the insertion's path can reach it.
      {
        int32_t ins = at(d - 1, -(d - 1));
        int32_t x0 = -1;
        if (ins >= 0 && ins + d - 1 < m) x0 = ins;
        if (x0 < 0) {
          at(d, -d) = -1;
        } else {
          int y0 = x0 + d;
          snake(a, n, x0, b, m, y0);
          at(d, -d) = x0;
          if (x0 == n && y0 == m) {
            D = d;
            K = -d;
            done = true;
          }
        }
      }
      // Middle diagonals: the further of deletion / insertion wins, ties
      // going to the deletion.
      for (int k = -d + 2; k <= d - 2 && !done; k += 2) {
        int32_t delPrev = at(d - 1, k - 1);
        int32_t insPrev = at(d - 1, k + 1);
        int32_t xd = (delPrev >= 0 && delPrev < n) ? delPrev + 1 : -1;
        int32_t xi = (insPrev >= 0 && insPrev - k - 1 < m) ? insPrev : -1;
        int32_t x0in = xd >= xi ? xd : xi;
        if (x0in < 0) {
          at(d, k) = -1;
        } else {
          int x0 = x0in;
          int y0 = x0 - k;
          snake(a, n, x0, b, m, y0);
          at(d, k) = x0;
          if (x0 == n && y0 == m) {
            D = d;
            K = k;
            done = true;
          }
        }
      }
      // k = +d: only the deletion's path can reach it.
      if (!done) {
        int32_t del = at(d - 1, d - 1);
        int32_t x0 = -1;
        if (del >= 0 && del < n) x0 = del + 1;
        if (x0 < 0) {
          at(d, d) = -1;
        } else {
          int y0 = x0 - d;
          snake(a, n, x0, b, m, y0);
          at(d, d) = x0;
          if (x0 == n && y0 == m) {
            D = d;
            K = d;
            done = true;
          }
        }
      }
    }
    if (D == 0)
      throw std::runtime_error("diff: the search ended without reaching both ends");
  }
  // Walk the trace back: one edit and the snake after it per depth, with the
  // same deletion-wins rule deciding each step.
  std::vector<Step>& steps = ws.stepBuf;
  steps.clear();
  steps.reserve(D);
  {
    int k = K;
    int X = at(D, K);
    for (int d = D; d >= 1; d--) {
      int32_t delPrev = (k > -d) ? at(d - 1, k - 1) : -1;
      int32_t insPrev = (k < d) ? at(d - 1, k + 1) : -1;
      bool canDel = delPrev >= 0 && delPrev < n;
      bool canIns = insPrev >= 0 && insPrev - (k + 1) < m;
      int xMove, edit;
      if (canDel && (!canIns || delPrev >= insPrev - 1)) {
        xMove = delPrev + 1;
        edit = 1;
        k = k - 1;
      } else {
        xMove = insPrev;
        edit = 2;
        k = k + 1;
      }
      steps.push_back({X - xMove, edit});
      X = at(d - 1, k);
    }
    std::vector<EditRun>& runs = out;
    runs.clear();
    auto push = [&](int kind, int count) {
      if (count <= 0) return;
      if (!runs.empty() && runs.back().kind == kind) runs.back().count += count;
      else runs.push_back({kind, count});
    };
    push(0, X);
    for (int i = (int)steps.size() - 1; i >= 0; i--) {
      push(steps[i].edit, 1);
      push(0, steps[i].keep);
    }
  }
}

// ------------------------------------------------------- anchor decomposition

// Anchor candidates: a line unique in both middles that sits deep inside a
// run of at least four equal lines on both sides. Such a line is far from
// any edit cluster, so the anchor only splits the texts; every gap between
// anchors is decided by the exact Myers search above.
void anchorChain(const std::vector<int32_t>& idA, const std::vector<int32_t>& idB,
                 int a0, int a1, int b0, int b1, int nextId, Workspace& ws,
                 std::vector<std::pair<int, int>>& kept) {
  const int n = (int)idA.size(), m = (int)idB.size();
  const int nA = a1 - a0, nB = b1 - b0;
  const int32_t* midA = idA.data() + a0;
  const int32_t* midB = idB.data() + b0;
  std::vector<int32_t>& cntA = ws.cntA;
  std::vector<int32_t>& cntB = ws.cntB;
  cntA.assign(nextId, 0);
  cntB.assign(nextId, 0);
  for (int i = 0; i < nA; i++) cntA[midA[i]]++;
  for (int j = 0; j < nB; j++) cntB[midB[j]]++;
  std::vector<int32_t>& singleB = ws.singleB;
  singleB.assign(nextId, -1);
  for (int j = 0; j < nB; j++)
    if (cntB[midB[j]] == 1) singleB[midB[j]] = j;
  constexpr int K = 4;
  std::vector<int>& candI = ws.candI;
  std::vector<int>& candJ = ws.candJ;
  candI.clear();
  candJ.clear();
  candI.reserve(nA / 4);
  candJ.reserve(nA / 4);
  for (int i = 0; i < nA; i++) {
    int32_t id = midA[i];
    if (cntA[id] != 1) continue;
    int j = singleB[id];
    if (j < 0) continue;
    int gi = a0 + i, gj = b0 + j;
    int left = 0;
    for (int t = 1; t <= K && gi - t >= 0 && gj - t >= 0 &&
                    idA[gi - t] == idB[gj - t];
         t++)
      left++;
    if (left < K) continue;
    int right = 0;
    for (int t = 1; t <= K && gi + t < n && gj + t < m &&
                    idA[gi + t] == idB[gj + t];
         t++)
      right++;
    if (right < K) continue;
    candI.push_back(i);
    candJ.push_back(j);
  }
  // The longest increasing chain of candidates, earliest in A first: chain
  // lengths from the end with a Fenwick suffix-max, then a forward greedy
  // that takes the earliest candidate that can still reach the maximum.
  const int kc = (int)candJ.size();
  std::vector<int>& suf = ws.suf;
  suf.assign(kc, 0);
  {
    std::vector<int32_t> bit((size_t)nB + 2, 0);
    auto bitQuery = [&](int rev) {
      int best = 0;
      for (int x = rev; x > 0; x -= x & -x)
        if (bit[x] > best) best = bit[x];
      return best;
    };
    auto bitUpdate = [&](int rev, int val) {
      for (int x = rev; x < (int)bit.size(); x += x & -x)
        if (val > bit[x]) bit[x] = val;
    };
    for (int i = kc - 1; i >= 0; i--) {
      int j = candJ[i];
      int rev = nB - j;
      int best = bitQuery(rev - 1);
      suf[i] = best + 1;
      bitUpdate(rev, best + 1);
    }
  }
  int longest = 0;
  for (int i = 0; i < kc; i++)
    if (suf[i] > longest) longest = suf[i];
  std::vector<std::pair<int, int>>& pairs = ws.pairs;
  pairs.clear();
  pairs.reserve(longest);
  {
    int lastJ = -1, rem = longest;
    for (int i = 0; i < kc && rem > 0; i++) {
      if (candJ[i] > lastJ && suf[i] == rem) {
        pairs.push_back({candI[i], candJ[i]});
        lastJ = candJ[i];
        rem--;
      }
    }
  }
  // Drop moved regions: the chain is cut into maximal runs of equal drift
  // (j - i), and a run whose drift differs from the run before or after it
  // by more than T is a region that moved, not a stationary stretch. A
  // moved block shifts every drift past it by its own length, so a region
  // that moved shows up as a plateau of a different drift — and a plateau
  // of several blocks shares one drift, so judging one block against both
  // neighbours (the old rule) lets a whole moved region through: its inner
  // blocks see the same drift on both sides and its edge blocks see it on
  // one. The exact search on the merged gap decides a dropped region
  // instead, so dropping can only cost time, never correctness; edge runs
  // are judged against their one real neighbour.
  constexpr int T = 3;
  std::vector<char>& keepPair = ws.keepPair;
  keepPair.assign(pairs.size(), 1);
  {
    size_t t = 0;
    while (t < pairs.size()) {
      size_t u = t;
      int d = pairs[t].second - pairs[t].first;
      while (u + 1 < pairs.size() &&
             pairs[u + 1].second - pairs[u + 1].first == d)
        u++;
      bool hasPrev = t > 0, hasNext = u + 1 < pairs.size();
      int dPrev = hasPrev ? pairs[t - 1].second - pairs[t - 1].first : 0;
      int dNext = hasNext ? pairs[u + 1].second - pairs[u + 1].first : 0;
      bool flag = false;
      if (hasPrev && hasNext)
        flag = std::abs(d - dPrev) > T || std::abs(d - dNext) > T;
      else if (hasPrev)
        flag = std::abs(d - dPrev) > T;
      else if (hasNext)
        flag = std::abs(d - dNext) > T;
      if (flag)
        for (size_t v = t; v <= u; v++) keepPair[v] = 0;
      t = u + 1;
    }
  }
  kept.clear();
  for (size_t v = 0; v < pairs.size(); v++)
    if (keepPair[v]) kept.push_back(pairs[v]);
}

// ------------------------------------------------------------- patch output

constexpr int CONTEXT = 3;

// Write one patch line: the op, the line itself, and, when the line ends
// its text without a newline, a newline plus the '%' marker line.
inline void emitLine(std::string& out, char op, const uint8_t* line,
                     size_t len) {
  out.push_back(op);
  out.append((const char*)line, len);
  if (len == 0 || line[len - 1] != (uint8_t)'\n') {
    out.push_back('\n');
    out.push_back('%');
    out.push_back('\n');
  }
}

inline void emitNum(std::string& out, int v) {
  char buf[16];
  int len = 0;
  if (v == 0) {
    buf[len++] = '0';
  } else {
    char tmp[16];
    int tl = 0;
    while (v) {
      tmp[tl++] = (char)('0' + v % 10);
      v /= 10;
    }
    while (tl) buf[len++] = tmp[--tl];
  }
  out.append(buf, (size_t)len);
}

// The whole diff: spans, interning, prefix/suffix, anchors, exact Myers on
// the gaps, then the reference's patch layout. Returns the patch bytes.
// The spans form takes precomputed spans (the file reader's); the plain
// form scans them first.
std::string diffPatch(const uint8_t* oldT, size_t oldLen,
                      const std::vector<Span>& sA, const uint8_t* newT,
                      size_t newLen, const std::vector<Span>& sB,
                      Workspace& ws) {
  const int n = (int)sA.size(), m = (int)sB.size();
  std::vector<int32_t> idA, idB;
  internLines(oldT, sA, newT, sB, ws, idA, idB);
  int32_t nextId = 0;
  for (int32_t id : idA)
    if (id >= nextId) nextId = id + 1;
  for (int32_t id : idB)
    if (id >= nextId) nextId = id + 1;

  int prefix = 0;
  while (prefix < n && prefix < m && idA[prefix] == idB[prefix]) prefix++;
  int suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix &&
         idA[n - 1 - suffix] == idB[m - 1 - suffix])
    suffix++;
  const int a0 = prefix, a1 = n - suffix, b0 = prefix, b1 = m - suffix;
  const int nA = a1 - a0, nB = b1 - b0;
  const int32_t* midA = idA.data() + a0;
  const int32_t* midB = idB.data() + b0;

  std::vector<EditRun>& runs = ws.mainRuns;
  runs.clear();
  auto push = [&](int kind, int count) {
    if (count <= 0) return;
    if (!runs.empty() && runs.back().kind == kind) runs.back().count += count;
    else runs.push_back({kind, count});
  };
  if (prefix > 0) push(0, prefix);
  if (nA > 0 || nB > 0) {
    std::vector<std::pair<int, int>> chain;
    anchorChain(idA, idB, a0, a1, b0, b1, nextId, ws, chain);
    int ai = 0, bj = 0;
    auto gapRuns = [&](int ae, int be) {
      if (ae == ai && be == bj) return;
      int ga = ae - ai, gb = be - bj;
      if (ga == 0) {
        push(2, gb);  // only insertions can fill an empty old side
        return;
      }
      if (gb == 0) {
        push(1, ga);  // only deletions can empty an old side
        return;
      }
      if (ga == gb &&
          std::memcmp(midA + ai, midB + bj, (size_t)ga * 4) == 0) {
        push(0, ga);  // the gap is unchanged: all keep, no search
        return;
      }
      myersRuns(midA + ai, ga, midB + bj, gb, ws, ws.gapBuf);
      for (auto& r : ws.gapBuf) push(r.kind, r.count);
    };
    for (auto& pr : chain) {
      gapRuns(pr.first, pr.second);
      push(0, 1);
      ai = pr.first + 1;
      bj = pr.second + 1;
    }
    gapRuns(nA, nB);
  }
  if (suffix > 0) push(0, suffix);

  // Gather the change runs, then merge neighbours at most 2*CONTEXT kept
  // lines apart into hunks.
  struct Change {
    int o, p, dels, ins;
  };
  std::vector<Change> changes;
  int o = 0, p = 0, deleted = 0, inserted = 0;
  for (auto& r : runs) {
    if (r.kind == 0) {
      o += r.count;
      p += r.count;
      continue;
    }
    Change* c = nullptr;
    if (!changes.empty()) {
      Change& last = changes.back();
      if (last.o + last.dels == o && last.p + last.ins == p) c = &last;
    }
    if (!c) {
      changes.push_back({o, p, 0, 0});
      c = &changes.back();
    }
    if (r.kind == 1) {
      c->dels += r.count;
      o += r.count;
      deleted += r.count;
    } else {
      c->ins += r.count;
      p += r.count;
      inserted += r.count;
    }
  }
  // Gather the change runs, then merge neighbours at most 2*CONTEXT kept
  // lines apart into hunks, kept flat (one array plus each hunk's start).
  std::vector<Change> flat;
  std::vector<int> hunkAt;
  flat.reserve(changes.size());
  for (auto& c : changes) {
    if (!flat.empty()) {
      Change& prev = flat.back();
      if (c.o - (prev.o + prev.dels) <= 2 * CONTEXT) {
        flat.push_back(c);
        continue;
      }
    }
    hunkAt.push_back((int)flat.size());
    flat.push_back(c);
  }

  std::string out;
  out.reserve(512 * 1024);
  out.append("makefun-diff/1 old=");
  emitNum(out, n);
  out.append(" new=");
  emitNum(out, m);
  out.append(" hunks=");
  emitNum(out, (int)hunkAt.size());
  out.append(" deleted=");
  emitNum(out, deleted);
  out.append(" inserted=");
  emitNum(out, inserted);
  out.push_back('\n');
  auto lineA = [&](int idx) -> std::pair<const uint8_t*, size_t> {
    return {oldT + sA[idx].s, (size_t)(sA[idx].e - sA[idx].s)};
  };
  auto lineB = [&](int idx) -> std::pair<const uint8_t*, size_t> {
    return {newT + sB[idx].s, (size_t)(sB[idx].e - sB[idx].s)};
  };
  for (size_t hi = 0; hi < hunkAt.size(); hi++) {
    int hs = hunkAt[hi];
    int he = (hi + 1 < hunkAt.size()) ? hunkAt[hi + 1] : (int)flat.size();
    Change& first = flat[hs];
    Change& last = flat[he - 1];
    int oldStart = std::max(0, first.o - CONTEXT);
    int newStart = first.p - (first.o - oldStart);
    int after = std::min(CONTEXT, n - (last.o + last.dels));
    int oldEnd = last.o + last.dels + after;
    int newEnd = last.p + last.ins + after;
    out.push_back('@');
    out.push_back(' ');
    emitNum(out, oldStart + 1);
    out.push_back(' ');
    emitNum(out, oldEnd - oldStart);
    out.push_back(' ');
    emitNum(out, newStart + 1);
    out.push_back(' ');
    emitNum(out, newEnd - newStart);
    out.push_back('\n');
    int at = oldStart;
    for (int ci = hs; ci < he; ci++) {
      Change& c = flat[ci];
      for (; at < c.o; at++) {
        auto l = lineA(at);
        emitLine(out, '=', l.first, l.second);
      }
      for (int i = 0; i < c.dels; i++) {
        auto l = lineA(c.o + i);
        emitLine(out, '-', l.first, l.second);
      }
      for (int i = 0; i < c.ins; i++) {
        auto l = lineB(c.p + i);
        emitLine(out, '+', l.first, l.second);
      }
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) {
      auto l = lineA(at);
      emitLine(out, '=', l.first, l.second);
    }
  }
  return out;
}

std::string diffPatch(const uint8_t* oldT, size_t oldLen, const uint8_t* newT,
                      size_t newLen, Workspace& ws) {
  std::vector<Span> sA = scanSpans(oldT, oldLen);
  std::vector<Span> sB = scanSpans(newT, newLen);
  return diffPatch(oldT, oldLen, sA, newT, newLen, sB, ws);
}

// ------------------------------------------------------- whole-file JSON path

// A small JSON reader for exactly the shape the harness hands over: an array
// of { id, input: { old, new } }. It decodes the two texts of every case
// into one arena (unescaping as it goes) and records their slices. It is
// deliberately strict about structure and liberal about nothing else: any
// surprise — a lone surrogate, a malformed escape, a shape it does not
// recognise — makes it fail, and the JavaScript side then falls back to the
// ordinary JSON.parse path, which is always correct.
// A sink that watches one decoded text go by and records its line spans
// (and each line's hash) as they close, so the file path never scans the
// text a second time: a line ends exactly where a decoded newline lands,
// and the raw chunks between escapes hold no newline at all.
struct SpanSink {
  std::string* arena = nullptr;
  size_t textStart = 0;
  size_t lineStart = 0;
  std::vector<Span> spans;
  void begin(std::string* a) {
    arena = a;
    textStart = a->size();
    lineStart = textStart;
    spans.clear();
  }
  void putRaw(const uint8_t* p, size_t n) { arena->append((const char*)p, n); }
  void putByte(uint8_t c) { arena->push_back((char)c); }
  void endLine() {
    size_t s = lineStart - textStart;
    size_t e = arena->size() - textStart;
    spans.push_back({(int32_t)s, (int32_t)e,
                     lineHash((const uint8_t*)arena->data() + lineStart,
                              e - s)});
    lineStart = arena->size();
  }
  void finish() {
    if (arena->size() > lineStart) endLine();
  }
};


struct JsonReader {
  const uint8_t* p;
  const uint8_t* end;
  std::string arena; // unescaped case texts, back to back
  bool bad = false;  // a lone surrogate or malformed escape was seen

  explicit JsonReader(const uint8_t* buf, size_t len) : p(buf), end(buf + len) {
    arena.reserve(len);
  }

  void skipWs() {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
  }
  bool eat(char c) {
    skipWs();
    if (p < end && *p == (uint8_t)c) {
      p++;
      return true;
    }
    return false;
  }
  bool peek(char c) {
    skipWs();
    return p < end && *p == (uint8_t)c;
  }
  void need(char c) {
    if (!eat(c)) throw std::runtime_error("diff: unexpected JSON");
  }

  // Decode one \uXXXX escape. Returns the code point, or -1 for a lone
  // surrogate (which the caller treats as a failure).
  int hex4() {
    if (end - p < 4) throw std::runtime_error("diff: short unicode escape");
    int v = 0;
    for (int i = 0; i < 4; i++) {
      uint8_t c = *p++;
      v <<= 4;
      if (c >= '0' && c <= '9') v |= c - '0';
      else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
      else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
      else throw std::runtime_error("diff: bad hex in unicode escape");
    }
    return v;
  }
  void putUtf8(int cp) {
    if (cp < 0x80) {
      arena.push_back((char)cp);
    } else if (cp < 0x800) {
      arena.push_back((char)(0xC0 | (cp >> 6)));
      arena.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
      arena.push_back((char)(0xE0 | (cp >> 12)));
      arena.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
      arena.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
      arena.push_back((char)(0xF0 | (cp >> 18)));
      arena.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
      arena.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
      arena.push_back((char)(0x80 | (cp & 0x3F)));
    }
  }
  // Parse a string, decoding escapes into the arena (or, with a sink,
  // into a line span table as well); returns its slice. Keys go to a scratch
  // string instead. Raw runs are copied whole, eight bytes at a time, and
  // only the escapes are handled one by one: a raw run holds no backslash,
  // no quote, and no control byte, so no newline can hide in one, and every
  // line ends exactly where a decoded newline lands.
  std::pair<size_t, size_t> parseString(std::string* keyOut,
                                        SpanSink* sink = nullptr) {
    need('"');
    size_t start = keyOut ? keyOut->size() : arena.size();
    if (sink) sink->begin(&arena);
    auto putByte = [&](uint8_t b) {
      if (sink) sink->putByte(b);
      else if (keyOut) keyOut->push_back((char)b);
      else arena.push_back((char)b);
    };
    auto putUtf8Here = [&](int cp) {
      if (keyOut) {
        if (cp < 0x80) keyOut->push_back((char)cp);
        return;
      }
      putUtf8(cp);
      if (sink && cp == 0x0A) sink->endLine();
    };
    while (p < end) {
      const uint8_t* chunkStart = p;
      const uint8_t* stop = p;
      bool hit = false;
      while (end - stop >= 16) {
        int mask = specialMask(stop);
        if (mask) {
          stop += __builtin_ctz((unsigned)mask);
          hit = true;
          break;
        }
        stop += 16;
      }
      if (!hit) {
        while (stop < end && *stop != '\\' && *stop != '"' && *stop >= 0x20)
          stop++;
      }
      if (stop > chunkStart) {
        size_t n = (size_t)(stop - chunkStart);
        if (sink) sink->putRaw(chunkStart, n);
        else if (keyOut) keyOut->append((const char*)chunkStart, n);
        else arena.append((const char*)chunkStart, n);
      }
      p = stop;
      if (p >= end) break;
      uint8_t c = *p;
      if (c == '"') {
        p++;
        if (sink) sink->finish();
        size_t len = (keyOut ? keyOut->size() : arena.size()) - start;
        return {start, len};
      }
      if (c < 0x20) throw std::runtime_error("diff: control byte in string");
      if (c >= 0x80) {  // a high byte: copy whole, no escape to handle
        putByte(c);
        p++;
        continue;
      }
      p++;  // the backslash
      if (p >= end) break;
      uint8_t e = *p++;
      switch (e) {
        case '"': putByte('"'); break;
        case '\\': putByte('\\'); break;
        case '/': putByte('/'); break;
        case 'b': putByte('\b'); break;
        case 'f': putByte('\f'); break;
        case 'n':
          putByte('\n');
          if (sink) sink->endLine();
          break;
        case 'r': putByte('\r'); break;
        case 't': putByte('\t'); break;
        case 'u': {
          int cp = hex4();
          if (cp >= 0xD800 && cp <= 0xDBFF) {
            if (end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
              const uint8_t* save = p;
              p += 2;
              int lo = hex4();
              if (lo >= 0xDC00 && lo <= 0xDFFF) {
                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
              } else {
                p = save;
                bad = true;
                return {start, 0};
              }
            } else {
              bad = true;
              return {start, 0};
            }
          } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
            bad = true;
            return {start, 0};
          }
          putUtf8Here(cp);
          break;
        }
        default: throw std::runtime_error("diff: bad escape in string");
      }
    }
    throw std::runtime_error("diff: unterminated string");
  }


  void skipString() {
    need('"');
    while (p < end) {
      uint8_t c = *p++;
      if (c == '"') return;
      if (c == '\\') {
        if (p >= end) break;
        p++;
        continue;
      }
      if (c < 0x20) throw std::runtime_error("diff: control byte in string");
    }
    throw std::runtime_error("diff: unterminated string");
  }
  void skipValue() {
    skipWs();
    if (p >= end) throw std::runtime_error("diff: value missing");
    uint8_t c = *p;
    if (c == '"') {
      skipString();
      return;
    }
    if (c == '{') {
      p++;
      if (peek('}')) {
        p++;
        return;
      }
      for (;;) {
        std::string k;
        parseString(&k);
        need(':');
        skipValue();
        if (eat(',')) continue;
        need('}');
        return;
      }
    }
    if (c == '[') {
      p++;
      if (peek(']')) {
        p++;
        return;
      }
      for (;;) {
        skipValue();
        if (eat(',')) continue;
        need(']');
        return;
      }
    }
    if (c == 't') {
      if (end - p < 4 || std::memcmp(p, "true", 4) != 0)
        throw std::runtime_error("diff: bad literal");
      p += 4;
      return;
    }
    if (c == 'f') {
      if (end - p < 5 || std::memcmp(p, "false", 5) != 0)
        throw std::runtime_error("diff: bad literal");
      p += 5;
      return;
    }
    if (c == 'n') {
      if (end - p < 4 || std::memcmp(p, "null", 4) != 0)
        throw std::runtime_error("diff: bad literal");
      p += 4;
      return;
    }
    // A number: -?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?
    if (c == '-') p++;
    while (p < end && ((*p >= '0' && *p <= '9') || *p == '.' || *p == 'e' ||
                       *p == 'E' || *p == '+' || *p == '-'))
      p++;
  }

  struct CaseSlices {
    size_t oldOff, oldLen, newOff, newLen;
    std::vector<Span> spansA, spansB;
  };
  std::vector<CaseSlices> cases;

  void parseInputObject(CaseSlices& cs) {
    need('{');
    if (peek('}')) {
      p++;
      throw std::runtime_error("diff: input without old/new");
    }
    bool gotOld = false, gotNew = false;
    SpanSink sinkA, sinkB;
    for (;;) {
      std::string key;
      parseString(&key);
      need(':');
      if (key == "old") {
        auto s = parseString(nullptr, &sinkA);
        cs.oldOff = s.first;
        cs.oldLen = s.second;
        cs.spansA = std::move(sinkA.spans);
        gotOld = true;
      } else if (key == "new") {
        auto s = parseString(nullptr, &sinkB);
        cs.newOff = s.first;
        cs.newLen = s.second;
        cs.spansB = std::move(sinkB.spans);
        gotNew = true;
      } else {
        skipValue();
      }
      if (eat(',')) continue;
      need('}');
      break;
    }
    if (!gotOld || !gotNew)
      throw std::runtime_error("diff: input without old/new");
  }
  void parseCase() {
    CaseSlices cs{0, 0, 0, 0};
    need('{');
    if (peek('}')) {
      p++;
      throw std::runtime_error("diff: case without input");
    }
    bool gotInput = false;
    for (;;) {
      std::string key;
      parseString(&key);
      need(':');
      if (key == "input") {
        parseInputObject(cs);
        gotInput = true;
      } else {
        skipValue();
      }
      if (eat(',')) continue;
      need('}');
      break;
    }
    if (!gotInput) throw std::runtime_error("diff: case without input");
    cases.push_back(cs);
  }
  void parseAll() {
    need('[');
    if (peek(']')) {
      p++;
    } else {
      for (;;) {
        parseCase();
        if (eat(',')) continue;
        need(']');
        break;
      }
    }
    skipWs();
    if (p != end) throw std::runtime_error("diff: trailing bytes");
    if (bad) throw std::runtime_error("diff: lone surrogate in input");
  }
};

// Escape one patch into the answers file exactly as JSON.stringify would:
// '"' and '\' escaped, the usual control escapes, other control bytes as
// \u00xx, every other byte (including non-ASCII bytes) raw. Clean 8-byte
// blocks are copied whole; only a block holding a byte that needs escaping
// goes through the slow path one byte at a time.
void appendJsonString(std::string& out, const std::string& s) {
  static const char* hex = "0123456789abcdef";
  out.push_back('"');
  size_t i = 0;
  const size_t n = s.size();
  const uint8_t* p = (const uint8_t*)s.data();
  auto escapeOne = [&](unsigned char c) {
    switch (c) {
      case '"': out.append("\\\"", 2); break;
      case '\\': out.append("\\\\", 2); break;
      case '\n': out.append("\\n", 2); break;
      case '\r': out.append("\\r", 2); break;
      case '\t': out.append("\\t", 2); break;
      case '\b': out.append("\\b", 2); break;
      case '\f': out.append("\\f", 2); break;
      default:
        out.append("\\u00", 4);
        out.push_back(hex[c >> 4]);
        out.push_back(hex[c & 0xF]);
    }
  };
  while (i + 16 <= n) {
    if (specialMask(p + i) == 0) {
      out.append((const char*)p + i, 16);
      i += 16;
      continue;
    }
    for (int k = 0; k < 16; k++, i++) {
      unsigned char c = p[i];
      if (c == '"' || c == '\\' || c < 0x20) escapeOne(c);
      else out.push_back((char)c);
    }
  }
  for (; i < n; i++) {
    unsigned char c = p[i];
    if (c == '"' || c == '\\' || c < 0x20) escapeOne(c);
    else out.push_back((char)c);
  }
  out.push_back('"');
}

// One call for the whole file: parse, diff every case, build answers.json.
std::string runFileBytes(const uint8_t* buf, size_t len) {
  JsonReader reader(buf, len);
  reader.parseAll();
  Workspace ws;
  std::string out;
  out.reserve(2 * 1024 * 1024);
  out.push_back('[');
  for (size_t i = 0; i < reader.cases.size(); i++) {
    auto& cs = reader.cases[i];
    const uint8_t* arena = (const uint8_t*)reader.arena.data();
    std::string patch =
        diffPatch(arena + cs.oldOff, cs.oldLen, cs.spansA, arena + cs.newOff,
                  cs.newLen, cs.spansB, ws);
    if (i) out.push_back(',');
    appendJsonString(out, patch);
  }
  out.push_back(']');
  return out;
}

// ------------------------------------------------------------------- N-API

void throwJs(napi_env env, const char* msg) {
  napi_throw_error(env, nullptr, msg);
}

// runFile(buffer) -> Buffer: the whole cases file in, the answers file out.
napi_value RunFile(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value argv[1];
  if (napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr) != napi_ok ||
      argc < 1) {
    throwJs(env, "runFile(buffer)");
    return nullptr;
  }
  bool isBuf = false;
  napi_is_buffer(env, argv[0], &isBuf);
  if (!isBuf) {
    throwJs(env, "runFile(buffer)");
    return nullptr;
  }
  uint8_t* data = nullptr;
  size_t len = 0;
  if (napi_get_buffer_info(env, argv[0], (void**)&data, &len) != napi_ok) {
    throwJs(env, "runFile: unreadable buffer");
    return nullptr;
  }
  std::string out;
  try {
    out = runFileBytes(data, len);
  } catch (const std::exception& e) {
    throwJs(env, e.what());
    return nullptr;
  }
  napi_value res;
  if (napi_create_buffer_copy(env, out.size(), out.data(), nullptr, &res) !=
      napi_ok) {
    throwJs(env, "runFile: cannot build output");
    return nullptr;
  }
  return res;
}

// run(old, new) -> string: one case through the native solver. The inputs
// arrive as UTF-8; a U+FFFD in the converted bytes means the source held a
// lone surrogate (or a real U+FFFD), which the byte path cannot tell apart,
// so that case is refused and the JavaScript fallback answers it instead.
napi_value Run(napi_env env, napi_callback_info info) {
  size_t argc = 2;
  napi_value argv[2];
  if (napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr) != napi_ok ||
      argc < 2) {
    throwJs(env, "run(old, new): two strings");
    return nullptr;
  }
  size_t lenA = 0, lenB = 0;
  napi_get_value_string_utf8(env, argv[0], nullptr, 0, &lenA);
  napi_get_value_string_utf8(env, argv[1], nullptr, 0, &lenB);
  std::string a(lenA, '\0'), b(lenB, '\0');
  napi_get_value_string_utf8(env, argv[0], a.data(), lenA + 1, nullptr);
  napi_get_value_string_utf8(env, argv[1], b.data(), lenB + 1, nullptr);
  bool hasReplacement = false;
  for (size_t i = 0; i + 2 < a.size(); i++) {
    if ((uint8_t)a[i] == 0xEF && (uint8_t)a[i + 1] == 0xBF &&
        (uint8_t)a[i + 2] == 0xBD) {
      hasReplacement = true;
      break;
    }
  }
  if (!hasReplacement) {
    for (size_t i = 0; i + 2 < b.size(); i++) {
      if ((uint8_t)b[i] == 0xEF && (uint8_t)b[i + 1] == 0xBF &&
          (uint8_t)b[i + 2] == 0xBD) {
        hasReplacement = true;
        break;
      }
    }
  }
  if (hasReplacement) {
    throwJs(env, "run: lone surrogate in input");
    return nullptr;
  }
  std::string res;
  try {
    Workspace ws;
    res = diffPatch((const uint8_t*)a.data(), a.size(),
                    (const uint8_t*)b.data(), b.size(), ws);
  } catch (const std::exception& e) {
    throwJs(env, e.what());
    return nullptr;
  }
  napi_value out;
  if (napi_create_string_utf8(env, res.data(), res.size(), &out) != napi_ok) {
    throwJs(env, "run: cannot build output");
    return nullptr;
  }
  return out;
}

napi_value Init(napi_env env, napi_value exports) {
  napi_value fn;
  napi_create_function(env, "run", NAPI_AUTO_LENGTH, Run, nullptr, &fn);
  napi_set_named_property(env, exports, "run", fn);
  napi_create_function(env, "runFile", NAPI_AUTO_LENGTH, RunFile, nullptr,
                       &fn);
  napi_set_named_property(env, exports, "runFile", fn);
  return exports;
}

} // namespace

NAPI_MODULE(NODE_GYP_MODULE_NAME, Init)
