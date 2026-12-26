// Nearest neighbours for 8-bit descriptors through a short list: DashPairMatcher(fast=True).
//
// The signs of a descriptor's numbers say much of what the numbers say (LDAHash, Strecha et al., TPAMI 2012), and 128 of them fit in 16 bytes. So for
// every row of A, the rows of B are first ranked by how many signs differ. Those with the LIST fewest differences, and all that tie with the last of
// these, are its short list, and only they are compared exactly. The result can miss the nearest row, but the distances it gives are exact, and it is
// the same on every processor and with any number of threads. ba is the nearest row of A among the rows that had a row of B on their list.
#include "core.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include "parallel.hpp"
#include "simd.hpp"
namespace core {
namespace {
// Columns of B are packed in panels of COLS. Rows go through BLOCK panels at a time, which stay in the fastest cache, and are finished ROWS at a time.
constexpr int COLS = 128, LIST = 16, BLOCK = 4, ROWS = 16;

// Signs travel in groups: four to a byte, or eight where the processor counts bits itself. A panel holds, for each group, its value in every column.
struct Kernel {
  const char* name; int group;
  void (*scan)(const uint8_t* row, int groups, const uint8_t* q, int np, uint8_t* out);  // how many signs of a row differ from each column of np panels
  void (*marks)(const uint8_t* h, int words, int step, int c, uint64_t* out);            // which of 64 bytes are at most c, for every step-th 64
};

// How many of four signs differ between a group of the row (first index) and one of a column (second, repeated for wide registers). The processor looks up
// 16 to 64 of these with one instruction, as in André et al., "Cache locality is not enough" (VLDB 2015).
struct Table { alignas(64) uint8_t t[16][32]; Table() { for (int v = 0; v < 16; v++) for (int i = 0; i < 32; i++) t[v][i] = (uint8_t)__builtin_popcount(v ^ (i & 15)); } };
const Table table;

#if defined(__ARM_NEON) && defined(__aarch64__)
void scan_neon(const uint8_t* row, int groups, const uint8_t* q, int np, uint8_t* out) {
  for (int p = 0; p < np; p++, q += (size_t)groups * COLS, out += COLS) {
    uint8x16_t c[8]; for (auto& x : c) x = vdupq_n_u8(0);
    for (int g = 0; g < groups; g++) { const uint8x16_t t = vld1q_u8(table.t[row[g]]); const uint8_t* v = q + (size_t)g * COLS;
#pragma GCC unroll 8
      for (int i = 0; i < 8; i++) c[i] = vaddq_u8(c[i], vqtbl1q_u8(t, vld1q_u8(v + 16 * i))); }
    for (int i = 0; i < 8; i++) vst1q_u8(out + 16 * i, c[i]);
  }
}
void marks_neon(const uint8_t* h, int words, int step, int c, uint64_t* out) {
  const uint8x16_t t = vdupq_n_u8((uint8_t)c), bit = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
  for (int w = 0; w < words; w++, h += 64 * step) { uint8x16_t m[4]; for (int i = 0; i < 4; i++) m[i] = vandq_u8(vcleq_u8(vld1q_u8(h + 16 * i), t), bit);
    const uint8x16_t s = vpaddq_u8(vpaddq_u8(m[0], m[1]), vpaddq_u8(m[2], m[3])); out[w] = vgetq_lane_u64(vreinterpretq_u64_u8(vpaddq_u8(s, s)), 0); }
}
#else
void scan256(const uint8_t* row, int groups, const uint8_t* q, int np, uint8_t* out) {
  for (int p = 0; p < np; p++, q += (size_t)groups * COLS, out += COLS) {
    __m256i c[4]; for (auto& x : c) x = _mm256_setzero_si256();
    for (int g = 0; g < groups; g++) { const __m256i t = _mm256_load_si256((const __m256i*)table.t[row[g]]); const uint8_t* v = q + (size_t)g * COLS;
#pragma GCC unroll 4
      for (int i = 0; i < 4; i++) c[i] = _mm256_add_epi8(c[i], _mm256_shuffle_epi8(t, _mm256_load_si256((const __m256i*)(v + 32 * i)))); }
    for (int i = 0; i < 4; i++) _mm256_storeu_si256((__m256i*)(out + 32 * i), c[i]);
  }
}
void marks256(const uint8_t* h, int words, int step, int c, uint64_t* out) {
  const __m256i t = _mm256_set1_epi8((char)c);
  for (int w = 0; w < words; w++, h += 64 * step) { const __m256i a = _mm256_loadu_si256((const __m256i*)h), b = _mm256_loadu_si256((const __m256i*)(h + 32));
    out[w] = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_min_epu8(a, t), a)) | (uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_min_epu8(b, t), b)) << 32; }
}
#endif
#if defined(__x86_64__)
#define WIDE __attribute__((target("avx512f,avx512bw,avx512vl,avx512bitalg")))
WIDE void scan512(const uint8_t* row, int groups, const uint8_t* q, int np, uint8_t* out) {
  for (int p = 0; p < np; p++, q += (size_t)groups * COLS, out += COLS) {
    __m512i a = _mm512_setzero_si512(), b = a;
    for (int g = 0; g < groups; g++) { const __m512i r = _mm512_set1_epi8((char)row[g]); const uint8_t* v = q + (size_t)g * COLS;
      a = _mm512_add_epi8(a, _mm512_popcnt_epi8(_mm512_xor_si512(r, _mm512_load_si512(v)))); b = _mm512_add_epi8(b, _mm512_popcnt_epi8(_mm512_xor_si512(r, _mm512_load_si512(v + 64)))); }
    _mm512_storeu_si512(out, a); _mm512_storeu_si512(out + 64, b);
  }
}
WIDE void marks512(const uint8_t* h, int words, int step, int c, uint64_t* out) { const __m512i t = _mm512_set1_epi8((char)c); for (int w = 0; w < words; w++) out[w] = _mm512_cmple_epu8_mask(_mm512_loadu_si512(h + (size_t)w * 64 * step), t); }
#endif

std::vector<Kernel> find_kernels() {
  std::vector<Kernel> v;
#if defined(__x86_64__)
  if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512bitalg")) v.push_back({"avx512bitalg", 8, scan512, marks512});
#endif
#if defined(__ARM_NEON) && defined(__aarch64__)
  v.push_back({"neon", 4, scan_neon, marks_neon});
#else
  v.push_back({"avx2", 4, scan256, marks256});
#endif
  return v;
}
const std::vector<Kernel>& kernels() { static const std::vector<Kernel> v = find_kernels(); return v; }
int chosen = 0;

// The signs of v (1: negative) in groups of 4 or 8, the first number in the lowest bit.
void signs(const int8_t* v, int dim, int group, uint8_t* out) {
  int d = 0;
  for (; d + 32 <= dim; d += 32) { uint32_t b = (uint32_t)_mm256_movemask_epi8(_mm256_loadu_si256((const __m256i*)(v + d))); for (int k = 0; k < 32; k += group, b >>= group) *out++ = (uint8_t)(b & ((1u << group) - 1)); }
  for (; d < dim; d += group) { int s = 0; for (int k = d; k < std::min(dim, d + group); k++) s |= (v[k] < 0) << (k - d); *out++ = (uint8_t)s; }
}

inline float rough_log2(float x) { int32_t i; std::memcpy(&i, &x, 4); return i * (1.f / (1 << 23)) - 127; }  // within .09, for x > 0

// The short list of a row: the places of the `want` smallest of n counts, and of all that equal the last of these. h has room for whole words of 64, with 255
// behind the counts; id has room for one more than n. guess: where to start looking. Any number will do; it follows the rows.
int shortlist(const Kernel& K, const uint8_t* h, int n, int want, float& guess, uint64_t* bits, int* id) {
  // First a sample, every eighth word: which count has a quarter of the list below it there? How many there are grows by about half from one count to the
  // next, so each try tells how far to go.
  const int words = (n + 63) / 64, step = words < 16 ? 1 : 8, part = (words + step - 1) / step, few = step == 1 ? want : std::max(1, want / 4); int lo = -1, hi = 254, c = (int)guess;
  while (hi - lo > 1) {
    c = std::max(lo + 1, std::min(hi - 1, c)); K.marks(h, part, step, c, bits); int m = 0; for (int w = 0; w < part; w++) m += __builtin_popcountll(bits[w]);
    const int far = std::max(1, (int)std::lrint(std::fabs(rough_log2(m + .5f) - rough_log2((float)few)) * 1.7f)); if (m >= few) { hi = c; c -= far; } else { lo = c; c += far; }
  }
  guess += .1f * (hi - guess);
  // Then all that are at most this, or a little more if it is too few. Written with few branches, because the processor cannot guess them.
  int m = 0;
  for (c = hi;; c = std::min(254, c + 2)) {
    K.marks(h, words, 1, c, bits); m = 0;
    for (int w0 = 0; w0 < words; w0 += 64) { uint64_t some = 0; const int e = std::min(64, words - w0); for (int w = 0; w < e; w++) some |= (uint64_t)(bits[w0 + w] != 0) << w;
      for (; some; some &= some - 1) { const int w = w0 + __builtin_ctzll(some); uint64_t b = bits[w]; id[m++] = 64 * w + __builtin_ctzll(b); b &= b - 1;
        id[m] = 64 * w + __builtin_ctzll(b | 1ull << 63); m += b != 0; for (b &= b - 1; b; b &= b - 1) id[m++] = 64 * w + __builtin_ctzll(b); } }  // a second one is common, a third is not
    if (m >= want) break;
  }
  // Last, the exact limit
  int of[256] = {0}, k = 0; for (int e = 0; e < m; e++) of[h[id[e]]]++;
  for (int left = m; left - of[c] >= want; c--) left -= of[c];
  for (int e = 0; e < m; e++) { id[k] = id[e]; k += h[id[e]] <= c; }
  return k;
}

// Dot product of x, already widened to 16 bits, and an 8-bit vector: exact.
inline int dot(const int16_t* x, const int8_t* b, int dim) {
  int i = 0;
#if defined(__ARM_NEON) && defined(__aarch64__)
  int32x4_t s = vdupq_n_s32(0), t = s;
  for (; i + 16 <= dim; i += 16) { const int8x16_t y = vld1q_s8(b + i); const int16x8_t l = vmovl_s8(vget_low_s8(y)), h = vmovl_high_s8(y), u = vld1q_s16(x + i), v = vld1q_s16(x + i + 8);
    s = vmlal_s16(s, vget_low_s16(u), vget_low_s16(l)); t = vmlal_high_s16(t, u, l); s = vmlal_s16(s, vget_low_s16(v), vget_low_s16(h)); t = vmlal_high_s16(t, v, h); }
  int r = vaddvq_s32(vaddq_s32(s, t));
#else
  __m256i s = _mm256_setzero_si256();
  for (; i + 16 <= dim; i += 16) s = _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)(x + i)), _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(b + i)))));
  __m128i q = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1)); q = _mm_add_epi32(q, _mm_shuffle_epi32(q, 78)); q = _mm_add_epi32(q, _mm_shuffle_epi32(q, 177)); int r = _mm_cvtsi128_si32(q);
#endif
  for (; i < dim; i++) r += x[i] * b[i];
  return r;
}
}  // namespace

std::vector<std::string> fast_kernels() { std::vector<std::string> v; for (auto& k : kernels()) v.push_back(k.name); return v; }
bool use_fast_kernel(const std::string& name) { for (size_t i = 0; i < kernels().size(); i++) if (name == kernels()[i].name) { chosen = (int)i; return true; } return false; }

void nearest_fast(const int8_t* A, int na, const int8_t* B, int nb, int dim, float norm2, int threads, NN& o) {
  const Kernel K = kernels()[chosen];
  if (dim > 248) { nearest(A, na, B, nb, dim, norm2, threads, o); return; }  // a count of differing signs has to fit in a byte
  const float INF = std::numeric_limits<float>::max(); o.ab.assign(na, -1); o.ba.assign(nb, -1); o.d1.assign(na, INF); o.d2.assign(na, INF); if (!na || !nb) return;
  const int G = (dim + K.group - 1) / K.group, np = (nb + COLS - 1) / COLS;
  auto sq = [&](const int8_t* v) { if (norm2 > 0) return norm2; int s = 0; for (int d = 0; d < dim; d++) s += v[d] * v[d]; return (float)s; };
  std::vector<uint8_t> buf((size_t)np * G * COLS + 63, 0); uint8_t* q = (uint8_t*)(((uintptr_t)buf.data() + 63) & ~(uintptr_t)63); std::vector<float> nB(nb);
  parallel_for(np, threads, [&](int p0, int p1, int) { std::vector<uint8_t> s(G); for (int j = p0 * COLS; j < std::min(nb, p1 * COLS); j++) {
    signs(B + (size_t)j * dim, dim, K.group, s.data()); nB[j] = sq(B + (size_t)j * dim); uint8_t* c = q + (size_t)(j / COLS) * G * COLS + j % COLS; for (int g = 0; g < G; g++) c[(size_t)g * COLS] = s[g]; } });
  const int T = std::max(1, std::min(threads, na)); std::vector<std::vector<float>> cd(T, std::vector<float>(nb, INF)); std::vector<std::vector<int>> ci(T, std::vector<int>(nb, -1));
  parallel_for(na, T, [&](int i0, int i1, int th) {
    std::vector<uint8_t> h((size_t)ROWS * np * COLS), s((size_t)ROWS * G); std::vector<int> id(nb + 1); std::vector<uint64_t> bits(2 * np); std::vector<float> d(nb); std::vector<int16_t> x(dim); float guess = dim / 3.f; float* CD = cd[th].data(); int* CI = ci[th].data();
    for (int i = i0; i < i1; i += ROWS) {
      const int m = std::min(ROWS, i1 - i); for (int r = 0; r < m; r++) signs(A + (size_t)(i + r) * dim, dim, K.group, &s[(size_t)r * G]);
      for (int p = 0; p < np; p += BLOCK) for (int r = 0; r < m; r++) K.scan(&s[(size_t)r * G], G, q + (size_t)p * G * COLS, std::min(BLOCK, np - p), &h[((size_t)r * np + p) * COLS]);
      for (int r = 0; r < m; r++) {
        uint8_t* v = &h[(size_t)r * np * COLS]; std::fill(v + nb, v + (size_t)np * COLS, 255); const int n = shortlist(K, v, nb, std::min(LIST, nb), guess, bits.data(), id.data()), a = i + r;
        const int8_t* y = A + (size_t)a * dim; std::copy(y, y + dim, x.begin()); const float nA = sq(y);
        for (int e = 0; e < n; e++) __builtin_prefetch(B + (size_t)id[e] * dim), __builtin_prefetch(B + (size_t)id[e] * dim + 64);
        for (int e = 0; e < n; e++) d[e] = std::max(0.f, nA + nB[id[e]] - 2.f * dot(x.data(), B + (size_t)id[e] * dim, dim));
        float d1 = INF, d2 = INF; int at = -1;
        for (int e = 0; e < n; e++) { const int j = id[e]; const bool best = d[e] < d1, mine = d[e] < CD[j]; d2 = best ? d1 : std::min(d2, d[e]); at = best ? j : at; d1 = best ? d[e] : d1; CD[j] = mine ? d[e] : CD[j]; CI[j] = mine ? a : CI[j]; }
        o.d1[a] = d1; o.d2[a] = d2; o.ab[a] = at;
      }
    }
  });
  for (int j = 0; j < nb; j++) { float b = INF; for (int t = 0; t < T; t++) if (ci[t][j] >= 0 && cd[t][j] < b) { b = cd[t][j]; o.ba[j] = ci[t][j]; } }
}
}  // namespace core
