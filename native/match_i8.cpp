// Nearest neighbours for 8-bit descriptors with the processor's 8-bit dot products: AVX-512 VNNI, AVX-VNNI or ARM SDOT, chosen when
// the program runs. All arithmetic is whole numbers, so the results equal those of the float matcher, which is used on any other processor
// (AVX2 alone needs as many instructions for signed 8-bit products as for floats).
#include "core.hpp"
#include <algorithm>
#include <climits>
#include <cstring>
#include <limits>
#include "parallel.hpp"
#if defined(__x86_64__)
#include <cpuid.h>
#include <immintrin.h>
#elif defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#if defined(__linux__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif
#endif
namespace core {
namespace {
// Columns of B are packed in panels of 16; within a panel, 4 consecutive dimensions of one column are adjacent.
struct Job {
  const int8_t* pa; const int8_t* pb; int groups, nb; const int *na, *nbias;            // packed rows, panels, dim / 4, columns of B, squared norms
  int *d1, *d2, *ab;                                                                    // per row
};
// Rows [r, r + m) against panels [p0, p1). CD, CI: best distance and row so far for each column.
using Block = void (*)(const Job&, int r, int m, int p0, int p1, int* CD, int* CI);

inline void take(const Job& q, int r, int col, unsigned hit, const int* d) {
  while (hit) {
    const int j = __builtin_ctz(hit); hit &= hit - 1; if (col + j >= q.nb) break;
    const int v = d[j]; if (v < q.d1[r]) { q.d2[r] = q.d1[r]; q.d1[r] = v; q.ab[r] = col + j; } else if (v < q.d2[r]) q.d2[r] = v;
  }
}

#if defined(__x86_64__)
// The first operand of these products is unsigned, so rows are stored with 128 added; nbias takes the surplus out again.
constexpr int ROWS512 = 12, ROWS256 = 6;
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni"))) void block512(const Job& q, int r, int m, int p0, int p1, int* CD, int* CI) {
  const int G = q.groups; const int8_t* a[ROWS512]; for (int k = 0; k < ROWS512; k++) a[k] = q.pa + (size_t)(r + std::min(k, m - 1)) * G * 4;
  alignas(64) int ds[16];
  for (int p = p0; p < p1; p++) {
    const int8_t* b = q.pb + (size_t)p * G * 64; __m512i c[ROWS512]; for (auto& x : c) x = _mm512_setzero_si512();
    for (int g = 0; g < G; g++) {
      const __m512i y = _mm512_loadu_si512(b + 64 * g);
#pragma GCC unroll 12
      for (int k = 0; k < ROWS512; k++) { int w; std::memcpy(&w, a[k] + 4 * g, 4); c[k] = _mm512_dpbusd_epi32(c[k], _mm512_set1_epi32(w), y); }
    }
    const __m512i n = _mm512_loadu_si512(q.nbias + 16 * p); __m512i best = _mm512_loadu_si512(CD + 16 * p), who = _mm512_loadu_si512(CI + 16 * p);
    for (int k = 0; k < m; k++) {
      const __m512i d = _mm512_max_epi32(_mm512_setzero_si512(), _mm512_sub_epi32(_mm512_add_epi32(n, _mm512_set1_epi32(q.na[r + k])), _mm512_slli_epi32(c[k], 1)));
      const __mmask16 col = _mm512_cmplt_epi32_mask(d, best), hit = _mm512_cmplt_epi32_mask(d, _mm512_set1_epi32(q.d2[r + k]));
      best = _mm512_mask_mov_epi32(best, col, d); who = _mm512_mask_mov_epi32(who, col, _mm512_set1_epi32(r + k));
      if (hit) { _mm512_store_si512(ds, d); take(q, r + k, 16 * p, hit, ds); }
    }
    _mm512_storeu_si512(CD + 16 * p, best); _mm512_storeu_si512(CI + 16 * p, who);
  }
}
__attribute__((target("avx2,avxvnni"))) void block256(const Job& q, int r, int m, int p0, int p1, int* CD, int* CI) {
  const int G = q.groups; const int8_t* a[ROWS256]; for (int k = 0; k < ROWS256; k++) a[k] = q.pa + (size_t)(r + std::min(k, m - 1)) * G * 4;
  alignas(32) int ds[16];
  for (int p = p0; p < p1; p++) {
    const int8_t* b = q.pb + (size_t)p * G * 64; __m256i c[ROWS256][2]; for (auto& x : c) x[0] = x[1] = _mm256_setzero_si256();
    for (int g = 0; g < G; g++) {
      const __m256i y0 = _mm256_loadu_si256((const __m256i*)(b + 64 * g)), y1 = _mm256_loadu_si256((const __m256i*)(b + 64 * g + 32));
#pragma GCC unroll 6
      for (int k = 0; k < ROWS256; k++) { int w; std::memcpy(&w, a[k] + 4 * g, 4); const __m256i x = _mm256_set1_epi32(w);
        c[k][0] = _mm256_dpbusd_avx_epi32(c[k][0], x, y0); c[k][1] = _mm256_dpbusd_avx_epi32(c[k][1], x, y1); }
    }
    for (int k = 0; k < m; k++) {
      const __m256i na = _mm256_set1_epi32(q.na[r + k]), lim = _mm256_set1_epi32(q.d2[r + k]), rr = _mm256_set1_epi32(r + k); unsigned hit = 0;
      for (int h = 0; h < 2; h++) {
        const int at = 16 * p + 8 * h; __m256i *cd = (__m256i*)(CD + at), *ci = (__m256i*)(CI + at);
        const __m256i d = _mm256_max_epi32(_mm256_setzero_si256(), _mm256_sub_epi32(_mm256_add_epi32(_mm256_loadu_si256((const __m256i*)(q.nbias + at)), na), _mm256_slli_epi32(c[k][h], 1)));
        const __m256i cur = _mm256_loadu_si256(cd), lt = _mm256_cmpgt_epi32(cur, d);
        _mm256_storeu_si256(cd, _mm256_blendv_epi8(cur, d, lt)); _mm256_storeu_si256(ci, _mm256_blendv_epi8(_mm256_loadu_si256(ci), rr, lt));
        _mm256_store_si256((__m256i*)(ds + 8 * h), d); hit |= (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(lim, d))) << (8 * h);
      }
      if (hit) take(q, r + k, 16 * p, hit, ds);
    }
  }
}
bool has_avxvnni() { unsigned a = 0, b, c, d; return __builtin_cpu_supports("avx2") && __get_cpuid_count(7, 1, &a, &b, &c, &d) && (a >> 4 & 1); }
bool has_avx512vnni() { return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vnni"); }
constexpr int BIAS = 128;
#elif defined(__ARM_NEON) && defined(__aarch64__)
#if defined(__ARM_FEATURE_DOTPROD)
#define DOT_TARGET
#elif defined(__clang__)
#define DOT_TARGET __attribute__((target("dotprod")))
#else
#define DOT_TARGET __attribute__((target("arch=armv8.2-a+dotprod")))
#endif
constexpr int ROWSARM = 6;
DOT_TARGET void blockarm(const Job& q, int r, int m, int p0, int p1, int* CD, int* CI) {
  const int G = q.groups; const int8_t* a[ROWSARM]; for (int k = 0; k < ROWSARM; k++) a[k] = q.pa + (size_t)(r + std::min(k, m - 1)) * G * 4;
  int ds[16]; const uint32x4_t bits = {1, 2, 4, 8};
  for (int p = p0; p < p1; p++) {
    const int8_t* b = q.pb + (size_t)p * G * 64; int32x4_t c[ROWSARM][4]; for (auto& x : c) for (auto& y : x) y = vdupq_n_s32(0);
    for (int g = 0; g < G; g++) {
      const int8x16_t y0 = vld1q_s8(b + 64 * g), y1 = vld1q_s8(b + 64 * g + 16), y2 = vld1q_s8(b + 64 * g + 32), y3 = vld1q_s8(b + 64 * g + 48);
#pragma GCC unroll 6
      for (int k = 0; k < ROWSARM; k++) { int w; std::memcpy(&w, a[k] + 4 * g, 4); const int8x16_t x = vreinterpretq_s8_s32(vdupq_n_s32(w));
        c[k][0] = vdotq_s32(c[k][0], y0, x); c[k][1] = vdotq_s32(c[k][1], y1, x); c[k][2] = vdotq_s32(c[k][2], y2, x); c[k][3] = vdotq_s32(c[k][3], y3, x); }
    }
    for (int k = 0; k < m; k++) {
      const int32x4_t na = vdupq_n_s32(q.na[r + k]), lim = vdupq_n_s32(q.d2[r + k]), rr = vdupq_n_s32(r + k); unsigned hit = 0;
      for (int h = 0; h < 4; h++) {
        const int at = 16 * p + 4 * h; const int32x4_t d = vmaxq_s32(vdupq_n_s32(0), vsubq_s32(vaddq_s32(vld1q_s32(q.nbias + at), na), vshlq_n_s32(c[k][h], 1)));
        const int32x4_t cur = vld1q_s32(CD + at); const uint32x4_t lt = vcltq_s32(d, cur);
        vst1q_s32(CD + at, vbslq_s32(lt, d, cur)); vst1q_s32(CI + at, vbslq_s32(lt, rr, vld1q_s32(CI + at)));
        vst1q_s32(ds + 4 * h, d); hit |= vaddvq_u32(vandq_u32(vcltq_s32(d, lim), bits)) << (4 * h);
      }
      if (hit) take(q, r + k, 16 * p, hit, ds);
    }
  }
}
bool has_dotprod() {
#if defined(__APPLE__)
  return true;  // every Apple silicon Mac
#elif defined(__linux__) && defined(HWCAP_ASIMDDP)
  return getauxval(AT_HWCAP) & HWCAP_ASIMDDP;
#else
  return false;
#endif
}
constexpr int BIAS = 0;
#else
constexpr int BIAS = 0;
#endif

struct Kernel { const char* name; Block f; int rows; };
std::vector<Kernel> find_kernels() {
  std::vector<Kernel> v;
#if defined(__x86_64__)
  if (has_avx512vnni()) v.push_back({"avx512vnni", block512, ROWS512});
  if (has_avxvnni()) v.push_back({"avxvnni", block256, ROWS256});
#elif defined(__ARM_NEON) && defined(__aarch64__)
  if (has_dotprod()) v.push_back({"sdot", blockarm, ROWSARM});
#endif
  v.push_back({"float", nullptr, 0}); return v;
}
const std::vector<Kernel>& kernels() { static const std::vector<Kernel> v = find_kernels(); return v; }
int chosen = 0;
}  // namespace

std::vector<std::string> match_kernels() { std::vector<std::string> v; for (auto& k : kernels()) v.push_back(k.name); return v; }
std::string match_kernel() { return kernels()[chosen].name; }
bool use_match_kernel(const std::string& name) { for (size_t i = 0; i < kernels().size(); i++) if (name == kernels()[i].name) { chosen = (int)i; return true; } return false; }

void nearest(const int8_t* A, int na, const int8_t* B, int nb, int dim, float norm2, int threads, NN& o) {
  const Kernel K = kernels()[chosen];
  // Whole numbers only, and nothing may pass 2^31: 4 norms of at most dim * 128^2 plus the surplus of the added 128.
  if (!K.f || dim > 4096 || (norm2 > 0 && (norm2 != (float)(int)norm2 || norm2 > (1 << 24)))) {
    const std::vector<float> a(A, A + (size_t)na * dim), b(B, B + (size_t)nb * dim); nearest(a.data(), na, b.data(), nb, dim, norm2, threads, o); return;
  }
  const float INF = std::numeric_limits<float>::max(); o.ab.assign(na, -1); o.ba.assign(nb, -1); o.d1.assign(na, INF); o.d2.assign(na, INF); if (!na || !nb) return;
  const int G = (dim + 3) / 4, np = (nb + 15) / 16; std::vector<int8_t> pa((size_t)na * G * 4, (int8_t)BIAS), pb((size_t)np * G * 64, 0); std::vector<int> nA(na), nB((size_t)np * 16, INT_MAX / 4);
  auto sq = [&](const int8_t* v) { if (norm2 > 0) return (int)norm2; int s = 0; for (int d = 0; d < dim; d++) s += v[d] * v[d]; return s; };
  parallel_for(na, threads, [&](int a, int b, int) { for (int i = a; i < b; i++) { const int8_t* v = A + (size_t)i * dim; int8_t* q = &pa[(size_t)i * G * 4]; nA[i] = sq(v); for (int d = 0; d < dim; d++) q[d] = (int8_t)(v[d] + BIAS); } });
  parallel_for(np, threads, [&](int p0, int p1, int) { for (int p = p0; p < p1; p++) for (int j = 0; j < 16 && 16 * p + j < nb; j++) {
    const int8_t* v = B + (size_t)(16 * p + j) * dim; int8_t* q = &pb[(size_t)p * G * 64] + 4 * j; int s = 0; for (int d = 0; d < dim; d++) { q[64 * (d / 4) + d % 4] = v[d]; s += v[d]; } nB[16 * p + j] = sq(v) + 2 * BIAS * s; } });
  std::vector<int> d1(na, INT_MAX), d2(na, INT_MAX); const int T = std::max(1, std::min(threads, na)), PB = 16;
  std::vector<std::vector<int>> cd(T, std::vector<int>((size_t)np * 16, INT_MAX)), ci(T, std::vector<int>((size_t)np * 16, -1));
  const Job q{pa.data(), pb.data(), G, nb, nA.data(), nB.data(), d1.data(), d2.data(), o.ab.data()};
  parallel_for(na, T, [&](int i0, int i1, int th) {
    for (int p = 0; p < np; p += PB) for (int i = i0; i < i1; i += K.rows) K.f(q, i, std::min(K.rows, i1 - i), p, std::min(np, p + PB), cd[th].data(), ci[th].data()); });
  for (int i = 0; i < na; i++) { o.d1[i] = (float)d1[i]; if (d2[i] != INT_MAX) o.d2[i] = (float)d2[i]; }
  for (int j = 0; j < nb; j++) { int b = INT_MAX; for (int t = 0; t < T; t++) if (ci[t][j] >= 0 && cd[t][j] < b) { b = cd[t][j]; o.ba[j] = ci[t][j]; } }
}
}  // namespace core
