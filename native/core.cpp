#include "core.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include "parallel.hpp"
#include "simd.hpp"
namespace core {
static const float INF = std::numeric_limits<float>::max();

// ---- descriptor matching: 6 x 16 dot-product kernel over B packed in panels of 16 columns
#if defined(__ARM_NEON) && defined(__aarch64__)
// Hand-written: the translated AVX2 loop keeps its accumulators in memory and is several times slower.
template <int M>
static inline void kernel(const float* const* a, const float* b, int dim, float* out) {
  float32x4_t c[M][4]; for (int i = 0; i < M; i++) for (int j = 0; j < 4; j++) c[i][j] = vdupq_n_f32(0.f);
  for (int d = 0; d < dim; d++) {
    const float32x4_t b0 = vld1q_f32(b + 16 * d), b1 = vld1q_f32(b + 16 * d + 4), b2 = vld1q_f32(b + 16 * d + 8), b3 = vld1q_f32(b + 16 * d + 12);
#pragma GCC unroll 6
    for (int i = 0; i < M; i++) { const float32x4_t x = vld1q_dup_f32(a[i] + d); c[i][0] = vfmaq_f32(c[i][0], x, b0); c[i][1] = vfmaq_f32(c[i][1], x, b1); c[i][2] = vfmaq_f32(c[i][2], x, b2); c[i][3] = vfmaq_f32(c[i][3], x, b3); }
  }
  for (int i = 0; i < M; i++) for (int j = 0; j < 4; j++) vst1q_f32(out + 16 * i + 4 * j, c[i][j]);
}
#else
template <int M>
static inline void kernel(const float* const* a, const float* b, int dim, float* out) {
  __m256 c[M][2]; for (int i = 0; i < M; i++) c[i][0] = c[i][1] = _mm256_setzero_ps();
  for (int d = 0; d < dim; d++) {
    const __m256 b0 = _mm256_loadu_ps(b + 16 * d), b1 = _mm256_loadu_ps(b + 16 * d + 8);
    for (int i = 0; i < M; i++) { const __m256 x = _mm256_broadcast_ss(a[i] + d); c[i][0] = _mm256_fmadd_ps(x, b0, c[i][0]); c[i][1] = _mm256_fmadd_ps(x, b1, c[i][1]); }
  }
  for (int i = 0; i < M; i++) { _mm256_storeu_ps(out + 16 * i, c[i][0]); _mm256_storeu_ps(out + 16 * i + 8, c[i][1]); }
}
#endif

void nearest(const float* A, int na, const float* B, int nb, int dim, float norm2, int threads, NN& o) {
  o.ab.assign(na, -1); o.ba.assign(nb, -1); o.d1.assign(na, INF); o.d2.assign(na, INF);
  if (!na || !nb) return;
  const int np = (nb + 15) / 16; std::vector<float> pk((size_t)np * 16 * dim, 0.f), nB((size_t)np * 16, INF / 4), nA(na);
  auto sq = [&](const float* v) { if (norm2 > 0) return norm2; float s = 0; for (int d = 0; d < dim; d++) s += v[d] * v[d]; return s; };
  for (int i = 0; i < na; i++) nA[i] = sq(A + (size_t)i * dim);
  parallel_for(np, threads, [&](int p0, int p1, int) { for (int p = p0; p < p1; p++) for (int j = 0; j < 16 && p * 16 + j < nb; j++) {
    const float* v = B + (size_t)(p * 16 + j) * dim; nB[p * 16 + j] = sq(v); float* q = &pk[(size_t)p * 16 * dim] + j; for (int d = 0; d < dim; d++) q[16 * d] = v[d]; } });
  const int T = std::max(1, std::min(threads, na));
  std::vector<std::vector<float>> cd(T, std::vector<float>((size_t)np * 16, INF)); std::vector<std::vector<int>> ci(T, std::vector<int>((size_t)np * 16, -1));
  parallel_for(na, T, [&](int i0, int i1, int th) {
    float* CD = cd[th].data(); int* CI = ci[th].data(); alignas(32) float buf[6 * 16], ds[16];
    const int PB = 8;
#if !(defined(__ARM_NEON) && defined(__aarch64__))
    const __m256 two = _mm256_set1_ps(-2.f), z = _mm256_setzero_ps();
#endif
    for (int pb = 0; pb < np; pb += PB) for (int i = i0; i < i1; i += 6) {
      const int m = std::min(6, i1 - i); const float* a[6]; for (int k = 0; k < 6; k++) a[k] = A + (size_t)(i + std::min(k, m - 1)) * dim;
      for (int p = pb; p < std::min(np, pb + PB); p++) {
        kernel<6>(a, &pk[(size_t)p * 16 * dim], dim, buf);
        for (int k = 0; k < m; k++) {
          const int r = i + k; int hit = 0;
#if defined(__ARM_NEON) && defined(__aarch64__)
          const float32x4_t n = vdupq_n_f32(nA[r]), lim = vdupq_n_f32(o.d2[r]); const int32x4_t rr = vdupq_n_s32(r); const uint32x4_t bits = {1, 2, 4, 8};
          for (int h = 0; h < 4; h++) {
            const int at = p * 16 + 4 * h;
            const float32x4_t d = vmaxq_f32(vdupq_n_f32(0.f), vfmsq_n_f32(vaddq_f32(n, vld1q_f32(&nB[at])), vld1q_f32(buf + 16 * k + 4 * h), 2.f));
            vst1q_f32(ds + 4 * h, d); hit |= (int)vaddvq_u32(vandq_u32(vcltq_f32(d, lim), bits)) << (4 * h);
            const float32x4_t cur = vld1q_f32(CD + at); const uint32x4_t lt = vcltq_f32(d, cur); vst1q_f32(CD + at, vbslq_f32(lt, d, cur)); vst1q_s32(CI + at, vbslq_s32(lt, rr, vld1q_s32(CI + at)));
          }
#else
          const __m256 n = _mm256_set1_ps(nA[r]), lim = _mm256_set1_ps(o.d2[r]);
          for (int h = 0; h < 2; h++) {
            const int at = p * 16 + 8 * h;
            const __m256 d = _mm256_max_ps(z, _mm256_fmadd_ps(two, _mm256_loadu_ps(buf + 16 * k + 8 * h), _mm256_add_ps(n, _mm256_loadu_ps(&nB[at]))));
            _mm256_store_ps(ds + 8 * h, d); hit |= _mm256_movemask_ps(_mm256_cmp_ps(d, lim, _CMP_LT_OQ)) << (8 * h);
            const __m256 cur = _mm256_loadu_ps(CD + at), lt = _mm256_cmp_ps(d, cur, _CMP_LT_OQ);
            if (_mm256_movemask_ps(lt)) { _mm256_storeu_ps(CD + at, _mm256_blendv_ps(cur, d, lt));
              _mm256_storeu_si256((__m256i*)(CI + at), _mm256_blendv_epi8(_mm256_loadu_si256((const __m256i*)(CI + at)), _mm256_set1_epi32(r), _mm256_castps_si256(lt))); }
          }
#endif
          while (hit) { const int j = __builtin_ctz(hit); hit &= hit - 1; const float v = ds[j]; if (p * 16 + j >= nb) break;
            if (v < o.d1[r]) { o.d2[r] = o.d1[r]; o.d1[r] = v; o.ab[r] = p * 16 + j; } else if (v < o.d2[r]) o.d2[r] = v; }
        }
      }
    }
  });
  for (int j = 0; j < nb; j++) { float b = INF; for (int t = 0; t < T; t++) if (ci[t][j] >= 0 && cd[t][j] < b) { b = cd[t][j]; o.ba[j] = ci[t][j]; } }
}

static void search(const float* A, int na, const float* B, int nb, int dim, float norm2, int threads, bool, NN& o) { nearest(A, na, B, nb, dim, norm2, threads, o); }
static void search(const int8_t* A, int na, const int8_t* B, int nb, int dim, float norm2, int threads, bool fast, NN& o) { (fast ? nearest_fast : (decltype(&nearest_fast))nearest)(A, na, B, nb, dim, norm2, threads, o); }

template <class T>
void nearest_by_kind(const T* A, const int* ka, int na, const T* B, const int* kb, int nb, int dim, float norm2, int threads, std::vector<int>& nn, std::vector<float>& ratio, std::vector<uint8_t>& mutual, bool fast) {
  nn.assign(na, -1); ratio.assign(na, 1.f); mutual.assign(na, 0); std::vector<int> kinds; const bool part = ka && kb;
  if (part) { kinds.assign(ka, ka + na); std::sort(kinds.begin(), kinds.end()); kinds.erase(std::unique(kinds.begin(), kinds.end()), kinds.end()); } else kinds.push_back(0);
  for (int g : kinds) {
    std::vector<int> a, b; for (int i = 0; i < na; i++) if (!part || ka[i] == g) a.push_back(i); for (int i = 0; i < nb; i++) if (!part || kb[i] == g) b.push_back(i);
    const int NA = (int)a.size(), NB = (int)b.size(); if (!NA || NB < 2) continue;
    auto take = [&](const T* X, const std::vector<int>& id) { std::vector<T> o(id.size() * dim); for (size_t i = 0; i < id.size(); i++) std::memcpy(&o[i * dim], X + (size_t)id[i] * dim, sizeof(T) * dim); return o; };
    const auto pa = part ? take(A, a) : std::vector<T>(), pb = part ? take(B, b) : std::vector<T>();
    NN n; search(part ? pa.data() : A, NA, part ? pb.data() : B, NB, dim, norm2, threads, fast, n);
    for (int i = 0; i < NA; i++) { const float y = std::sqrt(n.d2[i]); nn[a[i]] = b[n.ab[i]]; ratio[a[i]] = y > 0 ? std::sqrt(n.d1[i]) / y : 1.f; mutual[a[i]] = n.ba[n.ab[i]] == i; }
  }
}

template <class T>
void match_ratio(const T* A, const int* ka, int na, const T* B, const int* kb, int nb, int dim, float norm2, float ratio, bool mutual, int threads,
                 std::vector<int>& ia, std::vector<int>& ib, std::vector<float>& rr, bool fast) {
  ia.clear(); ib.clear(); rr.clear(); const bool part = ka && kb; std::vector<int> kinds;
  if (part) { kinds.assign(ka, ka + na); std::sort(kinds.begin(), kinds.end()); kinds.erase(std::unique(kinds.begin(), kinds.end()), kinds.end()); } else kinds.push_back(0);
  struct R { int a, b; float r; }; std::vector<R> all;
  for (int g : kinds) {
    std::vector<int> a, b; std::vector<T> pa, pb; const T *qa = A, *qb = B; int NA = na, NB = nb;
    if (part) { for (int i = 0; i < na; i++) if (ka[i] == g) a.push_back(i); for (int i = 0; i < nb; i++) if (kb[i] == g) b.push_back(i); NA = (int)a.size(); NB = (int)b.size();
      auto take = [&](const T* X, const std::vector<int>& id, std::vector<T>& o) { o.resize(id.size() * dim); for (size_t i = 0; i < id.size(); i++) std::memcpy(&o[i * dim], X + (size_t)id[i] * dim, sizeof(T) * dim); };
      take(A, a, pa); take(B, b, pb); qa = pa.data(); qb = pb.data(); }
    if (!NA || NB < 2) continue;
    NN n; search(qa, NA, qb, NB, dim, norm2, threads, fast, n);
    for (int i = 0; i < NA; i++) { const int j = n.ab[i]; if (mutual && n.ba[j] != i) continue; const float x = std::sqrt(n.d1[i]), y = std::sqrt(n.d2[i]);
      if (x < ratio * y) all.push_back({part ? a[i] : i, part ? b[j] : j, x / y}); }
  }
  if (part) std::sort(all.begin(), all.end(), [](const R& x, const R& y) { return x.a < y.a; });
  for (auto& x : all) { ia.push_back(x.a); ib.push_back(x.b); rr.push_back(x.r); }
}
template void nearest_by_kind(const float*, const int*, int, const float*, const int*, int, int, float, int, std::vector<int>&, std::vector<float>&, std::vector<uint8_t>&, bool);
template void match_ratio(const float*, const int*, int, const float*, const int*, int, int, float, float, bool, int, std::vector<int>&, std::vector<int>&, std::vector<float>&, bool);
template void nearest_by_kind(const int8_t*, const int*, int, const int8_t*, const int*, int, int, float, int, std::vector<int>&, std::vector<float>&, std::vector<uint8_t>&, bool);
template void match_ratio(const int8_t*, const int*, int, const int8_t*, const int*, int, int, float, float, bool, int, std::vector<int>&, std::vector<int>&, std::vector<float>&, bool);

// ---- geometry of keypoint sets
void nearest_2d(const double* a, int na, const double* b, int nb, int threads, int* ab, int* ba, double* dist) {
  auto one = [&](const double* p, int n, const double* q, int m, int* id, double* ds) {
    std::vector<double> x(m), y(m); for (int j = 0; j < m; j++) { x[j] = q[2 * j]; y[j] = q[2 * j + 1]; }
    parallel_for(n, threads, [&](int i0, int i1, int) { std::vector<double> d(m); for (int i = i0; i < i1; i++) { const double u = p[2 * i], v = p[2 * i + 1];
      for (int j = 0; j < m; j++) { const double dx = u - x[j], dy = v - y[j]; d[j] = dx * dx + dy * dy; }
      double best = d[0]; for (int j = 1; j < m; j++) best = d[j] < best ? d[j] : best; int k = 0; while (d[k] != best) k++; id[i] = k; if (ds) ds[i] = std::sqrt(best); } }); };
  one(a, na, b, nb, ab, dist); one(b, nb, a, na, ba, nullptr);
}

void anms_radius(const float* p, const float* s, int n, float robust, int threads, float* radius) {
  std::vector<float> x(n), y(n); for (int i = 0; i < n; i++) { x[i] = p[2 * i]; y[i] = p[2 * i + 1]; }
  const int B = 64, nb = (n + B - 1) / B;  // interleaved blocks balance the triangular loop
  parallel_for(threads, threads, [&](int t0, int t1, int) { for (int t = t0; t < t1; t++) for (int b = t; b < nb; b += threads) for (int i = b * B; i < std::min(n, (b + 1) * B); i++) {
    int m = i;
    if (robust > 1) m = (int)(std::partition_point(s, s + i, [&](float v) { return v >= robust * s[i]; }) - s);
    float best = INF; const float u = x[i], v = y[i]; for (int j = 0; j < m; j++) { const float dx = u - x[j], dy = v - y[j], d = dx * dx + dy * dy; best = d < best ? d : best; }
    radius[i] = m ? std::sqrt(best) : std::numeric_limits<float>::max(); } });
}

void radius_counts(const float* p, int n, const float* r, int nr, int threads, int* out) {
  if (!n) return;
  float R = 0, lx = p[0], ly = p[1], hx = lx, hy = ly; for (int i = 0; i < nr; i++) R = std::max(R, r[i]);
  for (int i = 0; i < n; i++) { lx = std::min(lx, p[2 * i]); hx = std::max(hx, p[2 * i]); ly = std::min(ly, p[2 * i + 1]); hy = std::max(hy, p[2 * i + 1]); }
  const float c = std::max(R, std::max(hx - lx, hy - ly) / 1000.f + 1e-6f); const int gw = (int)((hx - lx) / c) + 1, gh = (int)((hy - ly) / c) + 1; std::vector<std::vector<int>> cell((size_t)gw * gh);
  auto X = [&](int i) { return std::min(gw - 1, (int)((p[2 * i] - lx) / c)); }; auto Y = [&](int i) { return std::min(gh - 1, (int)((p[2 * i + 1] - ly) / c)); };
  for (int i = 0; i < n; i++) cell[(size_t)Y(i) * gw + X(i)].push_back(i);
  parallel_for(n, threads, [&](int i0, int i1, int) { std::vector<int> k(nr); for (int i = i0; i < i1; i++) { std::fill(k.begin(), k.end(), 0); const int gx = X(i), gy = Y(i);
    for (int y = std::max(0, gy - 1); y <= std::min(gh - 1, gy + 1); y++) for (int x = std::max(0, gx - 1); x <= std::min(gw - 1, gx + 1); x++) for (int j : cell[(size_t)y * gw + x]) {
      const float dx = p[2 * j] - p[2 * i], dy = p[2 * j + 1] - p[2 * i + 1], d = dx * dx + dy * dy; for (int q = 0; q < nr; q++) k[q] += d <= r[q] * r[q]; }
    for (int q = 0; q < nr; q++) out[(size_t)q * n + i] = k[q]; } });
}

// ---- pose AUC under resampling: sort once, then count how often each error was drawn
void bootstrap_auc(const double* e, const int64_t* rank_of, int n, const int64_t* idx, int n_boot, const double* t, int nt, int threads, double* out) {
  parallel_for(n_boot, threads, [&](int b0, int b1, int) { std::vector<int> cnt(n); for (int b = b0; b < b1; b++) {
    std::fill(cnt.begin(), cnt.end(), 0); for (int i = 0; i < n; i++) cnt[rank_of[idx[(size_t)b * n + i]]]++;
    for (int q = 0; q < nt; q++) { double area = 0, last = 0, cum = 0; for (int i = 0; i < n && e[i] < t[q]; i++) if (cnt[i]) { area += (e[i] - last) * (cum + .5); last = e[i]; cum += cnt[i]; }
      out[(size_t)b * nt + q] = (area + (t[q] - last) * cum) / n / t[q]; } } });
}

// ---- patch refinement
static bool sample(const Gray& g, double cx, double cy, const double* J, int half, float* out) {
  for (int v = -half; v <= half; v++) for (int u = -half; u <= half; u++) {
    const double x = cx + J[0] * u + J[1] * v, y = cy + J[2] * u + J[3] * v; if (!(x >= 0 && y >= 0 && x < g.w - 1 && y < g.h - 1)) return false;
    const int xi = (int)x, yi = (int)y; const float fx = (float)(x - xi), fy = (float)(y - yi); const float* p = g.p + (size_t)yi * g.w + xi;
    const float a = p[0] + fx * (p[1] - p[0]), b = p[g.w] + fx * (p[g.w + 1] - p[g.w]); *out++ = a + fy * (b - a); }
  return true;
}
static double peak(double l, double c, double r) { const double d = l - 2 * c + r; return d >= 0 ? 0 : std::max(-.5, std::min(.5, .5 * (l - r) / d)); }

void refine(Gray A, Gray B, const double* ka, const double* kb, int n, const double* G, bool local, int radius, int search, int knn, double min_ncc, int threads, float* out, uint8_t* moved) {
  const double I[4] = {1, 0, 0, 1}, gdet = std::max(std::sqrt(std::fabs(G[0] * G[3] - G[1] * G[2])), 1e-9);
  const int s = 2 * radius + 1, S = 2 * (radius + search) + 1, R = 2 * search + 1, k = std::min(knn, n - 1);
  parallel_for(n, threads, [&](int i0, int i1, int) {
    std::vector<float> t(s * s), w(S * S); std::vector<double> res(R * R); std::vector<std::pair<double, int>> d(n);
    for (int i = i0; i < i1; i++) {
      out[2 * i] = (float)kb[2 * i]; out[2 * i + 1] = (float)kb[2 * i + 1]; moved[i] = 0; double J[4] = {G[0], G[1], G[2], G[3]};
      if (local && n >= 4) {
        for (int j = 0; j < n; j++) { const double x = ka[2 * j] - ka[2 * i], y = ka[2 * j + 1] - ka[2 * i + 1]; d[j] = {x * x + y * y, j}; }
        std::partial_sort(d.begin(), d.begin() + k + 1, d.end());  // entry 0 is the point itself
        double M[3][3] = {{0}}, Y[3][2] = {{0}};
        for (int q = 1; q <= k; q++) { const int j = d[q].second; const double v[3] = {ka[2 * j] - ka[2 * i], ka[2 * j + 1] - ka[2 * i + 1], 1}; for (int a = 0; a < 3; a++) { for (int b = 0; b < 3; b++) M[a][b] += v[a] * v[b]; for (int b = 0; b < 2; b++) Y[a][b] += v[a] * (kb[2 * j + b] - kb[2 * i + b]); } }
        const double c00 = M[1][1] * M[2][2] - M[1][2] * M[2][1], c01 = M[0][2] * M[2][1] - M[0][1] * M[2][2], c02 = M[0][1] * M[1][2] - M[0][2] * M[1][1];
        const double c10 = M[1][2] * M[2][0] - M[1][0] * M[2][2], c11 = M[0][0] * M[2][2] - M[0][2] * M[2][0], c12 = M[0][2] * M[1][0] - M[0][0] * M[1][2];
        const double D = M[0][0] * c00 + M[0][1] * c10 + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
        if (D > 1e-9 * M[0][0] * M[1][1] * M[2][2]) {
          double L[4]; for (int b = 0; b < 2; b++) { L[2 * b] = (c00 * Y[0][b] + c01 * Y[1][b] + c02 * Y[2][b]) / D; L[2 * b + 1] = (c10 * Y[0][b] + c11 * Y[1][b] + c12 * Y[2][b]) / D; }
          const double det = L[0] * L[3] - L[1] * L[2], f = L[0] * L[0] + L[1] * L[1] + L[2] * L[2] + L[3] * L[3];
          // singular values s1, s2: s1^2 + s2^2 = f, s1 s2 = det; cond = s1 / s2
          if (det > 0) { const double q = std::sqrt(std::max(0., f * f - 4 * det * det)), cond = std::sqrt((f + q) / std::max(f - q, 1e-300)), sc = std::sqrt(det) / gdet; if (cond < 10 && sc > .2 && sc < 5) std::memcpy(J, L, sizeof L); }
        }
      }
      if (!sample(A, ka[2 * i], ka[2 * i + 1], I, radius, t.data()) || !sample(B, kb[2 * i], kb[2 * i + 1], J, radius + search, w.data())) continue;
      double mt = 0, vt = 0; for (float v : t) mt += v; mt /= t.size(); for (float& v : t) { v = (float)(v - mt); vt += (double)v * v; } if (std::sqrt(vt / t.size()) < 1e-3) continue;
      int bx = 0, by = 0; double best = -2;
      for (int y = 0; y < R; y++) for (int x = 0; x < R; x++) { double m = 0, sq = 0, c = 0;
        for (int v = 0; v < s; v++) { const float *p = &w[(size_t)(y + v) * S + x], *q = &t[(size_t)v * s]; float a = 0, b = 0, e = 0; for (int u = 0; u < s; u++) { a += p[u]; b += p[u] * p[u]; e += p[u] * q[u]; } m += a; sq += b; c += e; }
        const double var = sq - m * m / (s * s), r = var > 1e-6 ? c / std::sqrt(var * vt) : 0; res[y * R + x] = r; if (r > best) { best = r; bx = x; by = y; } }
      if (best < min_ncc || bx < 1 || by < 1 || bx > R - 2 || by > R - 2) continue;
      const double* r = &res[by * R + bx]; const double ox = bx - search + peak(r[-1], r[0], r[1]), oy = by - search + peak(r[-R], r[0], r[R]);
      out[2 * i] = (float)(kb[2 * i] + J[0] * ox + J[1] * oy); out[2 * i + 1] = (float)(kb[2 * i + 1] + J[2] * ox + J[3] * oy); moved[i] = 1;
    } });
}

// ---- AdaLAM
namespace {
struct Fit { int support = 0; float conf = 0, area = 0, A[4] = {0, 0, 0, 0}; };
// Largest residual area whose inliers are too many to be chance. Outliers would spread evenly over the unit disc, so n points and
// an area r^2 predict n r^2 of them; a consensus needs min_confidence times more, in total and over its last min_inliers points.
struct Judge {
  const AdalamParams& q; int m, distinct; const float *x, *y, *u, *v; const uint8_t* first; std::vector<float> r; std::vector<std::pair<float, int>> near;
  bool scale_ok(const float* A) const { const float a = A[0] * A[0] + A[1] * A[1], b = A[2] * A[2] + A[3] * A[3], c = A[0] * A[2] + A[1] * A[3], t = a + b, d = std::sqrt((a - b) * (a - b) + 4 * c * c), lim = q.max_scale * q.max_scale; return (t - d) / 2 >= 1 / lim && (t + d) / 2 <= lim; }
  Fit test(const float* A) {
    Fit f; std::memcpy(f.A, A, sizeof f.A); if (!scale_ok(A)) return f; const float a = A[0], b = A[1], c = A[2], d = A[3], cut = 1.f / q.min_confidence; float* R = r.data();
    for (int i = 0; i < m; i++) { const float e = a * x[i] + b * y[i] - u[i], g = c * x[i] + d * y[i] - v[i]; R[i] = e * e + g * g; }
    near.clear(); for (int i = 0; i < m; i++) if (R[i] <= cut) near.push_back({std::max(R[i], 1.f / 16777216.f), i});
    if ((int)near.size() < q.min_inliers + 3) return f; std::sort(near.begin(), near.end());
    int n = 0; std::vector<int>& ev = tmp; ev.clear(); const float need = distinct * q.min_confidence;
    for (size_t k = 0; k < near.size(); k++) { n += first[near[k].second]; const int e = std::max(0, n - 3); ev.push_back(e); const float ar = near[k].first; bool ok = e >= q.min_inliers && e >= need * ar;
      if (ok && (int)k >= q.min_inliers) ok = e - ev[k - q.min_inliers] >= need * std::max(ar - near[k - q.min_inliers].first, 1.f / 16777216.f);
      if (ok) { f.support = e; f.area = ar; f.conf = e / (distinct * ar); } }
    return f; }
  std::vector<int> tmp;
};
}  // namespace

bool adalam(const float* p0, const float* p1, int n0, const int* nn, const float* ratio, const uint8_t* mutual, const float* s0, const float* s1, const float* a0, const float* a1,
            float area0, float area1, const AdalamParams& q, int threads, float* confidence, std::vector<LocalMap>* maps) {
  const float PI = 3.14159265f, R0 = std::sqrt(area0 / q.area_ratio / PI), R1 = std::sqrt(area1 / q.area_ratio / PI); std::fill(confidence, confidence + n0, 0.f);
  std::vector<int> cand, ord; for (int i = 0; i < n0; i++) if (nn[i] >= 0) { ord.push_back(i); if (mutual[i] && ratio[i] < q.seed_ratio) cand.push_back(i); }
  std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return ratio[a] < ratio[b]; });  // neighbourhoods are visited best match first
  std::vector<int> seeds; for (int i : cand) { bool top = true; for (int j : cand) if (ratio[j] < ratio[i]) { const float dx = p0[2 * i] - p0[2 * j], dy = p0[2 * i + 1] - p0[2 * j + 1]; if (dx * dx + dy * dy < R0 * R0) { top = false; break; } } if (top) seeds.push_back(i); }
  const int M = (int)ord.size(); std::vector<float> rel_s(n0), rel_a(n0); for (int i : ord) { if (s0 && s1) rel_s[i] = s1[nn[i]] / s0[i]; if (a0 && a1) rel_a[i] = a1[nn[i]] - a0[i]; }
  std::vector<LocalMap> found(maps ? seeds.size() : 0);
  const int T = std::max(1, threads); std::vector<std::vector<float>> best(T, std::vector<float>(n0, 0.f)); const float E0 = q.expansion * R0, E1 = q.expansion * R1;
  parallel_for((int)seeds.size(), T, [&](int b0, int b1, int th) {
    std::vector<float> x, y, u, v; std::vector<int> id, seen(1, 0); std::vector<uint8_t> first;
    for (int b = b0; b < b1; b++) {
      const int s = seeds[b], t = nn[s]; x.clear(); y.clear(); u.clear(); v.clear(); id.clear(); first.clear(); seen.clear(); int distinct = 0;
      for (int o = 0; o < M; o++) { const int i = ord[o], j = nn[i]; const float ax = (p0[2 * i] - p0[2 * s]) / E0, ay = (p0[2 * i + 1] - p0[2 * s + 1]) / E0; if (!(ax * ax + ay * ay < 1)) continue;
        const float bx = (p1[2 * j] - p1[2 * t]) / E1, by = (p1[2 * j + 1] - p1[2 * t + 1]) / E1; if (!(bx * bx + by * by < 1)) continue;
        if (s0 && s1) { const float r = rel_s[s] / rel_s[i]; if (!(r < q.scale_rate && r > 1 / q.scale_rate)) continue; }
        if (a0 && a1 && !(std::cos(rel_a[i] - rel_a[s]) > std::cos(q.angle))) continue;
        x.push_back(ax); y.push_back(ay); u.push_back(bx); v.push_back(by); id.push_back(i); }
      const int m = (int)id.size(); if (m < q.min_inliers) continue;
      // several points may share one target (or one source position): only the first, most confident one counts as evidence
      first.assign(m, 1); std::vector<int> z(m); for (int side = 0; side < 2; side++) { const float *X = side ? u.data() : x.data(), *Y = side ? v.data() : y.data(); for (int i = 0; i < m; i++) z[i] = i;
        std::sort(z.begin(), z.end(), [&](int i, int j) { return X[i] != X[j] ? X[i] < X[j] : Y[i] != Y[j] ? Y[i] < Y[j] : i < j; }); for (int i = 1; i < m; i++) if (X[z[i]] == X[z[i - 1]] && Y[z[i]] == Y[z[i - 1]]) first[z[i]] = 0; }
      for (uint8_t f : first) distinct += f;
      Judge J{q, m, std::max(1, distinct), x.data(), y.data(), u.data(), v.data(), first.data(), std::vector<float>(m), {}, {}}; Fit top;
      for (int it = 0, i = 0, j = 1; it < q.iters && j < m; it++) {  // pairs in order of confidence: (0,1) (0,2) (1,2) (0,3) ...
        const float det = x[i] * y[j] - x[j] * y[i];
        if (std::fabs(det) > 1e-6f) { const float A[4] = {(u[i] * y[j] - u[j] * y[i]) / det, (x[i] * u[j] - x[j] * u[i]) / det, (v[i] * y[j] - v[j] * y[i]) / det, (x[i] * v[j] - x[j] * v[i]) / det};
          const Fit f = J.test(A); if (f.support > top.support || (f.support == top.support && f.conf > top.conf)) top = f; }
        if (++i == j) { i = 0; j++; } }
      if (!top.support) continue;
      auto members = [&](const Fit& f, auto&& fn) { for (int i = 0; i < m; i++) { const float e = f.A[0] * x[i] + f.A[1] * y[i] - u[i], g = f.A[2] * x[i] + f.A[3] * y[i] - v[i]; if (e * e + g * g <= f.area) fn(i); } };
      double xx = 0, xy = 0, yy = 0, ux = 0, uy = 0, vx = 0, vy = 0; members(top, [&](int i) { xx += x[i] * x[i]; xy += x[i] * y[i]; yy += y[i] * y[i]; ux += u[i] * x[i]; uy += u[i] * y[i]; vx += v[i] * x[i]; vy += v[i] * y[i]; });
      const double det = xx * yy - xy * xy; if (!(det > 1e-12)) continue;
      const float A[4] = {(float)((ux * yy - uy * xy) / det), (float)((uy * xx - ux * xy) / det), (float)((vx * yy - vy * xy) / det), (float)((vy * xx - vx * xy) / det)};
      const Fit f = J.test(A); if (f.support) members(f, [&](int i) { best[th][id[i]] = std::max(best[th][id[i]], f.conf); });
      if (f.support && maps) { const float z = E1 / E0; found[b] = {{p0[2 * s], p0[2 * s + 1]}, {p1[2 * t], p1[2 * t + 1]}, {A[0] * z, A[1] * z, A[2] * z, A[3] * z}, f.conf}; }
    } });
  if (maps) { maps->clear(); for (const LocalMap& f : found) if (f.confidence > 0) maps->push_back(f); }
  bool any = false; for (auto& b : best) for (int i = 0; i < n0; i++) { confidence[i] = std::max(confidence[i], b[i]); any |= b[i] > 0; }
  return any;
}

void vote_rotation(const float* d, int n, float& angle, float& support) {
  constexpr int NB = 72; const float TP = 6.28318530718f; float h[NB] = {0}, s[NB]; angle = 0; support = 0; if (!n) return;
  for (int i = 0; i < n; i++) { float a = d[i] / TP; a -= std::floor(a); const float x = a * NB; const int b = (int)x % NB; const float f = x - std::floor(x); h[b] += 1 - f; h[(b + 1) % NB] += f; }
  int m = 0; for (int i = 0; i < NB; i++) { s[i] = .25f * h[(i + NB - 1) % NB] + .5f * h[i] + .25f * h[(i + 1) % NB]; if (s[i] > s[m]) m = i; }
  float c = m * TP / NB;  // then twice the mean of the votes within 15 degrees
  for (int it = 0; it < 2; it++) { double x = 0, y = 0; int k = 0; for (int i = 0; i < n; i++) if (std::cos(d[i] - c) > .9659f) { x += std::cos(d[i]); y += std::sin(d[i]); k++; } if (k) c = (float)std::atan2(y, x); support = (float)k / n; }
  angle = c;
}
}  // namespace core
