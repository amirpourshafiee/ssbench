#include "grow.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include "parallel.hpp"
#include "simd.hpp"
namespace dash {
namespace {
constexpr int MOST = 448;  // samples of the largest patch, 21 x 21, rounded up to whole vectors

struct Grid {  // sample positions and Gaussian weights (sum 1); the padding has weight 0
  int half, side, n; alignas(32) float u[MOST], v[MOST], w[MOST];
  explicit Grid(int h) : half(h), side(2 * h + 1), n((side * side + 7) & ~7) {
    if (h < 2 || n > MOST) throw std::invalid_argument("patch half size must be 2 to 10");
    std::memset(u, 0, sizeof u); std::memset(v, 0, sizeof v); std::memset(w, 0, sizeof w); double s = 0; int i = 0;
    for (int y = -h; y <= h; y++) for (int x = -h; x <= h; x++, i++) { u[i] = (float)x; v[i] = (float)y; w[i] = std::exp(-(x * x + y * y) / (.5f * h * h)); s += w[i]; }
    for (i = 0; i < side * side; i++) w[i] = (float)(w[i] / s);
  }
};
struct View { const Level* L; float inv; };  // a pyramid level, and its pixels per photo pixel
// The pyramid starts at a blur of 1 pixel. Fine patches need less than that, so they are taken from the photo itself (its blur counts as 0.5).
View view(const Extractor& E, float blur) { if (blur < .7071f) return {&E.photo(), 1.f}; float step; const Level& L = E.level(blur, step); return {&L, 1.f / step}; }

// Bilinear samples at (cx, cy) + M (u, v), in photo pixels.
inline void sample(const View& V, const Grid& g, float cx, float cy, const float* M, float* o) {
  const Level& L = *V.L; const __m256 a = _mm256_set1_ps(M[0] * V.inv), b = _mm256_set1_ps(M[1] * V.inv), c = _mm256_set1_ps(M[2] * V.inv), d = _mm256_set1_ps(M[3] * V.inv), x0 = _mm256_set1_ps(cx * V.inv), y0 = _mm256_set1_ps(cy * V.inv);
  const __m256 z = _mm256_setzero_ps(), mx = _mm256_set1_ps((float)L.w - 1.001f), my = _mm256_set1_ps((float)L.h - 1.001f); const float* p = L.buf.data();
  const __m256i st = _mm256_set1_epi32(L.stride), zi = _mm256_setzero_si256(), wi = _mm256_set1_epi32(L.w - 2), hi = _mm256_set1_epi32(L.h - 2);
  for (int i = 0; i < g.n; i += 8) {
    const __m256 u = _mm256_load_ps(g.u + i), v = _mm256_load_ps(g.v + i);
    __m256 x = _mm256_min_ps(_mm256_max_ps(_mm256_fmadd_ps(a, u, _mm256_fmadd_ps(b, v, x0)), z), mx), y = _mm256_min_ps(_mm256_max_ps(_mm256_fmadd_ps(c, u, _mm256_fmadd_ps(d, v, y0)), z), my);
    const __m256i ix = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvttps_epi32(x), zi), wi), iy = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvttps_epi32(y), zi), hi);
    x = _mm256_sub_ps(x, _mm256_cvtepi32_ps(ix)); y = _mm256_sub_ps(y, _mm256_cvtepi32_ps(iy));
    const __m256i q = _mm256_add_epi32(_mm256_mullo_epi32(iy, st), ix), r = _mm256_add_epi32(q, st);
    const __m256 p00 = _mm256_i32gather_ps(p, q, 4), p01 = _mm256_i32gather_ps(p + 1, q, 4), p10 = _mm256_i32gather_ps(p, r, 4), p11 = _mm256_i32gather_ps(p + 1, r, 4);
    const __m256 e = _mm256_fmadd_ps(x, _mm256_sub_ps(p01, p00), p00), f = _mm256_fmadd_ps(x, _mm256_sub_ps(p11, p10), p10); _mm256_store_ps(o + i, _mm256_fmadd_ps(y, _mm256_sub_ps(f, e), e));
  }
}
// Weighted mean 0 and variance 1, so that brightness and contrast drop out.
inline void normalise(const Grid& g, float* t) {
  float m = 0, s = 0; for (int i = 0; i < g.n; i++) m += t[i] * g.w[i];
  for (int i = 0; i < g.n; i++) { t[i] -= m; s += t[i] * t[i] * g.w[i]; }
  const float r = 1.f / (std::sqrt(s) + 1e-6f); for (int i = 0; i < g.n; i++) t[i] *= r;
}
inline float correlation(const Grid& g, const float* a, const float* b) { float s = 0; for (int i = 0; i < g.n; i++) s += a[i] * b[i] * g.w[i]; return s; }
bool cholesky(double* H) {
  for (int i = 0; i < 6; i++) for (int j = 0; j <= i; j++) { double s = H[6 * i + j]; for (int k = 0; k < j; k++) s -= H[6 * i + k] * H[6 * j + k];
    if (i != j) H[6 * i + j] = s / H[7 * j]; else if (s <= 1e-12) return false; else H[7 * i] = std::sqrt(s); }
  return true;
}
void solve(const double* L, double* b) {
  for (int i = 0; i < 6; i++) { double s = b[i]; for (int k = 0; k < i; k++) s -= L[6 * i + k] * b[k]; b[i] = s / L[7 * i]; }
  for (int i = 6; i--;) { double s = b[i]; for (int k = i + 1; k < 6; k++) s -= L[6 * k + i] * b[k]; b[i] = s / L[7 * i]; }
}
struct Fit { float y[2], before, after; };

// Inverse compositional Lucas-Kanade (Baker and Matthews, 2004) for an affine warp: the gradients are those of the first photo's patch, so
// they and the 6 x 6 system are computed once, and each step costs one resampling of the second photo.
Fit align_one(const Extractor& E0, const Extractor& E1, const Grid& g, const float* x, const float* y, float size, const float* A, const AlignParams& q) {
  const float sp = std::max(q.least, q.spacing * size), zoom = std::sqrt(std::max(std::fabs(A[0] * A[3] - A[1] * A[2]), 1e-6f)); const View V0 = view(E0, .5f * sp), V1 = view(E1, .5f * sp * zoom);
  alignas(32) float T[MOST], Q[MOST], J[6][MOST]; const int N = g.side; const float S[4] = {sp, 0, 0, sp}; sample(V0, g, x[0], x[1], S, T); normalise(g, T);
  std::memset(J, 0, sizeof(float) * 2 * MOST);
  for (int r = 0; r < N; r++) for (int c = 1; c < N - 1; c++) J[0][r * N + c] = .5f * (T[r * N + c + 1] - T[r * N + c - 1]);
  for (int r = 1; r < N - 1; r++) for (int c = 0; c < N; c++) J[1][r * N + c] = .5f * (T[(r + 1) * N + c] - T[(r - 1) * N + c]);
  const float ih = 1.f / g.half; for (int i = 0; i < g.n; i++) { J[2][i] = J[0][i] * g.u[i] * ih; J[3][i] = J[0][i] * g.v[i] * ih; J[4][i] = J[1][i] * g.u[i] * ih; J[5][i] = J[1][i] * g.v[i] * ih; }
  alignas(32) float JW[6][MOST]; double H[36];
  for (int p = 0; p < 6; p++) { float m = 0; for (int i = 0; i < g.n; i++) m += J[p][i] * g.w[i]; for (int i = 0; i < g.n; i++) { J[p][i] -= m; JW[p][i] = J[p][i] * g.w[i]; } }
  for (int p = 0; p < 6; p++) for (int r = 0; r <= p; r++) { float s = 0; for (int i = 0; i < g.n; i++) s += JW[p][i] * J[r][i]; H[6 * p + r] = H[6 * r + p] = s + (p == r ? 1e-6 : 0.); }
  // W: affine change of the grid, (u, v) -> (W0 u + W1 v + W2, W3 u + W4 v + W5)
  double W[6] = {1, 0, 0, 0, 1, 0}, best[6]; std::memcpy(best, W, sizeof W); Fit f; f.before = f.after = -2.f;
  const bool ok = cholesky(H); bool last = !ok;
  for (int it = 0;; it++) {
    const float B[4] = {(float)(sp * (A[0] * W[0] + A[1] * W[3])), (float)(sp * (A[0] * W[1] + A[1] * W[4])), (float)(sp * (A[2] * W[0] + A[3] * W[3])), (float)(sp * (A[2] * W[1] + A[3] * W[4]))};
    sample(V1, g, (float)(y[0] + sp * (A[0] * W[2] + A[1] * W[5])), (float)(y[1] + sp * (A[2] * W[2] + A[3] * W[5])), B, Q); normalise(g, Q);
    const float c = correlation(g, Q, T); if (!it) f.before = c; if (c > f.after) { f.after = c; std::memcpy(best, W, sizeof W); }
    if (last || it >= q.iterations) break;
    double e[6]; for (int p = 0; p < 6; p++) { float s = 0; for (int i = 0; i < g.n; i++) s += JW[p][i] * (Q[i] - T[i]); e[p] = s; }
    solve(H, e); double step = 0; for (double& v : e) { v = std::max(-1.5, std::min(1.5, v)); step = std::max(step, std::fabs(v)); }
    // W <- W o inverse(step)
    const double a = 1 + e[2] * ih, b = e[3] * ih, d = e[4] * ih, h = 1 + e[5] * ih, det = a * h - b * d; if (std::fabs(det) < 1e-6) break;
    const double i0 = h / det, i1 = -b / det, i2 = -d / det, i3 = a / det, tx = -(i0 * e[0] + i1 * e[1]), ty = -(i2 * e[0] + i3 * e[1]);
    const double n[6] = {W[0] * i0 + W[1] * i2, W[0] * i1 + W[1] * i3, W[0] * tx + W[1] * ty + W[2], W[3] * i0 + W[4] * i2, W[3] * i1 + W[4] * i3, W[3] * tx + W[4] * ty + W[5]}; std::memcpy(W, n, sizeof W);
    double wild = std::max(std::fabs(W[2]), std::fabs(W[5])) / 40; for (int i : {0, 1, 3, 4}) wild = std::max(wild, std::fabs(W[i]) / 9); if (wild > 1) break;
    last = step < q.settled;  // one more look at the final position
  }
  f.y[0] = (float)(y[0] + sp * (A[0] * best[2] + A[1] * best[5])); f.y[1] = (float)(y[1] + sp * (A[2] * best[2] + A[3] * best[5])); return f;
}

// Points in square cells, for the nearest one within a radius. Ties go to the lower index.
struct Cells {
  const float* p; float c, x0, y0; int w, h; std::vector<int> start, id;
  Cells(const float* pts, int n, float radius) : p(pts), c(std::max(radius / 4, 1.f)), x0(0), y0(0), w(1), h(1) {
    float x1 = 0, y1 = 0; for (int i = 0; i < n; i++) { const float x = p[2 * i], y = p[2 * i + 1]; if (!i) { x0 = x1 = x; y0 = y1 = y; } x0 = std::min(x0, x); x1 = std::max(x1, x); y0 = std::min(y0, y); y1 = std::max(y1, y); }
    w = std::min(4096, (int)((x1 - x0) / c) + 1); h = std::min(4096, (int)((y1 - y0) / c) + 1); start.assign((size_t)w * h + 1, 0); id.resize(n);
    for (int i = 0; i < n; i++) start[at(i) + 1]++;
    for (size_t i = 1; i < start.size(); i++) start[i] += start[i - 1];
    std::vector<int> next(start.begin(), start.end() - 1); for (int i = 0; i < n; i++) id[next[at(i)]++] = i;
  }
  int cx(float x) const { return std::max(0, std::min(w - 1, (int)std::floor((x - x0) / c))); }
  int cy(float y) const { return std::max(0, std::min(h - 1, (int)std::floor((y - y0) / c))); }
  size_t at(int i) const { return (size_t)cy(p[2 * i + 1]) * w + cx(p[2 * i]); }
  int nearest(float x, float y, float radius) const {  // -1: none closer than radius
    if (id.empty()) return -1;
    int b = -1; float d = radius * radius; const int xa = cx(x - radius), xb = cx(x + radius), ya = cy(y - radius), yb = cy(y + radius);
    for (int r = ya; r <= yb; r++) for (int s = start[(size_t)r * w + xa], e = start[(size_t)r * w + xb + 1]; s < e; s++) { const int i = id[s]; const float u = p[2 * i] - x, v = p[2 * i + 1] - y, q = u * u + v * v; if (q < d || (q == d && b >= 0 && i < b)) { d = q; b = i; } }
    return b;
  }
};
}  // namespace

void closest(const float* p, int n, const float* q, int m, int threads, int* id) {
  if (!n) { std::fill(id, id + m, -1); return; }
  float lo[2] = {p[0], p[1]}, hi[2] = {p[0], p[1]}; for (int i = 0; i < 2 * n; i++) { lo[i & 1] = std::min(lo[i & 1], p[i]); hi[i & 1] = std::max(hi[i & 1], p[i]); }
  const float c = std::max(1.f, std::sqrt((hi[0] - lo[0]) * (hi[1] - lo[1]) / n)); const Cells C(p, n, 4 * c);  // about one point per cell
  parallel_for(m, threads, [&](int a, int b, int) { for (int j = a; j < b; j++) {
    int i = -1; for (float r = c; i < 0 && r < 1e8f; r *= 2) i = C.nearest(q[2 * j], q[2 * j + 1], r);  // the closest within r is the closest of all
    id[j] = std::max(i, 0); } });
}

void align(const Extractor& E0, const Extractor& E1, const float* x, const float* y, const float* size, const float* A, int n, const AlignParams& q, int threads, float* moved, float* before, float* after) {
  if (!E0.ready() || !E1.ready()) throw std::runtime_error("both extractors need a photo first");
  const Grid g(q.half); parallel_for(n, threads, [&](int a, int b, int) { for (int i = a; i < b; i++) { const Fit f = align_one(E0, E1, g, x + 2 * i, y + 2 * i, size[i], A + 4 * i, q); moved[2 * i] = f.y[0]; moved[2 * i + 1] = f.y[1]; before[i] = f.before; after[i] = f.after; } });
}

void grow(const Extractor& E0, const Extractor& E1, const float* px, const float* py, const float* pA, int m, const float* known, int n_known, const float* k, int n, const GrowParams& q, int threads, Grown& out) {
  if (!E0.ready() || !E1.ready()) throw std::runtime_error("both extractors need a photo first");
  out = Grown(); if (!m || !n) return;
  const Grid gw(q.wide.half), gf(q.fine.half); const float R = q.reach * std::sqrt((float)E0.width() * E0.height()), far = q.drift * std::sqrt((float)E1.width() * E1.height()), B = (float)q.border, W1 = (float)E1.width() - B, H1 = (float)E1.height() - B;
  std::vector<int> todo; { const Cells near(known, n_known, q.same); for (int i = 0; i < n; i++) if (near.nearest(k[3 * i], k[3 * i + 1], q.same) < 0) todo.push_back(i); }
  if (q.most > 0 && (int)todo.size() > q.most) { std::vector<int> t(q.most); for (int i = 0; i < q.most; i++) t[i] = todo[(size_t)((i + .5) * todo.size() / q.most)]; todo.swap(t); }  // keypoints come sorted by size and row, so this is even over both
  std::vector<float> X(px, px + 2 * (size_t)m), Y(py, py + 2 * (size_t)m), A(pA, pA + 4 * (size_t)m);
  struct Try { int i, seed; float p[2]; Fit f; bool ok; };
  for (int r = 0; r < q.rounds && !todo.empty(); r++) {
    const Cells C(X.data(), (int)(X.size() / 2), R); std::vector<Try> T; std::vector<int> rest;
    for (int i : todo) { const float *a = k + 3 * i; const int j = C.nearest(a[0], a[1], R); if (j < 0) { rest.push_back(i); continue; }
      const float *M = &A[4 * (size_t)j], dx = a[0] - X[2 * (size_t)j], dy = a[1] - X[2 * (size_t)j + 1]; Try t{i, j, {Y[2 * (size_t)j] + M[0] * dx + M[1] * dy, Y[2 * (size_t)j + 1] + M[2] * dx + M[3] * dy}, {}, false};
      if (t.p[0] > B && t.p[1] > B && t.p[0] < W1 && t.p[1] < H1) T.push_back(t); else rest.push_back(i); }
    parallel_for((int)T.size(), threads, [&](int a, int b, int) { for (int s = a; s < b; s++) { Try& t = T[s]; const float *p = k + 3 * t.i, *M = &A[4 * (size_t)t.seed];
      const Fit w = align_one(E0, E1, gw, p, t.p, p[2], M, q.wide); t.f = align_one(E0, E1, gf, p, w.after > q.coarse ? w.y : t.p, p[2], M, q.fine); t.ok = t.f.after > q.correlation && std::hypot(t.f.y[0] - t.p[0], t.f.y[1] - t.p[1]) < far; } });
    for (const Try& t : T) if (t.ok) { out.id.push_back(t.i); out.correlation.push_back(t.f.after); float M[4]; std::memcpy(M, &A[4 * (size_t)t.seed], sizeof M);
      for (int d = 0; d < 2; d++) { out.y.push_back(t.f.y[d]); X.push_back(k[3 * t.i + d]); Y.push_back(t.f.y[d]); } A.insert(A.end(), M, M + 4); }
    todo.swap(rest);
  }
}
}  // namespace dash
