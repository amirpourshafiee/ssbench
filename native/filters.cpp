// The image operations viewpoint correction needs, so that DASH depends on no image library. NumPy versions: src/dashcv/filters.py.
#include "core.hpp"
#include <algorithm>
#include <cmath>
#include "parallel.hpp"
namespace core {
// Weighted sum of shifted copies of the image, borders repeated, rounded to 8 bits. Tap i is (dx, dy, weight).
void sum_taps(const uint8_t* img, int w, int h, const int* dx, const int* dy, const float* wt, int n, int threads, uint8_t* out) {
  int r = 0; for (int i = 0; i < n; i++) r = std::max({r, std::abs(dx[i]), std::abs(dy[i])});
  const int W = w + 2 * r; std::vector<uint8_t> pad((size_t)W * h);
  parallel_for(h, threads, [&](int a, int b, int) { for (int y = a; y < b; y++) { uint8_t* p = &pad[(size_t)y * W]; const uint8_t* s = img + (size_t)y * w;
    std::fill(p, p + r, s[0]); std::copy(s, s + w, p + r); std::fill(p + r + w, p + W, s[w - 1]); } });
  parallel_for(h, threads, [&](int a, int b, int) { std::vector<float> acc(w); for (int y = a; y < b; y++) {
    std::fill(acc.begin(), acc.end(), 0.5f); float* o = acc.data();
    for (int i = 0; i < n; i++) { const uint8_t* s = &pad[(size_t)std::min(h - 1, std::max(0, y + dy[i])) * W] + r + dx[i]; const float k = wt[i]; for (int x = 0; x < w; x++) o[x] += k * s[x]; }
    uint8_t* d = out + (size_t)y * w; for (int x = 0; x < w; x++) d[x] = (uint8_t)std::min(255.f, std::max(0.f, o[x])); } });
}
// out(x, y) = img(M (x, y, 1)), linear interpolation, borders repeated. M maps output pixels to input pixels.
void warp(const uint8_t* img, int w, int h, const double* M, int ow, int oh, int threads, uint8_t* out) {
  parallel_for(oh, threads, [&](int a, int b, int) { for (int y = a; y < b; y++) for (int x = 0; x < ow; x++) {
    const double u = std::min(w - 1.0, std::max(0.0, M[0] * x + M[1] * y + M[2])), v = std::min(h - 1.0, std::max(0.0, M[3] * x + M[4] * y + M[5]));
    const int i = std::min((int)u, std::max(0, w - 2)), j = std::min((int)v, std::max(0, h - 2)), i1 = std::min(i + 1, w - 1), j1 = std::min(j + 1, h - 1); const float s = (float)(u - i), t = (float)(v - j);
    const uint8_t *p = img + (size_t)j * w, *q = img + (size_t)j1 * w;
    out[(size_t)y * ow + x] = (uint8_t)((1 - t) * ((1 - s) * p[i] + s * p[i1]) + t * ((1 - s) * q[i] + s * q[i1]) + 0.5f); } });
}
}  // namespace core
