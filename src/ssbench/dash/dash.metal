// The heavy stages of DASH as Metal compute kernels, used by kernels.py; cuda.py translates them for NVIDIA. PyTorch alone runs every small step as its own pass over
// memory, which made an M1 five times slower than the C++ version; each kernel here does a whole stage in one or two passes.
// The formulas are those of native/dash.cpp. tests/metal_shim.py compiles this same file as C++, to test it without a Mac.
#include <metal_stdlib>
using namespace metal;

constant int P = 16, B = 4;
constant float CO[4] = {1.0f, 0.70710678f, 0.0f, -0.70710678f}, SI[4] = {0.0f, 0.70710678f, 1.0f, 0.70710678f};
constant float TAU = 6.28318531f;

// ---- pyramid. I: offset of the source, offset of the target, width, height, radius
kernel void blur_columns(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant int* I [[buffer(2)]], constant float* k [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
  const int w = I[2], h = I[3], r = I[4], x = g.x, y = g.y; device const float* s = src + I[0] + x;
  float v = k[0] * s[y * w];
  for (int i = 1; i <= r; i++) v += k[i] * (s[max(y - i, 0) * w] + s[min(y + i, h - 1) * w]);
  dst[I[1] + y * w + x] = v;
}
kernel void blur_rows(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant int* I [[buffer(2)]], constant float* k [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
  const int w = I[2], r = I[4], x = g.x, y = g.y; device const float* s = src + I[0] + y * w;
  float v = k[0] * s[x];
  for (int i = 1; i <= r; i++) v += k[i] * (s[max(x - i, 0)] + s[min(x + i, w - 1)]);
  dst[I[1] + y * w + x] = v;
}
// I: offset of the source, offset of the target, width of the source, width of the target
kernel void halve(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant int* I [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
  dst[I[1] + int(g.y) * I[3] + int(g.x)] = src[I[0] + 2 * int(g.y) * I[2] + 2 * int(g.x)];
}

// ---- detector. I: offset, width, height, 1 for the Laplacian. F: sigma
kernel void response(device const float* flat [[buffer(0)]], device float* D [[buffer(1)]], constant int* I [[buffer(2)]], constant float* F [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
  const int w = I[1], h = I[2], x = g.x, y = g.y, at = I[0] + y * w + x; float d = 0;
  if (x > 0 && y > 0 && x < w - 1 && y < h - 1) {
    device const float* p = flat + at; const float s2 = F[0] * F[0];
    if (I[3]) d = 0.5f * s2 * (2.0f / 3 * (p[-1] + p[1] + p[-w] + p[w]) + (p[-w - 1] + p[-w + 1] + p[w - 1] + p[w + 1]) / 6 - 10.0f / 3 * p[0]);
    else { const float m = 2 * p[0], xx = p[-1] + p[1] - m, yy = p[-w] + p[w] - m, xy = 0.25f * ((p[-w - 1] + p[w + 1]) - (p[-w + 1] + p[w - 1])); d = s2 * s2 * (xx * yy - xy * xy); }
  }
  D[at] = d;
}

// Extrema of one level, refined and tested; survivors are appended to `out` in any order, with the grid point they started from in `key`.
// I: offset, width, height, level, highest level, capacity, 1 Laplacian, 1 saddles. F: threshold, edge ratio, saddle weight, scale power, sigma of level 0, intervals, zoom
kernel void extrema(device const float* flat [[buffer(0)]], device const float* D [[buffer(1)]], device float* out [[buffer(2)]], device int* key [[buffer(3)]], device atomic_uint* count [[buffer(4)]],
                    constant int* I [[buffer(5)]], constant float* F [[buffer(6)]], uint2 g [[thread_position_in_grid]]) {
  const int w = I[1], h = I[2], plane = w * h, S = I[4], start = I[0] + (int(g.y) + B) * w + int(g.x) + B; const bool lap = I[6] != 0; const float thr = F[0];
  const float v = D[start], sg = v > 0 ? 1.0f : -1.0f;
  if (!(sg * v > thr) || (v < 0 && !lap && !I[7])) return;
  for (int c = -1; c <= 1; c++) for (int b = -1; b <= 1; b++) for (int a = -1; a <= 1; a++) if ((a || b || c) && sg * D[start + c * plane + b * w + a] >= sg * v) return;
  int cx = int(g.x) + B, cy = int(g.y) + B, cl = I[3], at = start; float dx = 0, dy = 0, ds = 0, resp = 0; bool good = false;
  for (int it = 0; it < 4; it++) {  // quadratic fit in x, y and scale, moving to a better grid point if the peak is far off
    device const float *m = D + at, *d = m - plane, *u = m + plane; const float m0 = sg * m[0]; if (!(m0 > 0)) return;
    const float n = sg / m0;  // peak = 1 keeps the products below in range
    const float gx = 0.5f * n * (m[1] - m[-1]), gy = 0.5f * n * (m[w] - m[-w]), gs = 0.5f * n * (u[0] - d[0]);
    const float xx = n * (m[1] + m[-1]) - 2, yy = n * (m[w] + m[-w]) - 2, ss = n * (u[0] + d[0]) - 2;
    const float xy = 0.25f * n * ((m[w + 1] + m[-w - 1]) - (m[w - 1] + m[-w + 1])), xs = 0.25f * n * ((u[1] + d[-1]) - (u[-1] + d[1])), ys = 0.25f * n * ((u[w] + d[-w]) - (u[-w] + d[w]));
    const float c00 = yy * ss - ys * ys, c01 = xs * ys - xy * ss, c02 = xy * ys - xs * yy, c11 = xx * ss - xs * xs, c12 = xy * xs - xx * ys, c22 = xx * yy - xy * xy;
    const float det = xx * c00 + xy * c01 + xs * c02; if (!(fabs(det) > 1e-12f)) return;
    dx = -(c00 * gx + c01 * gy + c02 * gs) / det; dy = -(c01 * gx + c11 * gy + c12 * gs) / det; ds = -(c02 * gx + c12 * gy + c22 * gs) / det;
    if (fabs(dx) <= 0.6f && fabs(dy) <= 0.6f && fabs(ds) <= 0.6f) { resp = m0 * (1 + 0.5f * (gx * dx + gy * dy + gs * ds)); good = true; break; }
    if (!(fabs(dx) < 4 && fabs(dy) < 4 && fabs(ds) < 4)) return;
    cx += dx > 0.6f ? 1 : dx < -0.6f ? -1 : 0; cy += dy > 0.6f ? 1 : dy < -0.6f ? -1 : 0; cl += ds > 0.6f ? 1 : ds < -0.6f ? -1 : 0;
    if (cl < 1 || cl > S || cx < B || cy < B || cx >= w - B || cy >= h - B) return;
    at = I[0] + (cl - I[3]) * plane + cy * w + cx;
  }
  if (!good || !(resp > thr)) return;
  device const float* p = flat + at;
  const float lxx = p[1] + p[-1] - 2 * p[0], lyy = p[w] + p[-w] - 2 * p[0], lxy = 0.25f * ((p[w + 1] + p[-w - 1]) - (p[-w + 1] + p[w - 1])), tr = lxx + lyy, de = lxx * lyy - lxy * lxy, er = F[1];
  const bool blob = lap || sg > 0;
  if (blob ? (de <= 0 || tr * tr > (er + 1) * (er + 1) / er * de) : (de >= 0 || tr * tr > -(er - 1) * (er - 1) / er * de)) return;
  const uint i = atomic_fetch_add_explicit(count, 1u, memory_order_relaxed); if (int(i) >= I[5]) return;
  const float s = F[4] * exp2((cl + ds) / F[5]) * F[6];
  device float* o = out + 6 * i; key[i] = start;
  o[0] = (cx + dx) * F[6]; o[1] = (cy + dy) * F[6]; o[2] = s; o[3] = 0; o[4] = (lap ? resp : sqrt(resp)) * (blob ? 1.0f : F[2]) * pow(s, F[3]); o[5] = !blob ? 2 : tr > 0 ? 0 : 1;
}

// ---- patches. T: number of octaves, extra, intervals, then per octave: first level, highest detection level; then per level: offset, height, width
// 18 x 18 bilinear samples around (x, y), `spc` pixels apart, turned by (c, s), from the level whose blur is closest to `blur`
struct Patch {
  int from, w; float x, y, ux, uy, mx, my;
  inline float at(device const float* flat, int a, int b) const {
    const float h = 0.5f * (P + 1), fx = clamp(x + (a - h) * ux - (b - h) * uy, 0.0f, mx), fy = clamp(y + (a - h) * uy + (b - h) * ux, 0.0f, my);
    const int ix = int(fx), iy = int(fy); device const float* q = flat + from + iy * w + ix; const float tx = fx - ix, ty = fy - iy;
    const float u = q[0] + tx * (q[1] - q[0]), v = q[w] + tx * (q[w + 1] - q[w]); return u + ty * (v - u);
  }
};
inline Patch place(constant int* T, float sigma0, float x, float y, float spc, float blur, float c, float s) {
  const int no = T[0], extra = T[1], S = T[2], li = int(floor(S * log2(max(blur, sigma0) / sigma0) + 0.5f));
  const int o = li < extra + S ? 0 : min((li - extra) / S, no - 1), i = min(o ? li - extra - o * S : li, T[4 + 2 * o] + 1);
  constant int* L = T + 3 + 2 * no + 3 * (T[3 + 2 * o] + i); const float inv = 1.0f / float(1 << o);
  Patch q; q.from = L[0]; q.w = L[2]; q.x = x * inv; q.y = y * inv; q.ux = c * spc * inv; q.uy = s * spc * inv; q.mx = L[2] - 1.001f; q.my = L[1] - 1.001f; return q;
}

// Descriptor before projection, one support size per thread. W: per pixel, `most` pairs (cell, weight). F: sigma0, 1 for weight |g|^0.5 (else |g|), support sizes
kernel void describe(device const float* flat [[buffer(0)]], device const float* K [[buffer(1)]], device float* raw [[buffer(2)]], constant int* T [[buffer(3)]], constant float* F [[buffer(4)]], constant float* W [[buffer(5)]],
                     constant float& cells [[buffer(6)]], constant float& most [[buffer(7)]], constant float& supports [[buffer(8)]], uint2 g [[thread_position_in_grid]]) {
  device const float* k = K + 5 * g.x; const float wid = F[2 + g.y]; const int N = int(cells) * 8, M = int(most);
  const Patch q = place(T, F[0], k[0], k[1], wid * k[2] / P, k[2] * max(1.0f, wid / 12), cos(k[3]), sin(k[3])); const bool half_power = F[1] != 0;
  float hist[16 * 8]; for (int i = 0; i < N; i++) hist[i] = 0;
  float im[(P + 2) * (P + 2)]; for (int y = 0; y < P + 2; y++) for (int x = 0; x < P + 2; x++) im[y * (P + 2) + x] = q.at(flat, x, y);
  constant float* c = W;
  for (int y = 0; y < P; y++) for (int x = 0; x < P; x++, c += 2 * M) {
      thread const float* p = im + (y + 1) * (P + 2) + x + 1; const float gx = p[1] - p[-1], gy = p[P + 2] - p[-P - 2], rs = rsqrt(gx * gx + gy * gy + 1e-10f), e = half_power ? rs * rs * sqrt(rs) : rs * rs;
      for (int d = 0; d < 4; d++) {  // max(0, cos)^3 in 8 directions: of two opposite ones, one is zero
        const float pr = gx * CO[d] + gy * SI[d], cu = pr * pr * fabs(pr) * e; const int ch = pr > 0 ? d : d + 4;
        for (int i = 0; i < M; i++) hist[int(c[2 * i]) * 8 + ch] += c[2 * i + 1] * cu;
      }
  }
  float sum = 1e-9f; for (int i = 0; i < N; i++) sum += hist[i];
  device float* out = raw + (int(g.x) * int(supports) + int(g.y)) * N; for (int i = 0; i < N; i++) out[i] = sqrt(hist[i] / sum);
}

// Up to two gradient directions per keypoint. A: angle, second angle, 1 if there is a second one
kernel void orientations(device const float* flat [[buffer(0)]], device const float* K [[buffer(1)]], device float* A [[buffer(2)]], constant int* T [[buffer(3)]], constant float* F [[buffer(4)]], constant float& peak [[buffer(5)]], uint g [[thread_position_in_grid]]) {
  device const float* k = K + 5 * g; float im[(P + 2) * (P + 2)], a[36], b[36]; for (int i = 0; i < 36; i++) a[i] = 0;
  const Patch q = place(T, F[0], k[0], k[1], 0.56f * k[2], k[2], 1, 0); for (int y = 0; y < P + 2; y++) for (int x = 0; x < P + 2; x++) im[y * (P + 2) + x] = q.at(flat, x, y);
  for (int y = 0; y < P; y++) for (int x = 0; x < P; x++) {
    const float u = (x - 7.5f) * 0.56f, v = (y - 7.5f) * 0.56f, r2 = u * u + v * v; if (r2 > 4.5f * 4.5f) continue;
    thread const float* p = im + (y + 1) * (P + 2) + x + 1; const float gx = p[1] - p[-1], gy = p[P + 2] - p[-P - 2], m2 = gx * gx + gy * gy; if (!(m2 > 0)) continue;
    float t = atan2(gy, gx) * (36 / TAU); if (t < 0) t += 36; const int i = min(int(t), 35); const float f = t - i, m = sqrt(m2) * exp(-r2 / 4.5f);
    a[i] += m * (1 - f); a[(i + 1) % 36] += m * f;
  }
  for (int it = 0; it < 2; it++) { for (int i = 0; i < 36; i++) b[i] = (a[(i + 34) % 36] + a[(i + 2) % 36]) / 16 + (a[(i + 35) % 36] + a[(i + 1) % 36]) / 4 + a[i] * 0.375f; for (int i = 0; i < 36; i++) a[i] = b[i]; }
  float mx = 0, v1 = 0, v2 = 0, a1 = 0, a2 = 0; for (int i = 0; i < 36; i++) mx = max(mx, a[i]);
  for (int i = 0; i < 36; i++) { const float l = a[(i + 35) % 36], r = a[(i + 1) % 36], c = a[i];
    if (c > l && c >= r && (c >= peak * mx || c == mx)) { const float t = (i + 0.5f * (l - r) / (l + r - 2 * c)) * (TAU / 36); if (c > v1) { v2 = v1; a2 = a1; v1 = c; a1 = t; } else if (c > v2) { v2 = c; a2 = t; } } }
  A[3 * g] = a1; A[3 * g + 1] = a2; A[3 * g + 2] = v2 > 0 && peak <= 1;
}

// Keypoints within two radii of each keypoint, itself included. K: rows of 5 numbers starting with x, y
kernel void crowding(device const float* K [[buffer(0)]], device float* out [[buffer(1)]], constant float& n [[buffer(2)]], constant float& a2 [[buffer(3)]], constant float& b2 [[buffer(4)]], uint g [[thread_position_in_grid]]) {
  const float x = K[5 * g], y = K[5 * g + 1]; int a = 0, b = 0;
  for (int i = 0; i < int(n); i++) { const float u = K[5 * i] - x, v = K[5 * i + 1] - y, d = u * u + v * v; a += d <= a2; b += d <= b2; }
  out[2 * g] = a; out[2 * g + 1] = b;
}

// ---- matching. Q: dot products (rows x nb), sa, sb: squared norms. Ties go to the lower index
kernel void best_in_rows(device const float* Q [[buffer(0)]], device const float* sa [[buffer(1)]], device const float* sb [[buffer(2)]], device int* ab [[buffer(3)]], device float* d1 [[buffer(4)]], device float* d2 [[buffer(5)]], constant float& nb [[buffer(6)]], uint g [[thread_position_in_grid]]) {
  const int n = int(nb); device const float* q = Q + int(g) * n; const float s = sa[g]; float a = 1e30f, b = 1e30f; int at = 0, j = 0;
  for (; j + 8 <= n; j += 8) {  // most blocks of 8 hold nothing near enough: one comparison settles them
    float d[8]; for (int i = 0; i < 8; i++) d[i] = s + sb[j + i] - 2 * q[j + i];
    if (min(min(min(d[0], d[1]), min(d[2], d[3])), min(min(d[4], d[5]), min(d[6], d[7]))) >= b) continue;
    for (int i = 0; i < 8; i++) { const float e = max(d[i], 0.0f); if (e < a) { b = a; a = e; at = j + i; } else if (e < b) b = e; }
  }
  for (; j < n; j++) { const float d = max(s + sb[j] - 2 * q[j], 0.0f); if (d < a) { b = a; a = d; at = j; } else if (d < b) b = d; }
  ab[g] = at; d1[g] = a; d2[g] = b;
}
// best, ba: the best so far, from rows before `first`
kernel void best_in_columns(device const float* Q [[buffer(0)]], device const float* sa [[buffer(1)]], device const float* sb [[buffer(2)]], device int* ba [[buffer(3)]], device float* best [[buffer(4)]], constant float& rows [[buffer(5)]], constant float& nb [[buffer(6)]], constant float& first [[buffer(7)]], uint g [[thread_position_in_grid]]) {
  const int n = int(nb); const float s = sb[g]; float a = best[g]; int at = ba[g];
  for (int i = 0; i < int(rows); i++) { const float d = max(sa[i] + s - 2 * Q[i * n + int(g)], 0.0f); if (d < a) { a = d; at = int(first) + i; } }
  ba[g] = at; best[g] = a;
}

// ---- AdaLAM (see adalam.py). Matches are sorted by rising distance ratio; "match" below is a position in that order.
// pts: per match x, y in the first photo and x, y in the second. F: seed radius^2, neighbourhood radius in each photo, scale rate (0: not used), cosine of the
// largest turn (-2: not used), least inliers, least confidence, largest stretch^2
constant float TINY = 5.9604645e-8f;  // 2^-24, the smallest residual area

// Seeds: matches that may be one, and that are the best such match within their circle
kernel void seeds(device const float* pts [[buffer(0)]], device const float* ratio [[buffer(1)]], device const int* may [[buffer(2)]], device int* out [[buffer(3)]], constant float* F [[buffer(4)]], uint g [[thread_position_in_grid]]) {
  int top = may[g]; const float x = pts[4 * g], y = pts[4 * g + 1];
  for (int j = 0; top && j < int(g) && ratio[j] < ratio[g]; j++) { const float a = pts[4 * j] - x, b = pts[4 * j + 1] - y; if (may[j] && a * a + b * b < F[0]) top = 0; }
  out[g] = top;
}

// Position of match i relative to seed s in both photos, in neighbourhood radii. False when it is no neighbour. rel: per match, change of scale and of angle
inline bool relative(device const float* pts, device const float* rel, constant float* F, int s, int i, thread float* v) {
  v[0] = (pts[4 * i] - pts[4 * s]) / F[1]; v[1] = (pts[4 * i + 1] - pts[4 * s + 1]) / F[1]; if (!(v[0] * v[0] + v[1] * v[1] < 1)) return false;
  v[2] = (pts[4 * i + 2] - pts[4 * s + 2]) / F[2]; v[3] = (pts[4 * i + 3] - pts[4 * s + 3]) / F[2]; if (!(v[2] * v[2] + v[3] * v[3] < 1)) return false;
  if (F[3] > 0) { const float r = rel[2 * s] / rel[2 * i]; if (!(r < F[3] && r > 1 / F[3])) return false; }
  return !(F[4] > -2) || cos(rel[2 * i + 1] - rel[2 * s + 1]) > F[4];
}
// Which matches are neighbours of which seed: 0 no, 1 yes, 2 yes, but not counted as evidence, because an earlier neighbour has the same place in one of the photos.
// prev: the match before this one at the same place, in the first and in the second photo (-1: none). One thread per match and seed: there are few seeds, so a thread for each would leave a GPU idle
kernel void neighbours(device const float* pts [[buffer(0)]], device const float* rel [[buffer(1)]], device const int* prev [[buffer(2)]], device const int* seed [[buffer(3)]], constant float* F [[buffer(4)]], device int* out [[buffer(5)]], constant float& n [[buffer(6)]], uint2 g [[thread_position_in_grid]]) {
  const int i = g.x, s = seed[g.y]; float v[4], w[4]; int r = relative(pts, rel, F, s, i, v) ? 1 : 0;
  for (int side = 0; side < 2; side++) for (int q = prev[2 * i + side]; r == 1 && q >= 0; q = prev[2 * q + side]) if (relative(pts, rel, F, s, q, w)) r = 2;
  out[int(g.y) * int(n) + i] = r;
}
// near: relative position of each neighbour; who: the match, or ~match if it isn't evidence. cell: row * n + match in the table above; slot: where to put it
kernel void gather(device const float* pts [[buffer(0)]], device const float* rel [[buffer(1)]], device const int* seed [[buffer(2)]], constant float* F [[buffer(3)]], device const int* table [[buffer(4)]], device const int* cell [[buffer(5)]], device const int* slot [[buffer(6)]],
                   device float* near [[buffer(7)]], device int* who [[buffer(8)]], constant float& n [[buffer(9)]], uint g [[thread_position_in_grid]]) {
  const int c = cell[g], i = c % int(n), at = slot[g]; float v[4]; relative(pts, rel, F, seed[c / int(n)], i, v);
  who[at] = table[c] == 1 ? i : ~i; for (int k = 0; k < 4; k++) near[4 * at + k] = v[k];
}

inline float residual(device const float* A, device const float* v) { const float a = A[0] * v[0] + A[1] * v[1] - v[2], b = A[2] * v[0] + A[3] * v[1] - v[3]; return a * a + b * b; }
inline bool stretch_ok(thread const float* A, float most) {
  const float a = A[0] * A[0] + A[1] * A[1], b = A[2] * A[2] + A[3] * A[3], c = A[0] * A[2] + A[1] * A[3], d = sqrt((a - b) * (a - b) + 4 * c * c); return (a + b - d) / 2 >= 1 / most && (a + b + d) / 2 <= most;
}
// Trial maps, each through a pair of a seed's neighbours, and how many small residuals each has (0: it cannot win). count: neighbours per seed
kernel void trials(device const float* near [[buffer(0)]], device const int* count [[buffer(1)]], device const int* pairs [[buffer(2)]], device float* maps [[buffer(3)]], device int* size [[buffer(4)]], constant float* F [[buffer(5)]], constant float& room [[buffer(6)]], constant float& each [[buffer(7)]], uint2 g [[thread_position_in_grid]]) {
  const int t = g.x, s = g.y, m = count[s], i = pairs[2 * t], j = pairs[2 * t + 1], at = s * int(each) + t; size[at] = 0; if (j >= m || m < int(F[5])) return;
  device const float *v = near + 4 * s * int(room), *a = v + 4 * i, *b = v + 4 * j; const float det = a[0] * b[1] - b[0] * a[1]; if (!(fabs(det) > 1e-6f)) return;
  float A[4]; A[0] = (a[2] * b[1] - b[2] * a[1]) / det; A[1] = (a[0] * b[2] - b[0] * a[2]) / det; A[2] = (a[3] * b[1] - b[3] * a[1]) / det; A[3] = (a[0] * b[3] - b[0] * a[3]) / det;
  if (!stretch_ok(A, F[7])) return;
  device float* o = maps + 4 * at; for (int c = 0; c < 4; c++) o[c] = A[c];
  int n = 0; for (int k = 0; k < m; k++) n += residual(o, v + 4 * k) <= 1 / F[6]; size[at] = n < int(F[5]) + 3 ? 0 : n;
}
// Small residuals of map which[g] as whole numbers that sort like them; the last bit says whether the match counts as evidence. Each row is filled up with the largest number
kernel void small_residuals(device const float* near [[buffer(0)]], device const int* who [[buffer(1)]], device const int* count [[buffer(2)]], device const float* maps [[buffer(3)]], device const int* which [[buffer(4)]], device int* out [[buffer(5)]], constant float* F [[buffer(6)]],
                            constant float& room [[buffer(7)]], constant float& each [[buffer(8)]], constant float& width [[buffer(9)]], uint g [[thread_position_in_grid]]) {
  const int w = which[g], s = w / int(each), at = s * int(room), m = count[s], W = int(width); device int* o = out + int(g) * W; int n = 0;
  for (int i = 0; i < m && n < W; i++) { const float r = residual(maps + 4 * w, near + 4 * (at + i)); if (r <= 1 / F[6]) o[n++] = int(as_type<uint>(max(r, TINY)) << 1 | uint(who[at + i] >= 0)); }
  for (; n < W; n++) o[n] = 0x7fffffff;
}
// Support of a map: the largest residual area whose inliers are too many to be chance. key: rows of sorted residuals; seen: evidence up to each; need: evidence that chance allows
// per unit of area; last: position of that largest area + 1, or 0. The seed and the fitted pair don't count
kernel void support(device const int* key [[buffer(0)]], device const int* seen [[buffer(1)]], device const float* need [[buffer(2)]], device atomic_uint* last [[buffer(3)]], constant float* F [[buffer(4)]], constant float& width [[buffer(5)]], uint2 g [[thread_position_in_grid]]) {
  const int k = g.x, W = int(width), at = int(g.y) * W + k, least = int(F[5]); if (key[at] == 0x7fffffff) return;
  const int e = max(0, seen[at] - 3); const float area = as_type<float>(uint(key[at]) >> 1), n = need[g.y]; if (!(e >= least && e >= n * area)) return;
  if (k >= least && !(e - max(0, seen[at - least] - 3) >= n * max(area - as_type<float>(uint(key[at - least]) >> 1), TINY))) return;
  atomic_fetch_max_explicit(last + g.y, uint(k + 1), memory_order_relaxed);
}
// Least squares over the inliers of each seed's best map, a block of BLOCK neighbours per thread; the sums of a seed's blocks are added up afterwards
constant int BLOCK = 32;
kernel void sums(device const float* near [[buffer(0)]], device const int* count [[buffer(1)]], device const float* maps [[buffer(2)]], device const float* area [[buffer(3)]], device float* out [[buffer(4)]], constant float& room [[buffer(5)]], constant float& blocks [[buffer(6)]], uint2 g [[thread_position_in_grid]]) {
  const int s = g.y, m = count[s]; float t[7]; for (int c = 0; c < 7; c++) t[c] = 0;
  for (int i = int(g.x) * BLOCK; i < m && i < (int(g.x) + 1) * BLOCK; i++) { device const float* p = near + 4 * (s * int(room) + i); if (!(residual(maps + 4 * s, p) <= area[s])) continue;
    t[0] += p[0] * p[0]; t[1] += p[0] * p[1]; t[2] += p[1] * p[1]; t[3] += p[2] * p[0]; t[4] += p[2] * p[1]; t[5] += p[3] * p[0]; t[6] += p[3] * p[1]; }
  device float* o = out + 7 * (s * int(blocks) + int(g.x)); for (int c = 0; c < 7; c++) o[c] = t[c];
}
kernel void solve(device const float* sum [[buffer(0)]], device float* maps [[buffer(1)]], device int* ok [[buffer(2)]], constant float* F [[buffer(3)]], uint g [[thread_position_in_grid]]) {
  device const float* q = sum + 7 * g; const float xx = q[0], xy = q[1], yy = q[2], det = xx * yy - xy * xy; ok[g] = 0; if (!(det > 1e-6f * xx * yy + 1e-12f)) return;
  float A[4]; A[0] = (q[3] * yy - q[4] * xy) / det; A[1] = (q[4] * xx - q[3] * xy) / det; A[2] = (q[5] * yy - q[6] * xy) / det; A[3] = (q[6] * xx - q[5] * xy) / det; if (!stretch_ok(A, F[7])) return;
  for (int c = 0; c < 4; c++) maps[4 * g + c] = A[c]; ok[g] = 1;
}
// best: per match, the highest confidence (as bits) of the maps that it agrees with
kernel void inliers(device const float* near [[buffer(0)]], device const int* who [[buffer(1)]], device const int* count [[buffer(2)]], device const float* maps [[buffer(3)]], device const float* fits [[buffer(4)]], device atomic_uint* best [[buffer(5)]], constant float& room [[buffer(6)]], uint2 g [[thread_position_in_grid]]) {
  const int i = g.x, s = g.y, at = s * int(room) + i; device const float* f = fits + 3 * s; if (i >= count[s] || !(f[0] > 0) || !(residual(maps + 4 * s, near + 4 * at) <= f[2])) return;
  atomic_fetch_max_explicit(best + (who[at] >= 0 ? who[at] : ~who[at]), as_type<uint>(f[1]), memory_order_relaxed);
}
