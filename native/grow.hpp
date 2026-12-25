// Patch alignment: moves matches to sub-pixel precision, and finds more of them where their neighbours predict them.
// No descriptors and no learned numbers. Works on the pyramids of two extractors, which hold their photo after detect() or build_pyramid().
#pragma once
#include <vector>
#include "dash.hpp"
namespace dash {

// A patch is a grid of (2 half + 1)^2 samples, `spacing` keypoint sizes apart but at least `least` pixels. It is laid over the first photo and,
// through a 2x2 map A (pixels to pixels, row by row), over the second. Least squares then finds the affine change that lines the two up.
struct AlignParams { int half = 8; float spacing = .4f, least = 1.f; int iterations = 10; float settled = .01f; };  // settled: stop when a step is below this many samples

// x, y: matched points; size: keypoint size in the first photo; A: n maps. moved: better points in the second photo.
// before, after: correlation of the two patches (at most 1) at the start and at the best position found.
void align(const Extractor& E0, const Extractor& E1, const float* x, const float* y, const float* size, const float* A, int n, const AlignParams& q, int threads, float* moved, float* before, float* after);

struct GrowParams {
  int rounds = 2, most = 0;                 // passes over the photo; keypoints looked for, drawn evenly from the unmatched ones (0: all)
  float reach = .06f, drift = .02f;         // both times the square root of the photo's area: how near a match must be to predict a point, and how far from there it may be found
  float correlation = .8f, coarse = .6f;    // least correlation of a new match; and for trusting the first, coarser alignment
  float same = 2.f;                         // keypoints this many pixels from a match are taken as matched
  int border = 8;
  AlignParams wide{8, .8f, 2.f, 8, .01f}, fine{8, .4f, 1.f, 10, .01f};
};
struct Grown { std::vector<int> id; std::vector<float> y, correlation; };  // keypoint of the first photo, its place in the second, correlation

// seeds (px, py, pA; m of them): matches with their local maps. known (n_known points of the first photo): keypoints near these are skipped.
// k: n keypoints of the first photo as x, y, size. Results are the same for any number of threads.
void grow(const Extractor& E0, const Extractor& E1, const float* px, const float* py, const float* pA, int m, const float* known, int n_known, const float* k, int n, const GrowParams& q, int threads, Grown& out);

// For each of the m points q: the closest of the n points p (x, y pairs; the lower index if two are equally close), or -1 if there are none.
void closest(const float* p, int n, const float* q, int m, int threads, int* id);
}  // namespace dash
