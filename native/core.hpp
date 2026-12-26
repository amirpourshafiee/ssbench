// Native versions of the numeric loops in ssbench. Each has a Python twin that the tests compare it with.
#pragma once
#include <cstdint>
#include <string>
#include <vector>
namespace core {
// Nearest and second nearest rows of B for each row of A, and nearest row of A for each row of B, by squared Euclidean distance.
// norm2 > 0: every vector is taken to have that squared norm. Ties go to the lower index.
struct NN { std::vector<int> ab, ba; std::vector<float> d1, d2; };
void nearest(const float* A, int na, const float* B, int nb, int dim, float norm2, int threads, NN& out);
// The same result for 8-bit vectors, with the processor's 8-bit dot products where it has them (match_i8.cpp).
void nearest(const int8_t* A, int na, const int8_t* B, int nb, int dim, float norm2, int threads, NN& out);
// Kernels this processor can run, fastest first ("float" is always last); the one in use; and a way to pick another, for tests and timing.
std::vector<std::string> match_kernels(); std::string match_kernel(); bool use_match_kernel(const std::string& name);
// A faster search for 8-bit vectors of up to 248 numbers that can miss the nearest row (match_fast.cpp): only the rows of B whose signs differ least are
// compared. ba: nearest among the rows of A that were compared with it, or -1. Kernels as above.
void nearest_fast(const int8_t* A, int na, const int8_t* B, int nb, int dim, float norm2, int threads, NN& out);
std::vector<std::string> fast_kernels(); bool use_fast_kernel(const std::string& name);
// Mutual nearest neighbours that pass d1 < ratio * d2. kind arrays (or null) restrict matches to equal kinds. fast: with nearest_fast (8-bit only).
template <class T>
void match_ratio(const T* A, const int* ka, int na, const T* B, const int* kb, int nb, int dim, float norm2, float ratio, bool mutual, int threads,
                 std::vector<int>& ia, std::vector<int>& ib, std::vector<float>& r, bool fast = false);
void nearest_2d(const double* a, int na, const double* b, int nb, int threads, int* ab, int* ba, double* dist);
void anms_radius(const float* p, const float* s, int n, float robust, int threads, float* radius);  // points sorted by falling score
void radius_counts(const float* p, int n, const float* r, int nr, int threads, int* out);  // out: nr x n, each point counts itself
void bootstrap_auc(const double* sorted, const int64_t* rank_of, int n, const int64_t* idx, int n_boot, const double* t, int nt, int threads, double* out);
struct Gray { const float* p; int w, h; };
void refine(Gray A, Gray B, const double* ka, const double* kb, int n, const double* G, bool local, int radius, int search, int knn, double min_ncc, int threads, float* out, uint8_t* moved);
// AdaLAM (Cavalli et al., ECCV 2020): keeps nearest-neighbour matches that agree with a local affine map around a confident seed match.
struct AdalamParams { float area_ratio = 100, expansion = 4, min_confidence = 200, scale_rate = 1.5f, max_scale = 5, angle = 0.5235988f, seed_ratio = 0.8f; int iters = 128, min_inliers = 6; };
// One accepted neighbourhood: near p in the first photo, x maps to q + A (x - p) in the second (pixels, A row by row).
struct LocalMap { float p[2], q[2], A[4], confidence; };
// maps (optional) receives every accepted neighbourhood, in the order of its seed.
// nn[i]: match of point i (or -1); ratio[i]: its distance ratio; mutual[i]: whether it may be a seed. s0, s1, a0, a1 (scales, angles in radians) may be null.
// confidence[i] > 0 marks the matches that are kept. Returns false when no seed had enough support.
bool adalam(const float* p0, const float* p1, int n0, const int* nn, const float* ratio, const uint8_t* mutual, const float* s0, const float* s1, const float* a0, const float* a1,
            float area0, float area1, const AdalamParams& q, int threads, float* confidence, std::vector<LocalMap>* maps = nullptr);
template <class T>
void nearest_by_kind(const T* A, const int* ka, int na, const T* B, const int* kb, int nb, int dim, float norm2, int threads, std::vector<int>& nn, std::vector<float>& ratio, std::vector<uint8_t>& mutual, bool fast = false);
// Dominant in-plane rotation (radians) among angle differences, and the share of votes within 15 degrees of it.
void vote_rotation(const float* d, int n, float& angle, float& support);
// filters.cpp
void sum_taps(const uint8_t* img, int w, int h, const int* dx, const int* dy, const float* wt, int n, int threads, uint8_t* out);
void warp(const uint8_t* img, int w, int h, const double* M, int ow, int oh, int threads, uint8_t* out);
}  // namespace core
