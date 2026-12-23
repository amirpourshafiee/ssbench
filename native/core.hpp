// Native versions of the numeric loops in ssbench. Each has a Python twin that the tests compare it with.
#pragma once
#include <cstdint>
#include <vector>
namespace core {
// Nearest and second nearest rows of B for each row of A, and nearest row of A for each row of B, by squared Euclidean distance.
// norm2 > 0: every vector is taken to have that squared norm. Ties go to the lower index.
struct NN { std::vector<int> ab, ba; std::vector<float> d1, d2; };
void nearest(const float* A, int na, const float* B, int nb, int dim, float norm2, int threads, NN& out);
// Mutual nearest neighbours that pass d1 < ratio * d2. kind arrays (or null) restrict matches to equal kinds.
void match_ratio(const float* A, const int* ka, int na, const float* B, const int* kb, int nb, int dim, float norm2, float ratio, bool mutual, int threads,
                 std::vector<int>& ia, std::vector<int>& ib, std::vector<float>& r);
void nearest_2d(const double* a, int na, const double* b, int nb, int threads, int* ab, int* ba, double* dist);
void anms_radius(const float* p, const float* s, int n, float robust, int threads, float* radius);  // points sorted by falling score
void radius_counts(const float* p, int n, const float* r, int nr, int threads, int* out);  // out: nr x n, each point counts itself
void bootstrap_auc(const double* sorted, const int64_t* rank_of, int n, const int64_t* idx, int n_boot, const double* t, int nt, int threads, double* out);
struct Gray { const float* p; int w, h; };
void refine(Gray A, Gray B, const double* ka, const double* kb, int n, const double* G, bool local, int radius, int search, int knn, double min_ncc, int threads, float* out, uint8_t* moved);
// Dominant in-plane rotation (radians) among angle differences, and the share of votes within 15 degrees of it.
void vote_rotation(const float* d, int n, float& angle, float& support);
}  // namespace core
