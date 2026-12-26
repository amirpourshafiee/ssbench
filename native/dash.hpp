// DASH: DoH + Aligned multi-Support Hybrid descriptor.
// A CPU local feature: detector, orientation, descriptor, matcher. No runtime dependencies.
#pragma once
#include <cstdint>
#include <vector>
#include "core.hpp"

namespace dash {

struct Params {
  int max_keypoints = 0;       // 0 = keep everything above threshold
  float threshold = 0.012f;    // on sqrt(|det Hessian|), scale-normalised, image in [0,1]
  int intervals = 3;           // detection levels per octave
  float sigma0 = 1.0f;         // blur of level 0, in octave pixels
  int extra = 3;               // extra levels kept at full resolution before the first halving, so later
                               // octaves are never sampled below sigma0*2^(extra/intervals) pixels of blur
  float edge_ratio = 10.f;     // max ratio of principal curvatures
  bool saddles = false;        // also keep det<0 extrema (more matches, worse localisation in 3D)
  float saddle_weight = 0.7f;  // response multiplier for saddles when ranking
  float scale_power = 0.25f;   // ranking key = response * sigma^scale_power
  float balance = 0.f;         // 0 = pure top-N; >0 penalises rank inside a grid cell
  int cell = 48;               // grid cell in pixels for balancing
  float ori_peak = 0.8f;       // secondary orientation threshold; >1 = single orientation
  bool upright = false;
  int detector = 0;            // 0 = det Hessian (blobs and saddles), 1 = Laplacian (blobs, as SIFT's DoG approximates)
  bool upsample = false;       // start the pyramid at twice the input resolution
  int threads = 1;
  bool fast = false;           // projection in 16-bit numbers, and match_pair compares short lists only (match_fast.cpp)
};

enum Kind : int { DARK = 0, BRIGHT = 1, SADDLE = 2 };

struct KeyPoint { float x, y, sigma, angle, response; int kind; };

constexpr int P = 16;          // samples per support side
constexpr int NO = 8;          // orientation channels
constexpr int SIX = 6;         // raw descriptors that project_fast takes at once

// Pooling layout and projection. Loaded once from the trained model.
struct Model {
  std::vector<float> support;  // support width in multiples of keypoint sigma
  int cells = 0;               // pooling cells per support (cartesian first, then polar)
  int cart_cells = 0;          // cells pooled with absolute angle; rest use radial angle
  std::vector<float> pool;     // cells x P*P
  float mag_power = 1.f;       // gradient magnitude exponent
  int out_dim = 0;             // 0 = emit raw descriptor
  std::vector<float> mean;     // raw
  std::vector<float> proj;     // out_dim x raw
  struct Box { int x, y0, y1; bool wide; };
  std::vector<Box> box;        // non-zero window of each cell, derived from pool
  void index_pool();
  // The projection in 16-bit whole numbers, for Params::fast: panels of 16 rows, two raw values at a time. scale and shift turn a row's sum into its number.
  std::vector<int16_t> whole; std::vector<float> scale, shift;
  void round_projection();
  // Optional keypoint scorer: raw descriptor + 6 context numbers -> hidden ReLU layer -> score.
  int s_hidden = 0;
  std::vector<float> s_w1, s_b1, s_w2;  // hidden x (raw + 6), hidden, hidden
  int raw_dim() const { return (int)support.size() * cells * NO; }
};

struct Level { int w = 0, h = 0, stride = 0; std::vector<float> buf;
  float* row(int y) { return buf.data() + (size_t)y * stride; }
  const float* row(int y) const { return buf.data() + (size_t)y * stride; }
  void resize(int W, int H) { w = W; h = H; stride = (W + 23) & ~7; size_t n = (size_t)stride * H + 16; if (buf.size() < n) buf.resize(n); } };

struct Timing { double score = 0, pyramid = 0, detect = 0, orient = 0, describe = 0; };

class Extractor {
 public:
  Params prm; Model mdl; Timing timing;
  // Detect only.
  std::vector<KeyPoint> detect(const uint8_t* img, int w, int h, int stride);
  // Uses the pyramid of the last detect() call. out: n x dim, float (L2 normalised when projected).
  void describe(const std::vector<KeyPoint>& k, float* out);
  // Same, quantised to int8 (scale 512, saturating). Requires a projection.
  void describe_i8(const std::vector<KeyPoint>& k, int8_t* out);
  // Detects pool * max_keypoints candidates, keeps the max_keypoints that the scorer ranks highest, describes those.
  // response is replaced by the learned score.
  std::vector<KeyPoint> detect_describe_scored(const uint8_t* img, int w, int h, int stride, int pool, std::vector<int8_t>& desc);
  // Scores candidates of the last detect() call and keeps the best max_keypoints.
  std::vector<KeyPoint> select_scored(const std::vector<KeyPoint>& k, int w, int h, std::vector<int8_t>& desc);
  std::vector<KeyPoint> orient(const std::vector<KeyPoint>& k) const;  // assigns orientations; may duplicate keypoints
  void build_pyramid(const uint8_t* img, int w, int h, int stride);
  float level_sigma(int o, int i) const;  // blur in octave pixels
  // The pyramid level whose blur is closest to `blur` (photo pixels). step: photo pixels per pixel of that level.
  const Level& level(float blur, float& step) const;
  bool ready() const { return !pyr_.empty(); }  // whether there is a pyramid
  const Level& photo() const { return raw_; }  // the photo itself, from 0 to 1
  int width() const { return w_; }              // of the photo it was built from
  int height() const { return h_; }
  int octave_levels(int o) const { return prm.intervals + (o ? 0 : prm.extra); }  // detection levels
 private:
  std::vector<std::vector<Level>> pyr_; // [octave][level]
  std::vector<Level> det_;              // DoH of the current octave
  std::vector<float> tmp_;
  Level raw_;
  int w_ = 0, h_ = 0;
  void raw_desc(const KeyPoint& k, float* raw) const;
  void project(const float* raw, float* out) const;
  void project_fast(const float* const* raw, int m, float* out) const;  // m <= SIX raw descriptors, out: m x out_dim
  template <class F> void describe_range(const std::vector<KeyPoint>& k, int a, int b, F emit) const;  // emit(i, numbers of k[i])
  int orientations(const KeyPoint& k, float* ang) const;
  void sample(float x, float y, float sigma_step, float blur, float c, float s, int n, float* out) const;
};

struct PairResult { std::vector<KeyPoint> k[2]; std::vector<int> ia, ib; std::vector<float> ratio; float angle = 0, support = 0; std::vector<int8_t> d[2]; std::vector<core::LocalMap> maps; };
// d: descriptors of k. maps: the local maps AdaLAM accepted (consistent = true only).
// pool > 0 uses the learned scorer. find_rotation = false uses `given` (radians, second photo relative to the first).
PairResult match_pair(Extractor& E0, Extractor& E1, const uint8_t* a, int wa, int ha, const uint8_t* b, int wb, int hb, int pool, float ratio, int votes, bool find_rotation, float given, bool consistent = false);
}  // namespace dash
