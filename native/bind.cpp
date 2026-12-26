#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cstring>
#include "core.hpp"
#include "dash.hpp"
#include "grow.hpp"
namespace py = pybind11; using namespace dash;
using F = py::array_t<float, py::array::c_style | py::array::forcecast>;
static std::vector<KeyPoint> in(F k, py::array_t<int, py::array::c_style | py::array::forcecast> kind) { auto a = k.unchecked<2>(); auto b = kind.unchecked<1>(); std::vector<KeyPoint> v(a.shape(0)); for (ssize_t i = 0; i < a.shape(0); i++) v[i] = {a(i, 0), a(i, 1), a(i, 2), a(i, 3), a(i, 4), b(i)}; return v; }
static py::tuple outk(const std::vector<KeyPoint>& v) { py::array_t<float> k({(ssize_t)v.size(), (ssize_t)5}); py::array_t<int> t((ssize_t)v.size()); float* p = k.mutable_data(); int* q = t.mutable_data(); for (size_t i = 0; i < v.size(); i++) { p[5 * i] = v[i].x; p[5 * i + 1] = v[i].y; p[5 * i + 2] = v[i].sigma; p[5 * i + 3] = v[i].angle; p[5 * i + 4] = v[i].response; q[i] = v[i].kind; } return py::make_tuple(k, t); }
static void chk(const py::array_t<uint8_t, py::array::c_style>& a) { if (a.ndim() != 2 || a.shape(0) < 32 || a.shape(1) < 32) throw std::invalid_argument("expected a 2-D uint8 image of at least 32x32"); }
using D_ = py::array_t<double, py::array::c_style | py::array::forcecast>; using I_ = py::array_t<int, py::array::c_style | py::array::forcecast>; using L_ = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;
template <class T> static py::array_t<T> vec(const std::vector<T>& v) { return py::array_t<T>(v.size(), v.data()); }
static void two(const py::array& a, const char* what) { if (a.ndim() != 2 || a.shape(1) != 2) throw std::invalid_argument(std::string(what) + " must be N x 2"); }
static py::array_t<float> outm(const std::vector<core::LocalMap>& v) { py::array_t<float> L({(ssize_t)v.size(), (ssize_t)9}); if (!v.empty()) std::memcpy(L.mutable_data(), v.data(), sizeof(core::LocalMap) * v.size()); return L; }
using I8 = py::array_t<int8_t, py::array::c_style>;  // listed before the float versions, so that 8-bit descriptors stay 8-bit
PYBIND11_MODULE(_native, m) {
  m.def("match_kernels", &core::match_kernels); m.def("match_kernel", &core::match_kernel);
  m.def("fast_kernels", &core::fast_kernels);
  m.def("use_fast_kernel", [](const std::string& s) { if (!core::use_fast_kernel(s)) throw std::invalid_argument("this processor has no short-list matcher called " + s); });
  m.def("use_match_kernel", [](const std::string& s) { if (!core::use_match_kernel(s)) throw std::invalid_argument("this processor has no matcher called " + s); });
  py::class_<Params>(m, "Params").def(py::init<>())
#define R(x) .def_readwrite(#x, &Params::x)
      R(max_keypoints) R(threshold) R(intervals) R(sigma0) R(edge_ratio) R(saddles) R(saddle_weight) R(scale_power) R(balance) R(cell) R(ori_peak) R(upright) R(threads) R(detector) R(upsample) R(extra) R(fast);
  py::class_<Extractor>(m, "Extractor").def(py::init<>()).def_readwrite("params", &Extractor::prm)
      .def("set_model", [](Extractor& e, std::vector<float> sup, F pool, int cart, float mp, py::object mean, py::object proj) {
        Model M; M.support = sup; M.cells = pool.shape(0); if (pool.shape(1) != P * P) throw std::invalid_argument("pool must be cells x 256"); M.cart_cells = cart; M.pool.assign(pool.data(), pool.data() + pool.size()); M.mag_power = mp;
        if (!proj.is_none()) { F w = proj.cast<F>(), u = mean.cast<F>(); if (w.shape(1) != M.raw_dim() || u.size() != M.raw_dim()) throw std::invalid_argument("projection does not match pooling layout"); M.out_dim = w.shape(0); M.proj.assign(w.data(), w.data() + w.size()); M.mean.assign(u.data(), u.data() + u.size()); }
        M.index_pool(); if (M.out_dim) M.round_projection(); e.mdl = M; })
      .def("detect", [](Extractor& e, py::array_t<uint8_t, py::array::c_style> a) { chk(a); std::vector<KeyPoint> k; { py::gil_scoped_release g; k = e.detect(a.data(), a.shape(1), a.shape(0), a.shape(1)); } return outk(k); })
      .def("describe", [](Extractor& e, F k, py::array_t<int> t) { auto v = in(k, t); int D = e.mdl.out_dim ? e.mdl.out_dim : e.mdl.raw_dim(); py::array_t<float> o({(ssize_t)v.size(), (ssize_t)D}); e.describe(v, o.mutable_data()); return o; })
      .def("set_image", [](Extractor& e, py::array_t<uint8_t, py::array::c_style> a) { chk(a); e.build_pyramid(a.data(), a.shape(1), a.shape(0), a.shape(1)); })
      .def("detect_and_compute", [](Extractor& e, py::array_t<uint8_t, py::array::c_style> a) { chk(a); if (!e.mdl.out_dim) throw std::runtime_error("no projection loaded"); std::vector<KeyPoint> k = e.detect(a.data(), a.shape(1), a.shape(0), a.shape(1)); py::array_t<int8_t> o({(ssize_t)k.size(), (ssize_t)e.mdl.out_dim}); e.describe_i8(k, o.mutable_data()); auto t = outk(k); return py::make_tuple(t[0], t[1], o); })
      .def("set_scorer", [](Extractor& e, F w1, F b1, F w2) {
        if (w1.ndim() != 2 || w1.shape(1) != e.mdl.raw_dim() + 6 || b1.size() != w1.shape(0) || w2.size() != w1.shape(0)) throw std::invalid_argument("scorer does not match the descriptor layout");
        e.mdl.s_hidden = w1.shape(0); e.mdl.s_w1.assign(w1.data(), w1.data() + w1.size()); e.mdl.s_b1.assign(b1.data(), b1.data() + b1.size()); e.mdl.s_w2.assign(w2.data(), w2.data() + w2.size()); })
      .def("detect_describe_scored", [](Extractor& e, py::array_t<uint8_t, py::array::c_style> a, int pool) { chk(a); if (!e.mdl.s_hidden || !e.mdl.out_dim) throw std::runtime_error("no scorer loaded"); if (e.prm.max_keypoints < 1 || pool < 1) throw std::invalid_argument("the scorer needs a keypoint budget");
        std::vector<int8_t> d; std::vector<KeyPoint> k = e.detect_describe_scored(a.data(), a.shape(1), a.shape(0), a.shape(1), pool, d); py::array_t<int8_t> o({(ssize_t)k.size(), (ssize_t)e.mdl.out_dim}); std::copy(d.begin(), d.end(), o.mutable_data()); auto t = outk(k); return py::make_tuple(t[0], t[1], o); })
      .def("timing", [](Extractor& e) { py::dict d; d["score"] = e.timing.score; d["pyramid"] = e.timing.pyramid; d["detect"] = e.timing.detect; d["orient"] = e.timing.orient; d["describe"] = e.timing.describe; return d; });
  m.def("match_ratio", [](I8 a, I8 b, float ratio, bool mutual, py::object ka, py::object kb, float norm2, int th, bool fast) {
    if (a.ndim() != 2 || b.ndim() != 2 || a.shape(1) != b.shape(1)) throw std::invalid_argument("descriptors must be N x D with equal D");
    I_ p, q; const int *x = nullptr, *y = nullptr; if (!ka.is_none() && !kb.is_none()) { p = ka.cast<I_>(); q = kb.cast<I_>(); if (p.size() != a.shape(0) || q.size() != b.shape(0)) throw std::invalid_argument("one kind per descriptor"); x = p.data(); y = q.data(); }
    std::vector<int> i, j; std::vector<float> r; { py::gil_scoped_release g; core::match_ratio(a.data(), x, a.shape(0), b.data(), y, b.shape(0), a.shape(1), norm2, ratio, mutual, th, i, j, r, fast); }
    return py::make_tuple(vec(i), vec(j), vec(r)); }, py::arg("a"), py::arg("b"), py::arg("ratio"), py::arg("mutual") = true, py::arg("kind_a") = py::none(), py::arg("kind_b") = py::none(), py::arg("norm2") = 0.f, py::arg("threads") = 1, py::arg("fast") = false);
  m.def("match_ratio", [](F a, F b, float ratio, bool mutual, py::object ka, py::object kb, float norm2, int th, bool fast) {
    if (fast) throw std::invalid_argument("fast needs 8-bit descriptors");
    if (a.ndim() != 2 || b.ndim() != 2 || a.shape(1) != b.shape(1)) throw std::invalid_argument("descriptors must be N x D with equal D");
    I_ p, q; const int *x = nullptr, *y = nullptr; if (!ka.is_none() && !kb.is_none()) { p = ka.cast<I_>(); q = kb.cast<I_>(); if (p.size() != a.shape(0) || q.size() != b.shape(0)) throw std::invalid_argument("one kind per descriptor"); x = p.data(); y = q.data(); }
    std::vector<int> i, j; std::vector<float> r; { py::gil_scoped_release g; core::match_ratio(a.data(), x, a.shape(0), b.data(), y, b.shape(0), a.shape(1), norm2, ratio, mutual, th, i, j, r); }
    return py::make_tuple(vec(i), vec(j), vec(r)); }, py::arg("a"), py::arg("b"), py::arg("ratio"), py::arg("mutual") = true, py::arg("kind_a") = py::none(), py::arg("kind_b") = py::none(), py::arg("norm2") = 0.f, py::arg("threads") = 1, py::arg("fast") = false);
  m.def("nearest_2d", [](D_ a, D_ b, int th) { two(a, "a"); two(b, "b"); if (!a.shape(0) || !b.shape(0)) throw std::invalid_argument("empty point set"); I_ x(a.shape(0)), y(b.shape(0)); D_ d(a.shape(0));
    core::nearest_2d(a.data(), a.shape(0), b.data(), b.shape(0), th, x.mutable_data(), y.mutable_data(), d.mutable_data()); return py::make_tuple(x, y, d); });
  m.def("anms_radius", [](F p, F s, float robust, int th) { two(p, "points"); if (s.size() != p.shape(0)) throw std::invalid_argument("one score per point"); F r(p.shape(0)); core::anms_radius(p.data(), s.data(), p.shape(0), robust, th, r.mutable_data()); return r; });
  m.def("radius_counts", [](F p, F r, int th) { two(p, "points"); I_ o({r.size(), p.shape(0)}); core::radius_counts(p.data(), p.shape(0), r.data(), r.size(), th, o.mutable_data()); return o; });
  m.def("bootstrap_auc", [](D_ sorted, L_ rank, L_ idx, D_ t, int th) { const ssize_t n = sorted.size(); if (rank.size() != n || idx.ndim() != 2 || idx.shape(1) != n) throw std::invalid_argument("index matrix must be n_boot x n");
    for (ssize_t i = 0; i < idx.size(); i++) if (idx.data()[i] < 0 || idx.data()[i] >= n) throw std::out_of_range("resampling index");
    for (ssize_t i = 0; i < n; i++) if (rank.data()[i] < 0 || rank.data()[i] >= n) throw std::out_of_range("rank");
    D_ o({idx.shape(0), t.size()}); core::bootstrap_auc(sorted.data(), rank.data(), n, idx.data(), idx.shape(0), t.data(), t.size(), th, o.mutable_data()); return o; });
  m.def("refine", [](F A, F B, D_ ka, D_ kb, D_ G, bool local, int radius, int search, int knn, double ncc, int th) { two(ka, "ka"); two(kb, "kb"); if (ka.shape(0) != kb.shape(0) || A.ndim() != 2 || B.ndim() != 2 || G.size() != 4 || radius < 1 || search < 1) throw std::invalid_argument("bad refine input");
    F o({ka.shape(0), (ssize_t)2}); py::array_t<bool> mv(ka.shape(0)); core::refine({A.data(), (int)A.shape(1), (int)A.shape(0)}, {B.data(), (int)B.shape(1), (int)B.shape(0)}, ka.data(), kb.data(), ka.shape(0), G.data(), local, radius, search, knn, ncc, th, o.mutable_data(), (uint8_t*)mv.mutable_data()); return py::make_tuple(o, mv); });
  m.def("nearest_by_kind", [](I8 a, I8 b, py::object ka, py::object kb, float norm2, int th, bool fast) { if (a.ndim() != 2 || b.ndim() != 2 || a.shape(1) != b.shape(1)) throw std::invalid_argument("descriptors must be N x D with equal D");
    I_ p, q; const int *x = nullptr, *y = nullptr; if (!ka.is_none() && !kb.is_none()) { p = ka.cast<I_>(); q = kb.cast<I_>(); if (p.size() != a.shape(0) || q.size() != b.shape(0)) throw std::invalid_argument("one kind per descriptor"); x = p.data(); y = q.data(); }
    std::vector<int> nn; std::vector<float> r; std::vector<uint8_t> mu; { py::gil_scoped_release g; core::nearest_by_kind(a.data(), x, a.shape(0), b.data(), y, b.shape(0), a.shape(1), norm2, th, nn, r, mu, fast); }
    py::array_t<bool> m(mu.size()); for (size_t i = 0; i < mu.size(); i++) m.mutable_data()[i] = mu[i]; return py::make_tuple(vec(nn), vec(r), m); },
    py::arg("a"), py::arg("b"), py::arg("kind_a"), py::arg("kind_b"), py::arg("norm2"), py::arg("threads"), py::arg("fast") = false);
  m.def("nearest_by_kind", [](F a, F b, py::object ka, py::object kb, float norm2, int th, bool fast) { if (fast) throw std::invalid_argument("fast needs 8-bit descriptors");
    if (a.ndim() != 2 || b.ndim() != 2 || a.shape(1) != b.shape(1)) throw std::invalid_argument("descriptors must be N x D with equal D");
    I_ p, q; const int *x = nullptr, *y = nullptr; if (!ka.is_none() && !kb.is_none()) { p = ka.cast<I_>(); q = kb.cast<I_>(); if (p.size() != a.shape(0) || q.size() != b.shape(0)) throw std::invalid_argument("one kind per descriptor"); x = p.data(); y = q.data(); }
    std::vector<int> nn; std::vector<float> r; std::vector<uint8_t> mu; { py::gil_scoped_release g; core::nearest_by_kind(a.data(), x, a.shape(0), b.data(), y, b.shape(0), a.shape(1), norm2, th, nn, r, mu); }
    py::array_t<bool> m(mu.size()); for (size_t i = 0; i < mu.size(); i++) m.mutable_data()[i] = mu[i]; return py::make_tuple(vec(nn), vec(r), m); },
    py::arg("a"), py::arg("b"), py::arg("kind_a"), py::arg("kind_b"), py::arg("norm2"), py::arg("threads"), py::arg("fast") = false);
  py::class_<core::AdalamParams>(m, "AdalamParams").def(py::init<>())
#define Q(x) .def_readwrite(#x, &core::AdalamParams::x)
      Q(area_ratio) Q(expansion) Q(min_confidence) Q(scale_rate) Q(max_scale) Q(angle) Q(seed_ratio) Q(iters) Q(min_inliers);
  m.def("adalam", [](F p0, F p1, I_ nn, F r, py::array_t<bool, py::array::c_style | py::array::forcecast> mu, py::object s0, py::object s1, py::object a0, py::object a1, float A0, float A1, const core::AdalamParams& q, int th) {
    two(p0, "points"); two(p1, "points"); const ssize_t n = p0.shape(0); if (nn.size() != n || r.size() != n || mu.size() != n || !(A0 > 0 && A1 > 0) || q.min_inliers < 1) throw std::invalid_argument("bad adalam input");
    for (ssize_t i = 0; i < n; i++) if (nn.data()[i] >= p1.shape(0)) throw std::out_of_range("match index"); auto opt = [](py::object o, ssize_t k) { if (o.is_none()) return F(0); F f = o.cast<F>(); if (f.size() != k) throw std::invalid_argument("one value per keypoint"); return f; };
    F x = opt(s0, n), y = opt(s1, p1.shape(0)), u = opt(a0, n), v = opt(a1, p1.shape(0)); F c(n); auto d = [](F& f) { return f.size() ? f.data() : nullptr; };
    std::vector<core::LocalMap> maps; bool ok = core::adalam(p0.data(), p1.data(), n, nn.data(), r.data(), (const uint8_t*)mu.data(), d(x), d(y), d(u), d(v), A0, A1, q, th, c.mutable_data(), &maps); return py::make_tuple(ok, c, outm(maps)); });
  using P8 = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>;
  m.def("sum_taps", [](P8 a, I_ dx, I_ dy, F k, int th) { if (a.ndim() != 2 || !a.size() || !dx.size() || dx.size() != dy.size() || dx.size() != k.size()) throw std::invalid_argument("needs a gray photo and one weight per shift");
    P8 o({a.shape(0), a.shape(1)}); core::sum_taps(a.data(), a.shape(1), a.shape(0), dx.data(), dy.data(), k.data(), dx.size(), th, o.mutable_data()); return o; });
  m.def("warp", [](P8 a, D_ M, int w, int h, int th) { if (a.ndim() != 2 || !a.size() || M.size() != 6 || w < 1 || h < 1) throw std::invalid_argument("needs a gray photo, a 2 x 3 matrix and a size");
    P8 o({(ssize_t)h, (ssize_t)w}); core::warp(a.data(), a.shape(1), a.shape(0), M.data(), w, h, th, o.mutable_data()); return o; });
  m.def("vote_rotation", [](F d) { float a, s; core::vote_rotation(d.data(), d.size(), a, s); return py::make_tuple(a, s); });
  m.def("align", [](Extractor& a, Extractor& b, F x, F y, F size, F A, int half, float spacing, float least, int iterations, float settled, int th) { two(x, "x"); two(y, "y"); const ssize_t n = x.shape(0); if (y.shape(0) != n || size.size() != n || A.size() != 4 * n) throw std::invalid_argument("one point, size and 2x2 map per match");
    F m({n, (ssize_t)2}), c0(n), c1(n); { float *p = m.mutable_data(), *q = c0.mutable_data(), *r = c1.mutable_data(); py::gil_scoped_release g; align(a, b, x.data(), y.data(), size.data(), A.data(), (int)n, {half, spacing, least, iterations, settled}, th, p, q, r); } return py::make_tuple(m, c0, c1); },
    py::arg("e0"), py::arg("e1"), py::arg("x"), py::arg("y"), py::arg("size"), py::arg("maps"), py::arg("half") = 8, py::arg("spacing") = .4f, py::arg("least") = 1.f, py::arg("iterations") = 10, py::arg("settled") = .01f, py::arg("threads") = 1);
  m.def("grow", [](Extractor& a, Extractor& b, F x, F y, F A, F known, F k, int rounds, int most, float reach, float drift, float correlation, int th) { two(x, "x"); two(y, "y"); two(known, "known"); const ssize_t n = x.shape(0); if (y.shape(0) != n || A.size() != 4 * n) throw std::invalid_argument("one 2x2 map per seed"); if (k.ndim() != 2 || k.shape(1) != 3) throw std::invalid_argument("keypoints must be N x 3: x, y, size");
    GrowParams q; q.rounds = rounds; q.most = most; q.reach = reach; q.drift = drift; q.correlation = correlation; Grown o; { py::gil_scoped_release g; grow(a, b, x.data(), y.data(), A.data(), (int)n, known.data(), (int)known.shape(0), k.data(), (int)k.shape(0), q, th, o); }
    F p({(ssize_t)o.id.size(), (ssize_t)2}); std::copy(o.y.begin(), o.y.end(), p.mutable_data()); return py::make_tuple(vec(o.id), p, vec(o.correlation)); },
    py::arg("e0"), py::arg("e1"), py::arg("x"), py::arg("y"), py::arg("maps"), py::arg("known"), py::arg("keypoints"), py::arg("rounds") = 2, py::arg("most") = 0, py::arg("reach") = .06f, py::arg("drift") = .02f, py::arg("correlation") = .8f, py::arg("threads") = 1);
  m.def("closest", [](F p, F q, int th) { two(p, "p"); two(q, "q"); I_ o(q.shape(0)); { int* d = o.mutable_data(); py::gil_scoped_release g; closest(p.data(), (int)p.shape(0), q.data(), (int)q.shape(0), th, d); } return o; }, py::arg("p"), py::arg("q"), py::arg("threads") = 1);
  using U8 = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>;
  m.def("match_pair", [](Extractor& x, Extractor& y, U8 a, U8 b, int pool, float ratio, int votes, py::object angle, bool consistent) { chk(a); chk(b); if (&x == &y) throw std::invalid_argument("needs two extractors"); if (!x.mdl.out_dim || !y.mdl.out_dim || (pool > 0 && (!x.mdl.s_hidden || !y.mdl.s_hidden || x.prm.max_keypoints < 1))) throw std::runtime_error("model is missing a part this mode needs");
    PairResult o; const bool find = angle.is_none(); const float g = find ? 0.f : angle.cast<float>(); { py::gil_scoped_release gl; o = match_pair(x, y, a.data(), a.shape(1), a.shape(0), b.data(), b.shape(1), b.shape(0), pool, ratio, votes, find, g, consistent); }
    py::list f; for (int s = 0; s < 2; s++) { auto t = outk(o.k[s]); py::array_t<int8_t> d({(ssize_t)o.k[s].size(), (ssize_t)x.mdl.out_dim}); std::copy(o.d[s].begin(), o.d[s].end(), d.mutable_data()); f.append(py::make_tuple(t[0], t[1], d)); }
    return py::make_tuple(f[0], f[1], vec(o.ia), vec(o.ib), vec(o.ratio), o.angle, o.support, outm(o.maps)); }, py::arg("e0"), py::arg("e1"), py::arg("img0"), py::arg("img1"), py::arg("pool"), py::arg("ratio"), py::arg("votes"), py::arg("angle") = py::none(), py::arg("consistent") = false);
}
