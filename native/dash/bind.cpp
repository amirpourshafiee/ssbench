#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "dash.hpp"
namespace py = pybind11; using namespace dash;
using F = py::array_t<float, py::array::c_style | py::array::forcecast>;
static std::vector<KeyPoint> in(F k, py::array_t<int, py::array::c_style | py::array::forcecast> kind) { auto a = k.unchecked<2>(); auto b = kind.unchecked<1>(); std::vector<KeyPoint> v(a.shape(0)); for (ssize_t i = 0; i < a.shape(0); i++) v[i] = {a(i, 0), a(i, 1), a(i, 2), a(i, 3), a(i, 4), b(i)}; return v; }
static py::tuple outk(const std::vector<KeyPoint>& v) { py::array_t<float> k({(ssize_t)v.size(), (ssize_t)5}); py::array_t<int> t((ssize_t)v.size()); float* p = k.mutable_data(); int* q = t.mutable_data(); for (size_t i = 0; i < v.size(); i++) { p[5 * i] = v[i].x; p[5 * i + 1] = v[i].y; p[5 * i + 2] = v[i].sigma; p[5 * i + 3] = v[i].angle; p[5 * i + 4] = v[i].response; q[i] = v[i].kind; } return py::make_tuple(k, t); }
static void chk(const py::array_t<uint8_t, py::array::c_style>& a) { if (a.ndim() != 2 || a.shape(0) < 32 || a.shape(1) < 32) throw std::invalid_argument("expected a 2-D uint8 image of at least 32x32"); }
PYBIND11_MODULE(_dash, m) {
  py::class_<Params>(m, "Params").def(py::init<>())
#define R(x) .def_readwrite(#x, &Params::x)
      R(max_keypoints) R(threshold) R(intervals) R(sigma0) R(edge_ratio) R(saddles) R(saddle_weight) R(scale_power) R(balance) R(cell) R(ori_peak) R(upright) R(threads) R(detector) R(upsample) R(extra);
  py::class_<Extractor>(m, "Extractor").def(py::init<>()).def_readwrite("params", &Extractor::prm)
      .def("set_model", [](Extractor& e, std::vector<float> sup, F pool, int cart, float mp, py::object mean, py::object proj) {
        Model M; M.support = sup; M.cells = pool.shape(0); if (pool.shape(1) != P * P) throw std::invalid_argument("pool must be cells x 256"); M.cart_cells = cart; M.pool.assign(pool.data(), pool.data() + pool.size()); M.mag_power = mp;
        if (!proj.is_none()) { F w = proj.cast<F>(), u = mean.cast<F>(); if (w.shape(1) != M.raw_dim() || u.size() != M.raw_dim()) throw std::invalid_argument("projection does not match pooling layout"); M.out_dim = w.shape(0); M.proj.assign(w.data(), w.data() + w.size()); M.mean.assign(u.data(), u.data() + u.size()); }
        M.index_pool(); e.mdl = M; })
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
  m.def("match", [](py::array_t<int16_t, py::array::c_style> a, py::object ka, py::array_t<int16_t, py::array::c_style> b, py::object kb, double n2, int th) {
    int D = a.shape(1); if (D % 32 || b.shape(1) != D) throw std::invalid_argument("dims must match and be a multiple of 32");
    std::vector<int> A, B, x, y; std::vector<float> r; const int *pa = nullptr, *pb = nullptr; if (!ka.is_none()) { A = ka.cast<std::vector<int>>(); B = kb.cast<std::vector<int>>(); pa = A.data(); pb = B.data(); }
    match(a.data(), pa, a.shape(0), b.data(), pb, b.shape(0), D, n2, th, x, y, r);
    return py::make_tuple(py::array_t<int>(x.size(), x.data()), py::array_t<int>(y.size(), y.data()), py::array_t<float>(r.size(), r.data())); },
    py::arg("a"), py::arg("kind_a"), py::arg("b"), py::arg("kind_b"), py::arg("norm2"), py::arg("threads") = 1);
}
