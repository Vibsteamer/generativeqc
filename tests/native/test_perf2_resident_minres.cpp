// Shared resident MINRES controller against SciPy 1.18.1 `scipy.sparse.linalg.minres`.
//
// The matrices are exact-arithmetic formulas rebuilt identically by the generator
// below; expected solutions, stop codes and iteration counts came from
//   minres(A, b, M=diag(m), rtol=..., maxiter=..., show=True, callback=count)
// and are insensitive to reduction order (a sequential-dot emulation of the same
// SciPy code reproduces every stop code and iteration count). Generator, in Python:
//   spd:        A[i,i] = 4 + i/4, A[i,i+-1] = -1, A[i,i+-3] = 0.5, b[i] = 1 + (i%3)/2,
//               m[i] = 1/A[i,i], n = 12
//   indefinite: A[i,i] = 3 + i/8 (even i) or -(2 + i/8) (odd i), A[i,i+-1] = 0.25,
//               A[i,i+-2] = -0.125, b[i] = ((5i)%7 - 3)/4, m[i] = 1/|A[i,i]|, n = 12
//   lowrank:    A = diag(0.5 + (i%5)/4) + U U^T, U[i,j] = (((i+1)(j+2))%7 - 3)/8 (16x4),
//               b[i] = (i%4) - 1.5, m[i] = 1/max(|d[i]|, 1e-2)
//   cphf_like:  A = diag(d) + U U^T - V V^T, d[i] = 1/16 + ((7i)%48)/16,
//               U[i,j] = (((i+3)(j+1))%11 - 5)/32 (48x6), V[i,j] = (((i+1)(j+5))%13 - 6)/64
//               (48x3), b[i] = ((3i)%5 - 2)/8, m[i] = 1/max(|d[i] + ((i%3) - 1)/8|, 1e-2)
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

#include "response/resident_minres.hpp"

namespace {

using generativeqc::response::kMinresRhsSlot;
using generativeqc::response::kMinresSolutionSlot;
using generativeqc::response::kMinresVectorSlots;
using generativeqc::response::minres_true_residual;
using generativeqc::response::MinresBreakdown;
using generativeqc::response::MinresOptions;
using generativeqc::response::MinresResult;
using generativeqc::response::MinresStop;
using generativeqc::response::solve_minres_resident;

int failures = 0;

void check(bool condition, const char* what) {
  if (!condition) {
    std::fprintf(stderr, "FAILED: %s\n", what);
    ++failures;
  }
}

struct Problem {
  std::size_t n = 0;
  std::vector<double> a;  // row-major
  std::vector<double> b;
  std::vector<double> m;  // diagonal preconditioner (SciPy M)
};

// Host dense backend with elementwise semantics equal to numpy's (no FMA).
struct DenseBackend {
  const Problem& p;
  std::vector<std::vector<double>> slots;
  std::size_t applies = 0;
  std::size_t poison_apply = std::numeric_limits<std::size_t>::max();
  std::size_t touched = 0;

  explicit DenseBackend(const Problem& problem)
      : p(problem), slots(kMinresVectorSlots, std::vector<double>(problem.n, 0.0)) {
    slots[kMinresRhsSlot] = problem.b;
  }
  std::vector<double>& at(std::size_t slot) {
    if (slot >= slots.size()) throw std::out_of_range("slot");
    touched = std::max(touched, slot + 1);
    return slots[slot];
  }
  [[nodiscard]] std::size_t dimension() const { return p.n; }
  void zero(std::size_t s) { std::fill(at(s).begin(), at(s).end(), 0.0); }
  void copy(std::size_t d, std::size_t s) { at(d) = at(s); }
  void scale(std::size_t s, double alpha) {
    for (double& v : at(s)) v = alpha * v;
  }
  void axpy(std::size_t d, double alpha, std::size_t s) {
    auto& y = at(d);
    const auto& x = at(s);
    for (std::size_t i = 0; i < p.n; ++i) {
      const double t = alpha * x[i];
      y[i] = y[i] + t;
    }
  }
  double dot(std::size_t l, std::size_t r) {
    const auto& x = at(l);
    const auto& y = at(r);
    double sum = 0.0;
    for (std::size_t i = 0; i < p.n; ++i) {
      const double t = x[i] * y[i];
      sum = sum + t;
    }
    return sum;
  }
  double norm(std::size_t s) { return std::sqrt(dot(s, s)); }
  void apply(std::size_t d, std::size_t s) {
    if (d == s) throw std::logic_error("apply must not alias");
    auto& y = at(d);
    const auto& x = at(s);
    for (std::size_t i = 0; i < p.n; ++i) {
      double sum = 0.0;
      for (std::size_t j = 0; j < p.n; ++j) {
        const double t = p.a[i * p.n + j] * x[j];
        sum = sum + t;
      }
      y[i] = sum;
    }
    if (applies++ == poison_apply) y[p.n / 2] = std::numeric_limits<double>::quiet_NaN();
  }
  void precondition(std::size_t d, std::size_t s) {
    auto& y = at(d);
    const auto& x = at(s);
    for (std::size_t i = 0; i < p.n; ++i) y[i] = x[i] * p.m[i];
  }
};

Problem spd() {
  Problem p;
  p.n = 12;
  p.a.assign(p.n * p.n, 0.0);
  for (std::size_t i = 0; i < p.n; ++i) {
    p.a[i * p.n + i] = 4.0 + static_cast<double>(i) / 4.0;
    for (auto [off, val] : {std::pair<std::size_t, double>{1, -1.0}, {3, 0.5}}) {
      if (i + off < p.n) p.a[i * p.n + i + off] = p.a[(i + off) * p.n + i] = val;
    }
    p.b.push_back(1.0 + static_cast<double>(i % 3) / 2.0);
  }
  for (std::size_t i = 0; i < p.n; ++i) p.m.push_back(1.0 / p.a[i * p.n + i]);
  return p;
}

Problem indefinite() {
  Problem p;
  p.n = 12;
  p.a.assign(p.n * p.n, 0.0);
  for (std::size_t i = 0; i < p.n; ++i) {
    const double di = static_cast<double>(i) / 8.0;
    p.a[i * p.n + i] = i % 2 == 0 ? 3.0 + di : -(2.0 + di);
    if (i + 1 < p.n) p.a[i * p.n + i + 1] = p.a[(i + 1) * p.n + i] = 0.25;
    if (i + 2 < p.n) p.a[i * p.n + i + 2] = p.a[(i + 2) * p.n + i] = -0.125;
    p.b.push_back(static_cast<double>(static_cast<int>((i * 5) % 7) - 3) / 4.0);
  }
  for (std::size_t i = 0; i < p.n; ++i) p.m.push_back(1.0 / std::fabs(p.a[i * p.n + i]));
  return p;
}

// a = diag(d) + U U^T - V V^T, accumulated in numpy's matmul order for k <= 6.
Problem lowrank_plus(std::size_t n, const std::vector<double>& d, const std::vector<double>& u,
                     std::size_t ku, const std::vector<double>& v, std::size_t kv) {
  Problem p;
  p.n = n;
  p.a.assign(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      double uu = 0.0;
      for (std::size_t k = 0; k < ku; ++k) uu += u[i * ku + k] * u[j * ku + k];
      double vv = 0.0;
      for (std::size_t k = 0; k < kv; ++k) vv += v[i * kv + k] * v[j * kv + k];
      const double diag = i == j ? d[i] : 0.0;
      p.a[i * n + j] = kv ? (diag + uu) - vv : diag + uu;
    }
  }
  return p;
}

Problem lowrank() {
  const std::size_t n = 16, k = 4;
  std::vector<double> d, u;
  for (std::size_t i = 0; i < n; ++i) {
    d.push_back(0.5 + static_cast<double>(i % 5) / 4.0);
    for (std::size_t j = 0; j < k; ++j)
      u.push_back(static_cast<double>(static_cast<int>(((i + 1) * (j + 2)) % 7) - 3) / 8.0);
  }
  Problem p = lowrank_plus(n, d, u, k, {}, 0);
  for (std::size_t i = 0; i < n; ++i) {
    p.b.push_back(static_cast<double>(i % 4) - 1.5);
    p.m.push_back(1.0 / std::max(std::fabs(d[i]), 1e-2));
  }
  return p;
}

Problem cphf_like() {
  const std::size_t n = 48;
  std::vector<double> d, u, v;
  for (std::size_t i = 0; i < n; ++i) {
    d.push_back(0.0625 + static_cast<double>((i * 7) % 48) / 16.0);
    for (std::size_t j = 0; j < 6; ++j)
      u.push_back(static_cast<double>(static_cast<int>(((i + 3) * (j + 1)) % 11) - 5) / 32.0);
    for (std::size_t j = 0; j < 3; ++j)
      v.push_back(static_cast<double>(static_cast<int>(((i + 1) * (j + 5)) % 13) - 6) / 64.0);
  }
  Problem p = lowrank_plus(n, d, u, 6, v, 3);
  for (std::size_t i = 0; i < n; ++i) {
    p.b.push_back(static_cast<double>(static_cast<int>((i * 3) % 5) - 2) / 8.0);
    const double shifted = d[i] + static_cast<double>(static_cast<int>(i % 3) - 1) / 8.0;
    p.m.push_back(1.0 / std::max(std::fabs(shifted), 1e-2));
  }
  return p;
}

constexpr double k_spd_x[] = {0.33852760583306046, 0.5292090925836275, 0.5944446859987279, 0.35019733850277135, 0.36766729670274256, 0.4088106881842449, 0.25882164379355277, 0.31213399376297807, 0.36602096905929027, 0.24465394366259344, 0.2924770007286952, 0.31251355795541474};
constexpr double k_indefinite_x[] = {-0.22690269142146743, -0.27670647583717123, 0.0009224542104376906, 0.25204961480985105, 0.201572778838207, -0.10724573945270943, -0.06727689602635707, 0.268702679320747, 0.10303422010715632, -0.0014012367628724852, -0.10102517542889092, -0.229653670892404};
constexpr double k_lowrank_x[] = {-3.2269128516541072, -0.693546387604068, 0.7777660795491502, 0.9900645112374775, -0.9763289938006353, -0.7423937111539013, 0.6052797922826814, 1.3865435741729473, -1.216127832562441, -0.14815594696723342, 0.475161278093693, 2.04734201239873, -1.3711968555769507, -0.4368321246303912, 0.25769571611529796, 2.9596804185938983};
constexpr double k_cphf_like_x[] = {-2.5844567446181186, 0.10862438121243191, -0.10583624326934178, 0.16441205088302613, 0.03724812268045058, -0.14961171621071084, 0.0653066900046969, -0.8405755442465418, 0.36125153277890465, -0.02316300006152513, -0.17583878399229516, 0.11114208969081824, -0.07250647862104932, 0.09843581335013955, -0.15473848158810807, -0.29207541430215955, 0.03133515596357454, -0.05304553710993955, 0.13669575307130083, -0.021842546550482695, -0.09714572672768507, 0.4686068512832374, -0.0679107155156386, 0.2001344176462093, 0.00999580894889345, -0.12549844376713332, 0.0768709049786553, -0.07714310675474688, 0.9451914817204214, 0.013023982402221424, -0.2584893332991615, 0.0595062205365183, -0.06687433811710247, 0.13130081068889546, -0.01018853288726379, -0.6385642233853696, 0.1745545404407929, -0.05416576344953558, 0.10739564184717418, 0.018961083677923183, -0.09573153121864664, 0.022661520213781098, -0.3620169759786884, 0.2651333058204941, 0.055750088782978664, -0.16286220026472698, 0.06193328459092458, -0.04314456040167158};
constexpr double k_spd_maxiter3_x[] = {0.3367551838025752, 0.5228921641167925, 0.5919185229288457, 0.3480078502334709, 0.36859101515873915, 0.4153634449512757, 0.2636174781455508, 0.31378057066225484, 0.3643276832293315, 0.2457475477218011, 0.2944500308257667, 0.30946640556532046};

double max_relative_error(const std::vector<double>& got, const double* want, std::size_t n) {
  double scale = 0.0, err = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    scale = std::max(scale, std::fabs(want[i]));
    err = std::max(err, std::fabs(got[i] - want[i]));
  }
  return err / std::max(scale, 1e-300);
}

bool near(double got, double want, double rel) {
  return std::fabs(got - want) <= rel * std::max(std::fabs(want), 1e-300);
}

struct Expected {
  const char* name;
  Problem problem;
  double rtol;
  int maxiter;
  MinresStop stop;
  int iterations;
  int info;
  const double* x;
  double anorm;  // SciPy show=True prints five significant digits
  double acond;
};

void run_expected(const Expected& e) {
  DenseBackend backend(e.problem);
  const MinresResult r = solve_minres_resident(backend, MinresOptions{e.rtol, e.maxiter});
  std::fprintf(stdout, "%s: istop=%d itn=%d info=%d anorm=%.6g acond=%.6g rnorm=%.3e\n", e.name,
               static_cast<int>(r.stop), r.iterations, r.info, r.anorm, r.acond, r.rnorm);
  check(r.ok(), e.name);
  check(r.stop == e.stop, "stop code matches SciPy");
  check(r.iterations == e.iterations, "iteration count matches SciPy");
  check(r.info == e.info, "info matches SciPy");
  check(max_relative_error(backend.slots[kMinresSolutionSlot], e.x, e.problem.n) <= 1e-12,
        "solution matches SciPy to 1e-12");
  check(near(r.anorm, e.anorm, 2e-4) && near(r.acond, e.acond, 2e-4), "Anorm/Acond match SciPy");
  check(backend.slots[kMinresRhsSlot] == e.problem.b, "RHS slot is preserved");
  check(backend.touched <= kMinresVectorSlots, "solve stays inside the slot inventory");
  if (e.stop == MinresStop::residual) {
    double bnorm = 0.0;
    for (double v : e.problem.b) bnorm += v * v;
    const double residual = minres_true_residual(backend, 2);
    check(residual <= 1e-9 * std::max(1.0, std::sqrt(bnorm)), "true residual acceptance");
  }
}

void test_scipy_parity() {
  run_expected({"spd", spd(), 1e-12, 200, MinresStop::residual, 12, 0, k_spd_x, 4.2904, 1.4819});
  run_expected({"indefinite", indefinite(), 1e-12, 200, MinresStop::residual, 12, 0,
                k_indefinite_x, 3.6435, 1.0657});
  run_expected({"lowrank", lowrank(), 1e-12, 200, MinresStop::residual, 4, 0, k_lowrank_x,
                6.5966, 2.2669});
  run_expected({"cphf_like", cphf_like(), 1e-10, 200, MinresStop::residual, 14, 0,
                k_cphf_like_x, 5.5948, 1.9091});
  run_expected({"spd_maxiter3", spd(), 1e-12, 3, MinresStop::iteration_limit, 3, 3,
                k_spd_maxiter3_x, 2.8987, 1.404});
}

void test_early_exits() {
  Problem zero = spd();
  std::fill(zero.b.begin(), zero.b.end(), 0.0);
  {
    DenseBackend backend(zero);
    backend.slots[kMinresSolutionSlot].assign(zero.n, 7.0);
    const MinresResult r = solve_minres_resident(backend, MinresOptions{1e-12, 200});
    check(r.ok() && r.stop == MinresStop::zero_rhs && r.iterations == 0 && r.info == 0,
          "zero RHS exits before iterating");
    check(backend.slots[kMinresSolutionSlot] == std::vector<double>(zero.n, 0.0),
          "zero RHS returns x = 0");
    check(backend.applies == 0, "zero RHS applies no operator");
  }
  // b is an eigenvector of M A: SciPy stops with istop = -1 after one step.
  Problem eye = spd();
  std::fill(eye.a.begin(), eye.a.end(), 0.0);
  for (std::size_t i = 0; i < eye.n; ++i) eye.a[i * eye.n + i] = 2.5;
  std::fill(eye.m.begin(), eye.m.end(), 1.0);
  DenseBackend backend(eye);
  const MinresResult r = solve_minres_resident(backend, MinresOptions{1e-12, 200});
  check(r.ok() && r.stop == MinresStop::first_lanczos_vector_exact && r.iterations == 1 &&
            r.info == 0,
        "scaled identity stops with istop = -1");
  std::vector<double> want(eye.n);
  for (std::size_t i = 0; i < eye.n; ++i) want[i] = eye.b[i] / 2.5;
  check(max_relative_error(backend.slots[kMinresSolutionSlot], want.data(), eye.n) <= 1e-15,
        "scaled identity solution");
}

void test_breakdowns() {
  Problem bad = spd();
  std::fill(bad.m.begin(), bad.m.end(), -1.0);
  {
    DenseBackend backend(bad);
    const MinresResult r = solve_minres_resident(backend, MinresOptions{1e-12, 200});
    check(r.breakdown == MinresBreakdown::indefinite_preconditioner && r.iterations == 0,
          "negative preconditioner is indefinite before the first step");
  }
  // SciPy raises 'non-symmetric matrix' inside its first iteration for this M.
  Problem mixed = spd();
  for (std::size_t i = 0; i < mixed.n; ++i) mixed.m[i] = i % 4 ? 1.0 : -0.25;
  {
    DenseBackend backend(mixed);
    const MinresResult r = solve_minres_resident(backend, MinresOptions{1e-12, 200});
    check(r.breakdown == MinresBreakdown::non_symmetric_operator && r.iterations == 1,
          "mixed-sign preconditioner breaks down in the recurrence");
  }
  // A non-finite operator image fails at that step instead of iterating to maxiter.
  for (std::size_t poison : {std::size_t{0}, std::size_t{4}}) {
    Problem p = cphf_like();
    DenseBackend backend(p);
    backend.poison_apply = poison;
    const MinresResult r = solve_minres_resident(backend, MinresOptions{1e-10, 200});
    check(r.breakdown == MinresBreakdown::non_finite_scalar &&
              r.iterations == static_cast<int>(poison) + 1,
          "non-finite Krylov scalar fails immediately");
    check(backend.applies == poison + 1, "no operator action after the breakdown");
  }
  {
    Problem p = spd();
    DenseBackend backend(p);
    bool rejected = false;
    try {
      (void)solve_minres_resident(backend, MinresOptions{1e-12, 0});
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    check(rejected, "maxiter must be positive");
    rejected = false;
    try {
      (void)solve_minres_resident(backend,
                                  MinresOptions{std::numeric_limits<double>::quiet_NaN(), 5});
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    check(rejected, "rtol must be finite");
  }
}

}  // namespace

int main() {
  test_scipy_parity();
  test_early_exits();
  test_breakdowns();
  if (failures) {
    std::fprintf(stderr, "%d resident MINRES check(s) failed\n", failures);
    return 1;
  }
  std::fprintf(stdout, "resident MINRES: all checks passed\n");
  return 0;
}
