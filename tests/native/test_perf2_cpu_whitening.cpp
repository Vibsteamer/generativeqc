#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "integrals/s_integrals.hpp"
#include "scf/density_fitting_whitening.hpp"
#include "tensor/cpu/lp64_provider.hpp"
#include "tensor/cpu_linalg.hpp"

namespace {
namespace cpu = generativeqc::tensor::cpu;
namespace scf = generativeqc::scf;
using generativeqc::integrals::DensityFittingIntegralData;

constexpr double kCutoff = 1e-10;
constexpr double kLargest = 1e3;
constexpr int kOuterThreads = 8;

enum class Fault { none, workspace, info, nonfinite_value, unordered, nonfinite_vector };
Fault fault = Fault::none;
int solves = 0;
int thread_count = kOuterThreads;
bool sequential_solves = true;

void require(bool value, const char* detail) {
  if (!value) {
    std::fprintf(stderr, "%s\n", detail);
    std::exit(1);
  }
}

int set_threads(int n) {
  const int previous = thread_count;
  thread_count = n;
  return previous;
}

// Admission preflight exercises only 1x1 column-major problems with these entries.
std::int32_t potrf(std::int32_t, char, std::int32_t, double* a, std::int32_t) {
  a[0] = std::sqrt(a[0]);
  return 0;
}
std::int32_t pocon(std::int32_t, char, std::int32_t, const double*, std::int32_t, double,
                   double* reciprocal_condition, double*, std::int32_t*) {
  *reciprocal_condition = 1.0;
  return 0;
}
void trsm(int, int, int, int, int, std::int32_t, std::int32_t, double, const double* factor,
          std::int32_t, double* rhs, std::int32_t) {
  rhs[0] /= factor[0];
}
void gemm(int, int, int, std::int32_t, std::int32_t, std::int32_t, double alpha, const double* a,
          std::int32_t, const double* b, std::int32_t, double, double* c, std::int32_t) {
  c[0] = alpha * a[0] * b[0];
}

// A conforming dsyevd built on the scalar Jacobi solver. Row-major eigenvalues are scaled by
// 1 + 2^-40 so an accepted LAPACK result is distinguishable from the Jacobi fallback.
std::int32_t syevd(std::int32_t layout, char vectors, char triangle, std::int32_t n, double* a,
                   std::int32_t lda, double* w, double* work, std::int32_t lwork,
                   std::int32_t* iwork, std::int32_t liwork) {
  const bool row_major = layout == 101;
  if ((!row_major && layout != 102) || vectors != 'V' || triangle != 'L' || n < 1 || lda != n)
    return -1;
  const std::int32_t required_work = 1 + 6 * n + 2 * n * n;
  const std::int32_t required_integer_work = 3 + 5 * n;
  if (lwork == -1 || liwork == -1) {
    if (row_major && fault == Fault::workspace) return -9;
    work[0] = required_work;
    iwork[0] = required_integer_work;
    return 0;
  }
  if (lwork < required_work || liwork < required_integer_work) return -9;
  const auto order = static_cast<std::size_t>(n);
  std::vector<double> full(order * order);
  double scale = 0.0;
  for (std::size_t i = 0; i < order; ++i)
    for (std::size_t j = 0; j <= i; ++j) {
      full[i * order + j] = full[j * order + i] = row_major ? a[i * order + j] : a[i + j * order];
      scale = std::max(scale, std::abs(full[i * order + j]));
    }
  const generativeqc::tensor::CpuLinalgPlan scalar{
      generativeqc::tensor::CpuLinalgProvider::scalar,
      generativeqc::tensor::CpuLinalgThreadOwnership::task_parallel, 1};
  const double tolerance = 2.0 * std::numeric_limits<double>::epsilon() * scale / order;
  const auto eig =
      generativeqc::tensor::cpu_symmetric_eigen(std::move(full), order, scalar, tolerance);
  for (std::size_t i = 0; i < order; ++i)
    for (std::size_t k = 0; k < order; ++k)
      (row_major ? a[i * order + k] : a[i + k * order]) = eig.vectors[i * order + k];
  for (std::size_t k = 0; k < order; ++k) w[k] = eig.values[k] * (row_major ? 1.0 + 0x1p-40 : 1.0);
  if (!row_major) return 0;
  ++solves;
  sequential_solves = sequential_solves && thread_count == 1;
  switch (fault) {
    case Fault::info:
      return 2;
    case Fault::nonfinite_value:
      w[order / 2] = std::numeric_limits<double>::quiet_NaN();
      break;
    case Fault::unordered:
      std::swap(w[0], w[order - 1]);
      break;
    case Fault::nonfinite_vector:
      a[order] = std::numeric_limits<double>::infinity();
      break;
    default:
      break;
  }
  return 0;
}

// Metric with orthonormal DCT-II modes and eigenvalues geometric from kLargest to `smallest`.
DensityFittingIntegralData synthetic(std::size_t nbf, std::size_t naux, double smallest) {
  const double pi = std::acos(-1.0);
  DensityFittingIntegralData raw;
  raw.nbf = nbf;
  raw.naux = naux;
  raw.metric.assign(naux * naux, 0.0);
  for (std::size_t mode = 0; mode < naux; ++mode) {
    const double fraction = static_cast<double>(mode) / static_cast<double>(naux - 1);
    const double eig = kLargest * std::pow(smallest / kLargest, fraction);
    const double scale = std::sqrt((mode == 0 ? 1.0 : 2.0) / static_cast<double>(naux));
    for (std::size_t i = 0; i < naux; ++i)
      for (std::size_t j = 0; j < naux; ++j)
        raw.metric[i * naux + j] += eig * scale * scale *
                                    std::cos(pi * (static_cast<double>(i) + 0.5) * mode / naux) *
                                    std::cos(pi * (static_cast<double>(j) + 0.5) * mode / naux);
  }
  raw.three_center.resize(nbf * nbf * naux);
  for (std::size_t index = 0; index < raw.three_center.size(); ++index)
    raw.three_center[index] = std::sin(1.0 + 0.37 * static_cast<double>(index));
  return raw;
}

bool same(const scf::DensityFittingThreeCenter& left, const scf::DensityFittingThreeCenter& right) {
  return left.nbf == right.nbf && left.naux == right.naux &&
         left.effective_rank == right.effective_rank && left.values == right.values &&
         left.auxiliary_major_values == right.auxiliary_major_values;
}

double max_difference(const std::vector<double>& left, const std::vector<double>& right) {
  double result = 0.0;
  for (std::size_t i = 0; i < left.size(); ++i)
    result = std::max(result, std::abs(left[i] - right[i]));
  return result;
}

double frobenius(const std::vector<double>& matrix) {
  double sum = 0.0;
  for (const double value : matrix) sum += value * value;
  return std::sqrt(sum);
}

void check_layouts(const scf::DensityFittingThreeCenter& fitted) {
  if (fitted.auxiliary_major_values.empty()) return;
  const auto pairs = fitted.nbf * fitted.nbf;
  for (std::size_t pair = 0; pair < pairs; ++pair)
    for (std::size_t q = 0; q < fitted.naux; ++q)
      require(
          fitted.auxiliary_major_values[q * pairs + pair] == fitted.values[pair * fitted.naux + q],
          "exchange layout differs from the canonical panel");
}

void check_parity_and_faults(const cpu::CpuLinearAlgebraBackend& backend) {
  constexpr std::size_t naux = 12;
  for (const std::size_t nbf : {2U, 16U}) {
    const auto raw = synthetic(nbf, naux, 1e-5);
    bool jacobi_valid = false;
    const auto jacobi = scf::prepare_cpu_df_scf_three_center(raw, kCutoff, &jacobi_valid, nullptr);
    require(jacobi.effective_rank == naux && jacobi_valid, "synthetic metric changed branch");

    fault = Fault::none;
    solves = 0;
    sequential_solves = true;
    bool valid = false;
    const auto lapack = scf::prepare_cpu_df_scf_three_center(raw, kCutoff, &valid, &backend);
    require(solves == 1 && sequential_solves && thread_count == kOuterThreads,
            "LAPACK whitening did not run once inside a sequential provider scope");
    require(valid && lapack.effective_rank == naux, "LAPACK whitening changed the branch");
    require(lapack.values != jacobi.values, "accepted LAPACK whitening was not used");
    require(lapack.auxiliary_major_values.empty() == jacobi.auxiliary_major_values.empty(),
            "LAPACK whitening changed the exchange layout policy");
    require(max_difference(lapack.values, jacobi.values) <= 1e-10,
            "LAPACK whitening differs from the Jacobi path");
    check_layouts(lapack);
    require(same(scf::prepare_cpu_df_scf_three_center(raw, kCutoff, nullptr, &backend), lapack),
            "LAPACK whitening is not repeatable");

    for (const Fault injected : {Fault::workspace, Fault::info, Fault::nonfinite_value,
                                 Fault::unordered, Fault::nonfinite_vector}) {
      fault = injected;
      bool fallback_valid = !jacobi_valid;
      const auto fallback =
          scf::prepare_cpu_df_scf_three_center(raw, kCutoff, &fallback_valid, &backend);
      require(fallback_valid == jacobi_valid && same(fallback, jacobi),
              "a rejected LAPACK whitening did not restore the Jacobi path bitwise");
    }
    fault = Fault::none;
  }
}

void check_cutoff_guard_band(const cpu::CpuLinearAlgebraBackend& backend) {
  // The band is 16 n eps ||M||_F; the classification resolution is 128 eps lambda_max. A
  // smallest eigenvalue between the two keeps a valid full-rank branch yet defers to Jacobi.
  constexpr std::size_t naux = 48;
  const double threshold = kCutoff * kLargest;
  const double resolution = 128.0 * std::numeric_limits<double>::epsilon() * kLargest;
  const auto probe = synthetic(2, naux, threshold);
  const double band =
      16.0 * naux * std::numeric_limits<double>::epsilon() * frobenius(probe.metric);
  require(band > 2.0 * resolution, "guard-band test lost its margin");
  for (const auto& [offset, deferred] :
       {std::pair{0.5 * (resolution + band), true}, std::pair{10.0 * band, false}}) {
    const auto raw = synthetic(2, naux, threshold + offset);
    bool jacobi_valid = false;
    const auto jacobi = scf::prepare_cpu_df_scf_three_center(raw, kCutoff, &jacobi_valid, nullptr);
    require(jacobi.effective_rank == naux && jacobi_valid, "guard-band metric changed branch");
    solves = 0;
    bool valid = false;
    const auto fitted = scf::prepare_cpu_df_scf_three_center(raw, kCutoff, &valid, &backend);
    require(solves == 1 && valid, "guard-band metric skipped the LAPACK solve");
    require(same(fitted, jacobi) == deferred,
            deferred ? "a spectrum inside the cutoff band did not defer to Jacobi"
                     : "a spectrum outside the cutoff band did not use LAPACK");
  }
}

void check_rank_branches_skip_lapack(const cpu::CpuLinearAlgebraBackend& backend) {
  for (const double value : {1.0000005e-10, 0.5e-10}) {
    DensityFittingIntegralData raw;
    raw.nbf = 1;
    raw.naux = 3;
    raw.metric = {1, 0, 0, 0, value, 1.5e-16, 0, 1.5e-16, value};
    raw.three_center = {2, -3, 5};
    solves = 0;
    bool jacobi_valid = false, valid = false;
    const auto jacobi = scf::prepare_cpu_df_scf_three_center(raw, kCutoff, &jacobi_valid, nullptr);
    const auto fitted = scf::prepare_cpu_df_scf_three_center(raw, kCutoff, &valid, &backend);
    require(solves == 0 && valid == jacobi_valid && same(fitted, jacobi),
            "a clipped or unresolved metric reached the full-rank LAPACK path");
  }
}
}  // namespace

int main() {
  cpu::CpuLinearAlgebraBackend backend;
  std::string error;
  require(
      cpu::prepare_internal_test_lp64_backend(potrf, pocon, syevd, trsm, gemm, set_threads, backend,
                                              error) == cpu::Lp64BackendStatus::success,
      "test LP64 backend was not admitted");
  check_parity_and_faults(backend);
  check_cutoff_guard_band(backend);
  check_rank_branches_skip_lapack(backend);
  std::puts("perf2 CPU whitening: LAPACK parity, fault fallback, and cutoff band checks passed");
  return 0;
}
