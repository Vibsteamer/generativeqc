#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <vector>

#include "tensor/cpu_linalg.hpp"

namespace generativeqc::cc {

/** Zero-iteration multireference amplitude diagnostics computed from converged T1/T2.
 *
 * - t1_diagnostic: Lee & Taylor (1989) ||T1||_F / sqrt(N_active_elec).
 *   For closed-shell RHF spatial T1 (o x v), ||T1_spinorb||_F = sqrt(2) * ||T1_spatial||_F
 *   and N_active_elec = 2 * o, so T1 = ||T1_spatial||_F / sqrt(o).
 *   For unrestricted UHF (t1a: oa x va, t1b: ob x vb), T1 = sqrt((||t1a||_F^2 + ||t1b||_F^2) / (oa + ob)).
 * - d1_diagnostic: Janssen & Nielsen (1998) / Leininger et al. (2000) largest singular value
 *   sigma_max(T1) = sqrt(lambda_max(T1 T1^T)) (for UHF, max(sigma_max(t1a), sigma_max(t1b))).
 * - max_abs_t1, max_abs_t2: infinity norms of singles and doubles amplitudes.
 */
struct AmplitudeDiagnostics {
  double t1_diagnostic{};
  double d1_diagnostic{};
  double max_abs_t1{};
  double max_abs_t2{};
};

namespace detail {

inline double largest_singular_value_rows(std::size_t rows, std::size_t cols,
                                          std::span<const double> matrix) {
  if (!rows || !cols || matrix.size() != rows * cols) return 0.0;
  std::vector<double> gram(rows * rows, 0.0);
  for (std::size_t i = 0; i < rows; ++i) {
    const double* row_i = matrix.data() + i * cols;
    for (std::size_t j = i; j < rows; ++j) {
      const double* row_j = matrix.data() + j * cols;
      double sum = 0.0;
      for (std::size_t k = 0; k < cols; ++k) sum += row_i[k] * row_j[k];
      gram[i * rows + j] = sum;
      gram[j * rows + i] = sum;
    }
  }
  const auto eig = tensor::cpu_symmetric_eigen(std::move(gram), rows);
  double max_eig = 0.0;
  for (double val : eig.values) max_eig = std::max(max_eig, val);
  return std::sqrt(std::max(0.0, max_eig));
}

inline double vector_max_abs(std::span<const double> values) {
  double m = 0.0;
  for (double v : values) m = std::max(m, std::abs(v));
  return m;
}

inline double vector_sum_sq(std::span<const double> values) {
  double s = 0.0;
  for (double v : values) s += v * v;
  return s;
}

}  // namespace detail

inline AmplitudeDiagnostics compute_rhf_amplitude_diagnostics(
    std::size_t nocc_active, std::size_t nvir, std::span<const double> t1,
    std::span<const double> t2) {
  AmplitudeDiagnostics out;
  if (nocc_active && nvir && t1.size() == nocc_active * nvir) {
    out.t1_diagnostic = std::sqrt(detail::vector_sum_sq(t1) / static_cast<double>(nocc_active));
    out.d1_diagnostic = detail::largest_singular_value_rows(nocc_active, nvir, t1);
    out.max_abs_t1 = detail::vector_max_abs(t1);
  }
  out.max_abs_t2 = detail::vector_max_abs(t2);
  return out;
}

inline AmplitudeDiagnostics compute_uhf_t1_diagnostics(
    std::size_t oa, std::size_t ob, std::size_t va, std::size_t vb,
    std::span<const double> t1a, std::span<const double> t1b, double max_abs_t2 = 0.0) {
  AmplitudeDiagnostics out;
  const std::size_t n_elec = oa + ob;
  double sum_sq = 0.0;
  double max_t1 = 0.0;
  double d1 = 0.0;
  if (oa && va && t1a.size() == oa * va) {
    sum_sq += detail::vector_sum_sq(t1a);
    max_t1 = std::max(max_t1, detail::vector_max_abs(t1a));
    d1 = std::max(d1, detail::largest_singular_value_rows(oa, va, t1a));
  }
  if (ob && vb && t1b.size() == ob * vb) {
    sum_sq += detail::vector_sum_sq(t1b);
    max_t1 = std::max(max_t1, detail::vector_max_abs(t1b));
    d1 = std::max(d1, detail::largest_singular_value_rows(ob, vb, t1b));
  }
  out.t1_diagnostic = n_elec ? std::sqrt(sum_sq / static_cast<double>(n_elec)) : 0.0;
  out.d1_diagnostic = d1;
  out.max_abs_t1 = max_t1;
  out.max_abs_t2 = max_abs_t2;
  return out;
}

inline AmplitudeDiagnostics compute_uhf_amplitude_diagnostics(
    std::size_t oa, std::size_t ob, std::size_t va, std::size_t vb,
    std::span<const double> t1a, std::span<const double> t1b,
    std::span<const double> t2aa, std::span<const double> t2ab,
    std::span<const double> t2bb) {
  const double max_t2 = std::max({detail::vector_max_abs(t2aa),
                                  detail::vector_max_abs(t2ab),
                                  detail::vector_max_abs(t2bb)});
  return compute_uhf_t1_diagnostics(oa, ob, va, vb, t1a, t1b, max_t2);
}

}  // namespace generativeqc::cc
