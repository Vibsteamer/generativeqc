#ifndef GENERATIVEQC_SCF_ONE_ELECTRON_OPERATOR_HPP
#define GENERATIVEQC_SCF_ONE_ELECTRON_OPERATOR_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "generativeqc/generativeqc.hpp"
#include "generativeqc/ucc_fitting.h"

namespace generativeqc::scf {

/** Caller-owned spin-independent operator V added to the core Hamiltonian.
 * matrix is an exactly symmetric row-major public-AO copy in Hartree. The
 * gradient callback and its user pointer are borrowed for one native call. */
struct OneElectronOperator {
  std::size_t nbf{};
  std::vector<double> matrix;
  std::array<std::uint8_t, 32> identity{};
  generativeqc_one_electron_operator_gradient_v1 gradient{};
  void* user{};
};

/** Check the C descriptor against the orbital AO count without allocating.
 * ABI differences throw Error(ABI_MISMATCH); other defects throw
 * std::invalid_argument. */
inline void validate_one_electron_operator(const generativeqc_one_electron_operator_v1& source,
                                           std::size_t nbf, bool forces) {
  if (source.struct_size < sizeof(source) || source.abi_version != GENERATIVEQC_ABI_VERSION)
    throw generativeqc::Error(GENERATIVEQC_STATUS_ABI_MISMATCH,
                              "one-electron operator descriptor has another ABI");
  if (source.flags) throw std::invalid_argument("one-electron operator flags are reserved");
  if (!source.matrix || !nbf || nbf > SIZE_MAX / nbf || source.matrix_count != nbf * nbf)
    throw std::invalid_argument("one-electron operator differs from the orbital AO dimensions");
  if (forces && !source.gradient)
    throw std::invalid_argument("one-electron operator forces require its gradient callback");
  const std::span<const double> v(source.matrix, source.matrix_count);
  double scale = 1.0;
  for (const double x : v) {
    if (!std::isfinite(x)) throw std::invalid_argument("one-electron operator must be finite");
    scale = std::max(scale, std::abs(x));
  }
  double asymmetry = 0.0;
  for (std::size_t i = 0; i < nbf; ++i)
    for (std::size_t j = 0; j < i; ++j)
      asymmetry = std::max(asymmetry, std::abs(v[i * nbf + j] - v[j * nbf + i]));
  if (asymmetry > 1e-12 * scale)
    throw std::invalid_argument("one-electron operator must be symmetric");
}

/** Validate and copy (V + V^T) / 2. Equal mirror elements are copied
 * unchanged, so an exactly symmetric input keeps every bit. */
inline OneElectronOperator import_one_electron_operator(
    const generativeqc_one_electron_operator_v1& source, std::size_t nbf, bool forces) {
  validate_one_electron_operator(source, nbf, forces);
  OneElectronOperator result;
  result.nbf = nbf;
  result.matrix.resize(source.matrix_count);
  const double* v = source.matrix;
  for (std::size_t i = 0; i < nbf; ++i)
    for (std::size_t j = 0; j <= i; ++j) {
      const double a = v[i * nbf + j], b = v[j * nbf + i];
      const double s = a == b ? a : 0.5 * (a + b);
      if (!std::isfinite(s)) throw std::invalid_argument("one-electron operator must be finite");
      result.matrix[i * nbf + j] = result.matrix[j * nbf + i] = s;
    }
  std::copy(std::begin(source.identity), std::end(source.identity), result.identity.begin());
  result.gradient = source.gradient;
  result.user = source.gradient_user;
  return result;
}

/** h[i] += V[i] only where V[i] != 0.0, so a zero operator (including -0.0)
 * leaves every bit of h unchanged. */
inline void add_operator_to_core_hamiltonian(std::span<double> hcore,
                                             const OneElectronOperator& op) {
  if (hcore.size() != op.matrix.size())
    throw std::invalid_argument("one-electron operator differs from the core Hamiltonian");
  for (std::size_t i = 0; i < hcore.size(); ++i)
    if (op.matrix[i] != 0.0) hcore[i] += op.matrix[i];
}

/** Invoke the caller's callback once: +d/dR sum(weights * V) per coordinate.
 * A nonzero return throws Error(INVALID_ARGUMENT) and a nonfinite derivative
 * throws Error(NUMERICAL_FAILURE). The weights are borrowed for the call. */
inline std::vector<double> contract_operator_derivative(const OneElectronOperator& op,
                                                        std::span<const double> weights,
                                                        std::size_t coordinates) {
  if (!op.gradient || weights.size() != op.matrix.size())
    throw std::invalid_argument("one-electron operator derivative requires AO weights");
  std::vector<double> derivative(coordinates, 0.0);
  const int status =
      op.gradient(op.user, weights.data(), weights.size(), derivative.data(), derivative.size());
  if (status)
    throw generativeqc::Error(
        GENERATIVEQC_STATUS_INVALID_ARGUMENT,
        "one-electron operator gradient callback returned " + std::to_string(status));
  if (!std::all_of(derivative.begin(), derivative.end(), [](double x) { return std::isfinite(x); }))
    throw generativeqc::Error(GENERATIVEQC_STATUS_NUMERICAL_FAILURE,
                              "one-electron operator gradient callback returned nonfinite values");
  return derivative;
}

/** forces[i] -= g[i] only where g[i] != 0.0, so a zero derivative keeps every
 * bit of the forces (no -0.0 to +0.0 change). */
inline void subtract_operator_derivative(std::span<double> forces, std::span<const double> g) {
  if (forces.size() != g.size())
    throw std::invalid_argument("one-electron operator derivative differs from the forces");
  for (std::size_t i = 0; i < forces.size(); ++i)
    if (g[i] != 0.0) forces[i] -= g[i];
}

}  // namespace generativeqc::scf

#endif
