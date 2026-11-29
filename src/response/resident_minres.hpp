#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace generativeqc::response {

/** Paige-Saunders MINRES termination, numbered as SciPy's `istop`. */
enum class MinresStop : int {
  first_lanczos_vector_exact = -1,  // beta2 = 0 at the first step; b is an eigenvector of M A
  zero_rhs = 0,                     // beta1 = 0 or ||b|| = 0; no iteration was taken
  residual = 1,                     // test1 <= rtol
  least_squares = 2,                // test2 <= rtol
  eps_accuracy = 3,                 // Anorm ||x|| eps >= beta1
  condition_limit = 4,              // Acond >= 0.1 / eps
  iteration_limit = 6,
};

/** Failures SciPy reports by raising, plus non-finite recurrence scalars, which
 * SciPy would iterate on until `maxiter`. Breakdown leaves the solution slot
 * unspecified. */
enum class MinresBreakdown : int {
  none = 0,
  indefinite_preconditioner,  // <b, M b> < 0 ('indefinite preconditioner')
  non_symmetric_operator,     // <r, M r> < 0 inside the recurrence ('non-symmetric matrix')
  non_finite_scalar,
};

struct MinresOptions {
  double rtol = 1e-5;
  int maxiter = 0;
};

struct MinresResult {
  MinresStop stop = MinresStop::zero_rhs;
  MinresBreakdown breakdown = MinresBreakdown::none;
  int iterations = 0;
  int info = 0;  // SciPy `info`: maxiter exactly when stop == iteration_limit
  double beta1 = 0.0;
  double bnorm = 0.0;
  double anorm = 0.0;
  double acond = 0.0;
  double rnorm = 0.0;
  double ynorm = 0.0;
  double arnorm = 0.0;

  [[nodiscard]] bool ok() const noexcept { return breakdown == MinresBreakdown::none; }
};

/** Vector slots of the resident controller. The caller uploads b into the RHS
 * slot, which the solve preserves, and reads x from the solution slot. */
inline constexpr std::size_t kMinresVectorSlots = 9;
inline constexpr std::size_t kMinresSolutionSlot = 0;
inline constexpr std::size_t kMinresRhsSlot = 1;

/** Preconditioned MINRES with x0 = 0 and no shift, ported statement by statement
 * from SciPy 1.18.1 `scipy.sparse.linalg.minres` (check=False).
 *
 * The host keeps only the recurrence scalars. Every dimension-sized vector stays in
 * backend slots, addressed by the method names of `ResidentKrylovBackend`:
 * `dimension, zero, copy, scale, axpy, dot, norm, apply, precondition`, where
 * `apply` is A and `precondition` is the symmetric positive-definite M (SciPy's
 * `M`, an approximation of A^-1). `norm` must equal sqrt(dot(x, x)), as numpy's.
 * Each iteration performs one `apply`, one `precondition` and three dependent
 * reductions. Backend failures propagate as exceptions.
 */
template <class Backend>
MinresResult solve_minres_resident(Backend& backend, const MinresOptions& options) {
  if (!(options.rtol >= 0.0) || !std::isfinite(options.rtol))
    throw std::invalid_argument("MINRES rtol must be finite and non-negative");
  if (options.maxiter < 1) throw std::invalid_argument("MINRES maxiter must be positive");
  if (backend.dimension() == 0) throw std::invalid_argument("MINRES dimension must be positive");

  constexpr double eps = std::numeric_limits<double>::epsilon();
  constexpr std::size_t x = kMinresSolutionSlot;
  constexpr std::size_t b = kMinresRhsSlot;

  std::array<bool, kMinresVectorSlots> busy{};
  busy[x] = busy[b] = true;
  const auto take = [&busy]() {
    for (std::size_t slot = 0; slot < kMinresVectorSlots; ++slot) {
      if (!busy[slot]) {
        busy[slot] = true;
        return slot;
      }
    }
    throw std::logic_error("MINRES vector-slot inventory exhausted");
  };
  const auto release = [&busy](std::size_t slot) { busy[slot] = false; };

  MinresResult result;
  const auto breakdown = [&result](MinresBreakdown kind, int itn) {
    result.breakdown = kind;
    result.iterations = itn;
    return result;
  };

  backend.zero(x);
  std::size_t r1 = take();
  backend.copy(r1, b);
  std::size_t y = take();
  backend.precondition(y, r1);
  double beta1 = backend.dot(r1, y);
  if (beta1 < 0.0) return breakdown(MinresBreakdown::indefinite_preconditioner, 0);
  if (!std::isfinite(beta1)) return breakdown(MinresBreakdown::non_finite_scalar, 0);
  if (beta1 == 0.0) return result;
  const double bnorm = backend.norm(b);
  if (!std::isfinite(bnorm)) return breakdown(MinresBreakdown::non_finite_scalar, 0);
  result.bnorm = bnorm;
  if (bnorm == 0.0) {
    backend.copy(x, b);
    return result;
  }
  beta1 = std::sqrt(beta1);
  result.beta1 = beta1;

  double oldb = 0.0;
  double beta = beta1;
  double dbar = 0.0;
  double epsln = 0.0;
  double phibar = beta1;
  double rhs1 = beta1;
  double rhs2 = 0.0;
  double tnorm2 = 0.0;
  double gmax = 0.0;
  double gmin = std::numeric_limits<double>::max();
  double cs = -1.0;
  double sn = 0.0;
  double anorm = 0.0;
  double acond = 0.0;
  double rnorm = 0.0;
  double ynorm = 0.0;
  double arnorm = 0.0;
  int istop = 0;
  int itn = 0;

  std::size_t w = take();
  backend.zero(w);
  std::size_t w2 = take();
  backend.zero(w2);
  std::size_t r2 = r1;  // SciPy aliases r2 = r1 until the first step ends.

  while (itn < options.maxiter) {
    ++itn;
    const double s = 1.0 / beta;
    const std::size_t v = y;
    backend.scale(v, s);
    y = take();
    backend.apply(y, v);
    if (itn >= 2) backend.axpy(y, -(beta / oldb), r1);
    const double alfa = backend.dot(v, y);
    if (!std::isfinite(alfa)) return breakdown(MinresBreakdown::non_finite_scalar, itn);
    backend.axpy(y, -(alfa / beta), r2);
    if (r1 != r2) release(r1);
    r1 = r2;
    r2 = y;
    y = take();
    backend.precondition(y, r2);
    oldb = beta;
    beta = backend.dot(r2, y);
    if (beta < 0.0) return breakdown(MinresBreakdown::non_symmetric_operator, itn);
    if (!std::isfinite(beta)) return breakdown(MinresBreakdown::non_finite_scalar, itn);
    beta = std::sqrt(beta);
    tnorm2 += alfa * alfa + oldb * oldb + beta * beta;
    if (itn == 1 && beta / beta1 <= 10.0 * eps) istop = -1;

    const double oldeps = epsln;
    const double delta = cs * dbar + sn * alfa;
    const double gbar = sn * dbar - cs * alfa;
    epsln = sn * beta;
    dbar = -cs * beta;
    const double root = std::sqrt(gbar * gbar + dbar * dbar);
    arnorm = phibar * root;

    const double gamma = std::max(std::sqrt(gbar * gbar + beta * beta), eps);
    cs = gbar / gamma;
    sn = beta / gamma;
    const double phi = cs * phibar;
    phibar = sn * phibar;

    const double denom = 1.0 / gamma;
    const std::size_t w1 = w2;
    w2 = w;
    w = take();
    backend.copy(w, v);
    backend.axpy(w, -oldeps, w1);
    backend.axpy(w, -delta, w2);
    backend.scale(w, denom);
    release(w1);
    release(v);
    backend.axpy(x, phi, w);

    gmax = std::max(gmax, gamma);
    gmin = std::min(gmin, gamma);
    const double z = rhs1 / gamma;
    rhs1 = rhs2 - delta * z;
    rhs2 = -epsln * z;

    anorm = std::sqrt(tnorm2);
    ynorm = backend.norm(x);
    if (!std::isfinite(ynorm) || !std::isfinite(anorm) || !std::isfinite(phi))
      return breakdown(MinresBreakdown::non_finite_scalar, itn);
    const double epsx = anorm * ynorm * eps;
    rnorm = phibar;
    const double test1 = (ynorm == 0.0 || anorm == 0.0)
                             ? std::numeric_limits<double>::infinity()
                             : rnorm / (anorm * ynorm);
    const double test2 =
        anorm == 0.0 ? std::numeric_limits<double>::infinity() : root / anorm;
    acond = gmax / gmin;

    if (istop == 0) {
      const double t1 = 1.0 + test1;
      const double t2 = 1.0 + test2;
      if (t2 <= 1.0) istop = 2;
      if (t1 <= 1.0) istop = 1;
      if (itn >= options.maxiter) istop = 6;
      if (acond >= 0.1 / eps) istop = 4;
      if (epsx >= beta1) istop = 3;
      if (test2 <= options.rtol) istop = 2;
      if (test1 <= options.rtol) istop = 1;
    }
    if (istop != 0) break;
  }

  result.stop = static_cast<MinresStop>(istop);
  result.iterations = itn;
  result.info = istop == 6 ? options.maxiter : 0;
  result.anorm = anorm;
  result.acond = acond;
  result.rnorm = rnorm;
  result.ynorm = ynorm;
  result.arnorm = arnorm;
  return result;
}

/** ||A x - b|| for the solution and RHS slots, using one spare slot. */
template <class Backend>
double minres_true_residual(Backend& backend, std::size_t spare) {
  if (spare == kMinresSolutionSlot || spare == kMinresRhsSlot || spare >= kMinresVectorSlots)
    throw std::invalid_argument("MINRES residual needs a spare work slot");
  backend.apply(spare, kMinresSolutionSlot);
  backend.axpy(spare, -1.0, kMinresRhsSlot);
  return backend.norm(spare);
}

}  // namespace generativeqc::response
