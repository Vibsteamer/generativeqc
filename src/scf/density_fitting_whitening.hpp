#ifndef GENERATIVEQC_SCF_DENSITY_FITTING_WHITENING_HPP
#define GENERATIVEQC_SCF_DENSITY_FITTING_WHITENING_HPP

#include "integrals/s_integrals.hpp"
#include "scf/density_fitting.hpp"

namespace generativeqc::tensor::cpu {
class CpuLinearAlgebraBackend;
}  // namespace generativeqc::tensor::cpu

namespace generativeqc::scf {

/**
 * `prepare_cpu_df_scf_three_center` with an explicit full-rank whitening eigensolver; the
 * production overload passes the runtime LP64 backend when one is available. A null backend,
 * a failed or nonfinite LAPACK result, or a smallest eigenvalue within the backward-error band
 * of the cutoff selects the tight scalar Jacobi path, disclosed as a `cpu_df_whitening_jacobi`
 * region.
 */
[[nodiscard]] DensityFittingThreeCenter prepare_cpu_df_scf_three_center(
    const integrals::DensityFittingIntegralData& raw, double relative_threshold,
    bool* metric_response_valid, const tensor::cpu::CpuLinearAlgebraBackend* whitening_backend);

}  // namespace generativeqc::scf

#endif  // GENERATIVEQC_SCF_DENSITY_FITTING_WHITENING_HPP
