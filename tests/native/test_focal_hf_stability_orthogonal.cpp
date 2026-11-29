#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

#include "scf/reference/linalg.hpp"
#include "scf/solver/uhf_second_order.hpp"

namespace {

namespace so = generativeqc::scf::solver::uhf_second_order;
namespace ref = generativeqc::scf::reference;

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

struct BlockFixture {
  std::unique_ptr<so::Vector> hcore;
  so::Vector factor;
  so::Vector fock;
  so::Problem problem;
  so::State state;
};

BlockFixture make_rank_one_fixture(std::size_t n, bool restricted,
                                   const std::vector<std::size_t>& block_aos,
                                   const std::vector<double>& direction,
                                   double coupling_strength) {
  require(block_aos.size() == direction.size(), "block_aos and direction length mismatch");
  BlockFixture fixture;
  fixture.factor.assign(n * n, 0.0);
  fixture.fock.assign(n * n, 0.0);
  fixture.factor[0] = 1.0;
  for (std::size_t i = 1; i < n; ++i) {
    fixture.factor[i * n + i] = 0.25;
    fixture.fock[i * n + i] = i <= 6 ? 1.0 + 0.125 * static_cast<double>(i - 1) : 2.0;
  }
  for (const auto ao : block_aos) {
    fixture.fock[ao * n + ao] = 3.0;
    fixture.factor[ao * n + ao] = 0.5;
  }
  for (std::size_t i = 0; i < block_aos.size(); ++i) {
    for (std::size_t j = 0; j < block_aos.size(); ++j) {
      fixture.factor[block_aos[i] * n + block_aos[j]] +=
          coupling_strength * direction[i] * direction[j];
    }
  }

  fixture.hcore = std::make_unique<so::Vector>(fixture.fock);
  const double coulomb_scale = restricted ? 2.0 : 1.0;
  for (std::size_t k = 0; k < fixture.hcore->size(); ++k)
    (*fixture.hcore)[k] -= coulomb_scale * fixture.factor[k];
  (*fixture.hcore)[0] += 1.0;

  fixture.problem.n = n;
  fixture.problem.occupied = restricted ? std::array<std::size_t, 2>{1, 1}
                                        : std::array<std::size_t, 2>{1, 0};
  fixture.problem.restricted = restricted;
  fixture.problem.hcore = fixture.hcore.get();
  const auto factor_copy = fixture.factor;
  fixture.problem.two_electron = [factor_copy, n](const so::Vector& alpha, const so::Vector& beta) {
    double trace = 0.0;
    for (std::size_t k = 0; k < factor_copy.size(); ++k)
      trace += factor_copy[k] * (alpha[k] + beta[k]);
    const auto alpha_exchange = ref::multiply(ref::multiply(factor_copy, alpha, n), factor_copy, n);
    const auto beta_exchange = ref::multiply(ref::multiply(factor_copy, beta, n), factor_copy, n);
    so::SpinMatrices result{so::Vector(n * n, 0.0), so::Vector(n * n, 0.0)};
    for (std::size_t k = 0; k < factor_copy.size(); ++k) {
      result[0][k] = trace * factor_copy[k] - alpha_exchange[k];
      result[1][k] = trace * factor_copy[k] - beta_exchange[k];
    }
    return result;
  };
  const auto frame = ref::identity(n);
  fixture.state = so::from_coefficients(fixture.problem, {frame, frame});
  require(so::gradient_max(fixture.state) < 1e-14, "fixture is not stationary");
  for (std::size_t i = 0; i < fixture.fock.size(); ++i)
    require(std::abs(fixture.state.fock[0][i] - fixture.fock[i]) < 1e-14,
            "fixture is not an Aufbau determinant");
  return fixture;
}

double finite_difference_curvature(const BlockFixture& fixture,
                                   const std::vector<std::size_t>& block_aos,
                                   const std::vector<double>& direction) {
  const auto n = fixture.problem.n;
  const bool restricted = fixture.problem.restricted;
  const auto energy = [&](double angle) {
    so::Vector c(n, 0.0);
    c[0] = std::cos(angle);
    const double sine = std::sin(angle);
    for (std::size_t i = 0; i < block_aos.size(); ++i) c[block_aos[i]] = sine * direction[i];
    double c_h_c = 0.0;
    double c_l_c = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      if (c[i] == 0.0) continue;
      for (std::size_t j = 0; j < n; ++j) {
        if (c[j] == 0.0) continue;
        c_h_c += c[i] * (*fixture.hcore)[i * n + j] * c[j];
        c_l_c += c[i] * fixture.factor[i * n + j] * c[j];
      }
    }
    return restricted ? 2.0 * c_h_c + c_l_c * c_l_c : c_h_c;
  };
  constexpr double step = 1e-4;
  return (energy(step) + energy(-step) - 2.0 * energy(0.0)) / (step * step);
}

void verify_ritz_residual(const BlockFixture& fixture, const so::LowestMode& mode,
                          double tolerance) {
  require(std::isfinite(mode.ritz_value) && std::isfinite(mode.residual),
          "stability probe returned non-finite diagnostics");
  require(mode.ritz_converged, "stability probe did not converge");
  require(mode.residual <= tolerance, "reported residual exceeds tolerance");
  const auto image = so::hessian_action(fixture.problem, fixture.state, mode.vector);
  const double scale = fixture.problem.restricted ? 0.25 : 0.5;
  double residual_sq = 0.0;
  for (std::size_t i = 0; i < image.size(); ++i) {
    const double diff = image[i] - scale * mode.ritz_value * mode.vector[i];
    residual_sq += diff * diff;
  }
  require(std::sqrt(residual_sq) <= tolerance, "independent Ritz residual exceeds tolerance");
}

void check_orthogonal_negative_mode_above_subspace(std::size_t n, bool restricted) {
  // Construct a 5D decoupled block in the highest-index virtuals whose negative
  // eigenvector is strictly orthogonal to ALL initial dense trial vectors
  // (seeds 1..dense_guesses) as well as all lowest-diagonal unit vectors.
  const so::StabilityControls controls;
  const auto candidates = n - 1;
  require(candidates > controls.complete_space_limit,
          "test fixture must exercise incomplete Davidson search");
  const std::size_t block_dim = controls.dense_guesses + 1;
  std::vector<std::size_t> block_aos(block_dim);
  for (std::size_t i = 0; i < block_dim; ++i) block_aos[i] = n - block_dim + i;

  // Build diagonal for the fixture (independent of block direction since fock_vv = 3.0 on block).
  const auto m = restricted ? 2 * candidates : candidates;
  so::Vector diagonal(m, 0.0);
  for (std::size_t i = 0; i < candidates; ++i) {
    const std::size_t ao = i + 1;
    double value = ao <= 6 ? 1.0 + 0.125 * static_cast<double>(ao - 1) : 2.0;
    if (ao >= n - block_dim) value = 3.0;
    diagonal[i] = value;
    if (restricted) diagonal[candidates + i] = value;
  }

  // Extract the restrictions of seeds 1..dense_guesses to the 5D block and find
  // a unit vector strictly orthogonal to all of them.
  std::vector<so::Vector> projected_seeds;
  for (unsigned seed = 1; seed <= controls.dense_guesses; ++seed) {
    const auto full = so::detail::dense_trial_vector(m, candidates, diagonal, seed);
    so::Vector sub(block_dim, 0.0);
    for (std::size_t i = 0; i < block_dim; ++i) sub[i] = full[block_aos[i] - 1];
    so::detail::extend_basis(projected_seeds, std::move(sub));
  }
  require(projected_seeds.size() == controls.dense_guesses,
          "initial dense seeds should be linearly independent on the 5D block");

  std::vector<double> direction;
  for (std::size_t probe = 0; probe < block_dim; ++probe) {
    so::Vector candidate(block_dim, 0.0);
    candidate[probe] = 1.0;
    for (int pass = 0; pass < 2; ++pass)
      for (const auto& q : projected_seeds) so::detail::axpy(-so::detail::dot(q, candidate), q, candidate);
    const double length = so::detail::norm(candidate);
    if (length > 1e-6) {
      for (auto& v : candidate) v /= length;
      direction = std::move(candidate);
      break;
    }
  }
  require(direction.size() == block_dim, "failed to build orthogonal adversarial direction");
  for (const auto& q : projected_seeds)
    require(std::abs(so::detail::dot(q, direction)) < 1e-12,
            "adversarial direction is not orthogonal to initial dense guesses");

  const auto fixture = make_rank_one_fixture(n, restricted, block_aos, direction, 3.0);
  const double curvature = finite_difference_curvature(fixture, block_aos, direction);
  const double expected = restricted ? -2.0 : -1.0;
  require(std::abs(curvature - expected) < 1e-6, "unexpected finite-difference curvature");

  // Confirm that disabling the complement probe misses this adversarial mode
  // (reproducing the orthogonal blind spot before the confirmation probe).
  so::StabilityControls no_probe = controls;
  no_probe.complement_probe_iterations = 0;
  const auto blind_mode = so::lowest_hessian_mode(fixture.problem, fixture.state, no_probe);
  require(!blind_mode.complete_rotation_space && blind_mode.ritz_converged &&
              blind_mode.ritz_value > 0.0,
          "expected probe-disabled control to stall in the positive invariant subspace");

  // Default controls must detect the orthogonal negative mode accurately.
  const auto mode = so::lowest_hessian_mode(fixture.problem, fixture.state, controls);
  require(!mode.complete_rotation_space, "expected incomplete Davidson search");
  verify_ritz_residual(fixture, mode, controls.residual_tolerance);
  require(std::abs(mode.ritz_value - expected) < 1e-8 &&
              std::abs(mode.ritz_value - curvature) < 1e-6,
          "stability probe missed the orthogonal negative curvature mode");
  if (restricted) {
    for (std::size_t i = 0; i < candidates; ++i)
      require(std::abs(mode.vector[i] - mode.vector[candidates + i]) < 1e-12,
              "RHF stability mode broke alpha == beta spin symmetry");
  }
  double overlap = 0.0;
  const double norm_scale = restricted ? std::sqrt(2.0) : 1.0;
  for (std::size_t i = 0; i < block_dim; ++i)
    overlap += direction[i] * mode.vector[block_aos[i] - 1] * norm_scale;
  require(std::abs(std::abs(overlap) - 1.0) < 1e-5,
          "returned negative mode does not align with the orthogonal unstable direction");

  std::cout << (restricted ? "RHF" : "UHF") << " adversarial_orth rotations=" << candidates
            << " blind_Ritz=" << blind_mode.ritz_value << " detected_Ritz=" << mode.ritz_value
            << " expected=" << curvature << " actions=" << mode.hessian_actions << '\n';
}

void check_legacy_single_seed_blind_spot_fixed(std::size_t n, bool restricted) {
  // Reproduces the 61-direction (and 129-direction) rotated-pair blind spot where
  // a 2D decoupled block is orthogonal to seed=1 and to the lowest-diagonal units.
  const so::StabilityControls controls;
  const auto candidates = n - 1;
  const std::vector<std::size_t> block_aos{n - 2, n - 1};
  const auto m = restricted ? 2 * candidates : candidates;
  so::Vector diagonal(m, 0.0);
  for (std::size_t i = 0; i < candidates; ++i) {
    const std::size_t ao = i + 1;
    double value = ao <= 6 ? 1.0 + 0.125 * static_cast<double>(ao - 1) : 2.0;
    if (ao >= n - 2) value = 3.0;
    diagonal[i] = value;
    if (restricted) diagonal[candidates + i] = value;
  }
  const auto seed1 = so::detail::dense_trial_vector(m, candidates, diagonal, 1u);
  const double a = seed1[n - 3];
  const double b = seed1[n - 2];
  const double norm = std::hypot(a, b);
  const std::vector<double> direction{b / norm, -a / norm};

  const auto fixture = make_rank_one_fixture(n, restricted, block_aos, direction, 3.0);
  const double curvature = finite_difference_curvature(fixture, block_aos, direction);
  const double expected = restricted ? -2.0 : -1.0;
  require(std::abs(curvature - expected) < 1e-6, "unexpected finite-difference curvature");

  // Legacy single-seed configuration (1 dense guess, no complement probe) fails.
  so::StabilityControls legacy = controls;
  legacy.dense_guesses = 1;
  legacy.complement_probe_iterations = 0;
  const auto legacy_mode = so::lowest_hessian_mode(fixture.problem, fixture.state, legacy);
  require(!legacy_mode.complete_rotation_space && legacy_mode.ritz_converged &&
              legacy_mode.ritz_value > 0.0,
          "expected legacy single-seed configuration to miss the rotated-pair negative mode");

  // Current default configuration catches it directly via multi-sign dense guesses.
  const auto mode = so::lowest_hessian_mode(fixture.problem, fixture.state, controls);
  std::cout << (restricted ? "RHF" : "UHF") << " rotated_pair rotations=" << candidates
            << " legacy_Ritz=" << legacy_mode.ritz_value << " detected_Ritz=" << mode.ritz_value
            << " expected=" << expected << " fd=" << curvature
            << " actions=" << mode.hessian_actions << '\n';
  require(!mode.complete_rotation_space, "expected incomplete Davidson search");
  verify_ritz_residual(fixture, mode, controls.residual_tolerance);
  require(std::abs(mode.ritz_value - expected) < 1e-8 &&
              std::abs(mode.ritz_value - curvature) < 1e-6,
          "multi-sign Davidson missed the rotated-pair negative mode");
}

void check_stable_positive_definite_overhead(std::size_t n, bool restricted) {
  const std::vector<std::size_t> block_aos{n - 2, n - 1};
  const std::vector<double> direction{std::sqrt(0.5), -std::sqrt(0.5)};
  // Coupling strength 0.0 keeps all eigenvalues strictly positive (>= 0.75 in A').
  const auto fixture = make_rank_one_fixture(n, restricted, block_aos, direction, 0.0);
  const so::StabilityControls controls;
  const auto mode = so::lowest_hessian_mode(fixture.problem, fixture.state, controls);
  require(!mode.complete_rotation_space, "expected incomplete Davidson search");
  verify_ritz_residual(fixture, mode, controls.residual_tolerance);
  const double expected = restricted ? 3.0 : 1.5;
  require(std::abs(mode.ritz_value - expected) < 1e-8,
          "unexpected lowest eigenvalue on positive-definite fixture");
  require(mode.hessian_actions <= 32, "stable confirmation probe used excessive Hessian actions");
  std::cout << (restricted ? "RHF" : "UHF") << " stable rotations=" << (n - 1)
            << " Ritz=" << mode.ritz_value << " expected=" << expected
            << " actions=" << mode.hessian_actions << '\n';
}

}  // namespace

int main() {
  try {
    check_legacy_single_seed_blind_spot_fixed(62, false);
    check_legacy_single_seed_blind_spot_fixed(62, true);
    check_legacy_single_seed_blind_spot_fixed(130, false);
    check_legacy_single_seed_blind_spot_fixed(130, true);
    check_orthogonal_negative_mode_above_subspace(62, false);
    check_orthogonal_negative_mode_above_subspace(62, true);
    check_orthogonal_negative_mode_above_subspace(130, false);
    check_orthogonal_negative_mode_above_subspace(130, true);
    check_stable_positive_definite_overhead(130, false);
    check_stable_positive_definite_overhead(130, true);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "test_focal_hf_stability_orthogonal failed: " << error.what() << '\n';
    return 1;
  }
}
