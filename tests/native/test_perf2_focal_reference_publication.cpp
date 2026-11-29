// Allocation failure atomicity of generativeqc_focal_df_reference_operator_v1.
// The executable replaces the global allocation functions. The operator's
// gradient callback arms a per-thread counter, so each pass fails exactly one
// allocation made on the calling thread after the callback and before the
// entry returns. A control pass discovers that population; every allocation
// in it must fail without writing the caller's output, publishing an owner,
// repeating the callback, or leaking a block.
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include "generativeqc/generativeqc.h"
#include "generativeqc/ucc_fitting.h"

namespace {
std::atomic<long long> live_blocks{0};
thread_local bool armed = false;
thread_local long long armed_allocations = 0;
thread_local long long fail_at = 0;  // 1-based index after arming; 0 never fails

void* allocate(std::size_t bytes, std::size_t alignment, bool nothrow) {
  if (armed && ++armed_allocations == fail_at) {
    if (nothrow) return nullptr;
    throw std::bad_alloc();
  }
  void* pointer = nullptr;
  if (alignment <= alignof(std::max_align_t)) {
    pointer = std::malloc(bytes ? bytes : 1);
  } else {
    const std::size_t rounded = (bytes + alignment - 1) / alignment * alignment;
    pointer = std::aligned_alloc(alignment, rounded ? rounded : alignment);
  }
  if (!pointer) {
    if (nothrow) return nullptr;
    throw std::bad_alloc();
  }
  live_blocks.fetch_add(1, std::memory_order_relaxed);
  return pointer;
}

void release(void* pointer) noexcept {
  if (!pointer) return;
  live_blocks.fetch_sub(1, std::memory_order_relaxed);
  std::free(pointer);
}
}  // namespace

void* operator new(std::size_t n) { return allocate(n, 0, false); }
void* operator new[](std::size_t n) { return allocate(n, 0, false); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept { return allocate(n, 0, true); }
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept { return allocate(n, 0, true); }
void* operator new(std::size_t n, std::align_val_t a) {
  return allocate(n, static_cast<std::size_t>(a), false);
}
void* operator new[](std::size_t n, std::align_val_t a) {
  return allocate(n, static_cast<std::size_t>(a), false);
}
void* operator new(std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept {
  return allocate(n, static_cast<std::size_t>(a), true);
}
void* operator new[](std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept {
  return allocate(n, static_cast<std::size_t>(a), true);
}
void operator delete(void* p) noexcept { release(p); }
void operator delete[](void* p) noexcept { release(p); }
void operator delete(void* p, std::size_t) noexcept { release(p); }
void operator delete[](void* p, std::size_t) noexcept { release(p); }
void operator delete(void* p, std::align_val_t) noexcept { release(p); }
void operator delete[](void* p, std::align_val_t) noexcept { release(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { release(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { release(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { release(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { release(p); }
void operator delete(void* p, std::align_val_t, const std::nothrow_t&) noexcept { release(p); }
void operator delete[](void* p, std::align_val_t, const std::nothrow_t&) noexcept { release(p); }

namespace {
void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

struct Callback {
  int calls = 0;
  long long fail_at = 0;
};

int gradient(void* user, const double*, std::size_t, double* out, std::size_t count) {
  auto& callback = *static_cast<Callback*>(user);
  ++callback.calls;
  // Nonzero values keep the force subtraction on the published path.
  for (std::size_t i = 0; i < count; ++i) out[i] = 1e-3 * static_cast<double>(i + 1);
  armed_allocations = 0;
  fail_at = callback.fail_at;
  armed = true;
  return 0;
}

struct ShellSpec {
  std::uint32_t atom, l;
  std::vector<generativeqc_primitive> primitives;
};

// Real-spherical shells; system creation applies the normalization contract.
std::vector<ShellSpec> orbital_shells(const std::vector<int>& elements) {
  std::vector<ShellSpec> shells;
  for (std::uint32_t a = 0; a < elements.size(); ++a) {
    if (elements[a] == 1) {
      shells.push_back(
          {a, 0, {{3.42525091, 0.15432897}, {0.62391373, 0.53532814}, {0.16885540, 0.44463454}}});
      shells.push_back({a, 0, {{0.12, 1.0}}});
      shells.push_back({a, 1, {{0.8, 1.0}}});
    } else {
      shells.push_back(
          {a, 0, {{6.36242139, 0.15432897}, {1.15892300, 0.53532814}, {0.31364979, 0.44463454}}});
      shells.push_back({a, 0, {{0.25, 1.0}}});
      shells.push_back({a, 1, {{1.0, 1.0}}});
    }
  }
  return shells;
}

std::vector<ShellSpec> fitting_shells(const std::vector<int>& elements) {
  std::vector<ShellSpec> shells;
  for (std::uint32_t a = 0; a < elements.size(); ++a) {
    const double scale = elements[a] == 1 ? 1.0 : 2.0;
    for (const double e : {4.0, 1.0, 0.3}) shells.push_back({a, 0, {{scale * e, 1.0}}});
    for (const double e : {1.2, 0.4}) shells.push_back({a, 1, {{scale * e, 1.0}}});
    shells.push_back({a, 2, {{scale * 0.9, 1.0}}});
  }
  return shells;
}

std::size_t functions(const std::vector<ShellSpec>& shells) {
  std::size_t n = 0;
  for (const auto& shell : shells) n += 2 * shell.l + 1;
  return n;
}

generativeqc_system* create_system(generativeqc_context* context,
                                   const std::vector<generativeqc_atom>& atoms,
                                   const std::vector<ShellSpec>& specs, int charge,
                                   std::uint32_t multiplicity) {
  std::vector<generativeqc_shell> shells;
  std::vector<generativeqc_primitive> primitives;
  for (const auto& spec : specs) {
    shells.push_back({spec.atom, spec.l, static_cast<std::uint32_t>(primitives.size()),
                      static_cast<std::uint32_t>(spec.primitives.size())});
    primitives.insert(primitives.end(), spec.primitives.begin(), spec.primitives.end());
  }
  const generativeqc_system_descriptor descriptor{sizeof(generativeqc_system_descriptor),
                                                  GENERATIVEQC_ABI_VERSION,
                                                  atoms.data(),
                                                  static_cast<std::uint32_t>(atoms.size()),
                                                  shells.data(),
                                                  static_cast<std::uint32_t>(shells.size()),
                                                  primitives.data(),
                                                  static_cast<std::uint32_t>(primitives.size()),
                                                  charge,
                                                  multiplicity,
                                                  GENERATIVEQC_BASIS_SPHERICAL};
  generativeqc_system* system = nullptr;
  require(
      generativeqc_system_create(context, &descriptor, &system) == GENERATIVEQC_STATUS_SUCCESS &&
          system,
      "system creation failed");
  return system;
}

struct Case {
  const char* name;
  int spins;
  std::vector<generativeqc_atom> atoms;
  int charge;
  std::uint32_t multiplicity;
};

void run_case(const Case& c) {
  std::vector<int> elements;
  for (const auto& atom : c.atoms) elements.push_back(atom.atomic_number);
  const auto orbital_specs = orbital_shells(elements);
  const std::size_t n = functions(orbital_specs);
  const std::size_t spins = static_cast<std::size_t>(c.spins);
  const std::size_t count = 3 + spins + (2 + 3 * spins) * n * n + spins * n + 3 * c.atoms.size();

  const generativeqc_context_descriptor context_descriptor{sizeof(generativeqc_context_descriptor),
                                                           GENERATIVEQC_ABI_VERSION, 0,
                                                           GENERATIVEQC_BACKEND_CPU_REFERENCE};
  generativeqc_context* context = nullptr;
  require(generativeqc_context_create(&context_descriptor, &context) == GENERATIVEQC_STATUS_SUCCESS,
          "context creation failed");
  auto* orbital = create_system(context, c.atoms, orbital_specs, c.charge, c.multiplicity);
  auto* fit = create_system(context, c.atoms, fitting_shells(elements), c.charge, c.multiplicity);

  std::vector<double> matrix(n * n);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j)
      matrix[i * n + j] = 0.02 / (1.0 + static_cast<double>(i > j ? i - j : j - i));
  Callback callback;
  generativeqc_one_electron_operator_v1 op{};
  op.struct_size = sizeof(op);
  op.abi_version = GENERATIVEQC_ABI_VERSION;
  op.matrix = matrix.data();
  op.matrix_count = matrix.size();
  for (std::size_t i = 0; i < sizeof(op.identity); ++i)
    op.identity[i] = static_cast<std::uint8_t>(0xa5 ^ i);
  op.gradient = gradient;
  op.gradient_user = &callback;

  std::vector<double> output(count), sentinel(count);
  for (std::size_t i = 0; i < count; ++i) {
    const std::uint64_t bits = 0x7ff4a11c00000000ull | i;
    std::memcpy(&sentinel[i], &bits, sizeof(bits));
  }
  int owner_storage = 0;
  auto* const owner_sentinel = reinterpret_cast<generativeqc_focal_reference*>(&owner_storage);

  struct Pass {
    generativeqc_status status;
    generativeqc_focal_reference* owner;
    long long allocations;
  };
  auto solve = [&](long long fail) {
    callback.calls = 0;
    callback.fail_at = fail;
    output = sentinel;
    generativeqc_focal_reference* owner = owner_sentinel;
    const auto status = generativeqc_focal_df_reference_operator_v1(
        context, orbital, fit, c.spins, 1, std::size_t(256) << 20, nullptr, 0, &op, output.data(),
        output.size(), &owner);
    armed = false;
    fail_at = 0;
    return Pass{status, owner, armed_allocations};
  };
  auto unchanged = [&] {
    return std::memcmp(output.data(), sentinel.data(), count * sizeof(double)) == 0;
  };

  // A successful pass publishes and owns blocks only until its owner is destroyed.
  auto succeed = [&](const char* stage) {
    const auto pass = solve(0);
    const bool published = pass.status == GENERATIVEQC_STATUS_SUCCESS && pass.owner &&
                           pass.owner != owner_sentinel && callback.calls == 1 && !unchanged();
    const char* detail = published ? "" : generativeqc_context_get_last_detail(context);
    require(published, std::string(c.name) + ": " + stage +
                           " solve did not publish: " + (detail ? detail : ""));
    int present = 0;
    std::array<std::uint8_t, 32> identity{};
    require(generativeqc_focal_reference_operator_identity_v1(pass.owner, &present, identity.data(),
                                                              identity.size()) ==
                    GENERATIVEQC_STATUS_SUCCESS &&
                present == 1 && std::memcmp(identity.data(), op.identity, identity.size()) == 0,
            std::string(c.name) + ": owner lost the operator identity");
    generativeqc_focal_reference_destroy_v1(pass.owner);
    return pass.allocations;
  };

  succeed("warm-up");  // also populates process-lifetime caches
  const long long baseline = live_blocks.load();
  const long long population = succeed("control");
  const long long after_control = live_blocks.load();
  require(after_control == baseline, std::string(c.name) + ": successful solve leaked");
  require(population > 0, std::string(c.name) + ": no allocation follows the callback");

  for (long long fail = 1; fail <= population; ++fail) {
    const long long before = live_blocks.load();
    const auto pass = solve(fail);
    const long long after = live_blocks.load();
    const bool untouched = unchanged();
    const std::string where = std::string(c.name) + " allocation " + std::to_string(fail) + "/" +
                              std::to_string(population) + ": ";
    require(pass.allocations >= fail, where + "injected failure was not reached");
    require(pass.status == GENERATIVEQC_STATUS_OUT_OF_MEMORY,
            where + "status " + std::to_string(pass.status));
    require(pass.owner == nullptr, where + "owner was published");
    require(untouched, where + "output was written");
    require(callback.calls == 1,
            where + "gradient callback ran " + std::to_string(callback.calls) + " times");
    require(after == before, where + "leaked " + std::to_string(after - before) + " blocks");
  }
  const long long repeat = succeed("final");
  const long long after_final = live_blocks.load();
  require(repeat == population && after_final == baseline,
          std::string(c.name) + ": injected passes changed later solves");
  std::cout << c.name << ": " << population
            << " post-callback allocations, each failed atomically\n";

  generativeqc_system_destroy(fit);
  generativeqc_system_destroy(orbital);
  generativeqc_context_destroy(context);
}
}  // namespace

int main() {
  unsetenv("GENERATIVEQC_DF_HOST_TRACE");
  unsetenv("GENERATIVEQC_DF_PROGRESS_TRACE");
  try {
    run_case({"rhf_h2", 1, {{1, 0.0, 0.0, -0.7}, {1, 0.0, 0.0, 0.7}}, 0, 1});
    run_case({"uhf_heh", 2, {{2, 0.0, 0.0, 0.0}, {1, 0.0, 0.0, 2.5}}, 0, 2});
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
