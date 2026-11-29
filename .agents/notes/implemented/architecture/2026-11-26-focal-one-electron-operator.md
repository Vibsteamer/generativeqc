# Decision: Caller one-electron operator in the focal DF-HF reference (v1)

Status: implemented
Date: 2026-11-26

## Problem

Relativistic-correction and embedding consumers need the focal DF-HF
determinant solved with an extra caller-defined, spin-independent one-electron
operator V in the core Hamiltonian, with analytic forces on the CPU and CUDA
backends. The existing focal entries assemble h internally (kinetic, nuclear
attraction, scalar ECP and optional system X2C-1e). A caller could neither add V
before the SCF nor supply its nuclear derivative. A first-order correction
added after the solve is not self-consistent: the orbitals, Fock, orbital
energies and every downstream consumer must see h + V.

## Decision

- A separate entry, `generativeqc_focal_df_reference_operator_v1`, takes a
  versioned descriptor `generativeqc_one_electron_operator_v1`: a row-major
  public-AO matrix, a 32-byte caller identity and a gradient callback. A NULL
  descriptor is exactly the owned entry.
- The entry validates the descriptor before any SCF work. It rejects reserved
  flags, wrong dimensions, nonfinite values, asymmetry above 1e-12 relative and
  forces without a callback, and returns `ABI_MISMATCH` for another descriptor
  size or ABI version. It then copies a symmetrized matrix.
  `PreparedFockPlan` adds the copy to the prepared core Hamiltonian before any
  consumer reads it (the CPU and CUDA branches share the hook). Such a plan never
  matches a system-only or cached-plan lookup.
- HF is variational, so V adds only its explicit nuclear derivative
  `g = +d/dR tr(D_total V)` to the forces. The energy-weighted density term is
  already correct because W comes from the Fock that contains V. The entry calls
  the callback once with the total density (alpha plus beta for UHF), after the
  final state and before publishing any output, inside the
  `one_electron_operator_derivative` host-trace region, and subtracts g.
- The operator copy, and with forces its weight matrix, count against the
  reference capacity budget, never against the DF workspace allowance given to
  the prepared plan. A zero operator therefore leaves the CUDA DF blocking and
  residency decisions unchanged.
- hcore and forces change only where V or g is nonzero. The symmetrized copy
  writes `a` unchanged when `a == b`, so exactly symmetric inputs, including
  signed zeros, keep their bits.
- v1 rejects an orbital system with scalar X2C-1e, in C and in Python. The
  intended relativistic use passes the X2C delta as V, and two routes for the
  same term would double count it.
- The owner records whether an operator was present and its identity
  (`generativeqc_focal_reference_operator_identity_v1`). All seven native owner
  consumers (UCC triples v1 and v2, RCC triples energy, occupied and v2, RCC and
  UCC F12b) return `NOT_IMPLEMENTED` for such owners because their response
  equations are written for h only.

## Rejected alternatives

- A new parameter on the owned entry: it breaks the stable C ABI.
- Passing dV/dR as a dense `3·natom·nbf²` tensor: memory and transfer grow with
  natom; one weight matrix and a callback contract the same quantity.
- Calling the callback per SCF iteration or ladder stage: only the final
  density enters the derivative, and repeated calls would add caller time to
  every stage.
- Charging the operator to the DF workspace budget: it changes CUDA tiling for
  the same system and breaks the zero-operator criterion below.
- Accepting operator references in correlation consumers: their Lagrangian and
  relaxed-density terms assume h and would give silently wrong forces.
- Combining V with system X2C-1e: ambiguous ownership of the relativistic term.

## Invariants

- NULL operator: the same internal path as the owned entry, no extra
  allocation and no option change.
- Zero operator: on CPU every output is bitwise equal to the owned entry. On
  CUDA energies and arrays are bitwise equal, and forces lie within the owned
  entry's own run-to-run spread, because CUDA forces are not bitwise
  reproducible between identical calls.
- The callback runs at most once on the calling thread, never re-enters the
  calling context, and a nonzero return or nonfinite value fails the call
  before output is published, with a NULL owner.
- Any new path that rebuilds the prepared hcore must reinstall the operator.
- A consumer that starts accepting operator owners must include V in its own
  response terms and contract the same callback with its relaxed density; the
  contraction is linear, so a second call with the correlation part of the
  density does not double count the reference part.

## Evidence

CPU tests in `tests/python/test_perf2_one_electron_operator.py`:

- Zero operator: owned, NULL and zero (signed-zero) operators give bitwise
  equal output for RHF and UHF with and without forces. The native trace scopes
  are identical apart from the single derivative region.
- V = λS shifts the energy by λ·N_e and every orbital energy by λ, and leaves
  forces and density unchanged. λS commutes with DS, so it cannot detect a
  component that still uses h without V; a random symmetric V and the oracles
  below can.
- A point charge (PySCF one-electron integrals as an independent oracle) on
  RHF water, closed-shell UHF hydroxide and the UHF water cation: the energy
  equals an independent PySCF DF-HF of h + V with the same JK fit to 1e-9 Eh,
  and analytic forces agree with Richardson finite differences (h = 4e-4 and
  8e-4 bohr) to better than 1e-8 Eh/bohr. V = 0.05·h meets the same force bound
  for RHF water and the open-shell hydroxyl radical.
- The X2C-1e delta passed as V reproduces the system X2C-1e route to 1e-10 Eh
  and 1e-9 Eh/bohr.
- Descriptor defects, callback failures, owner-consumer rejection, exact
  capacity accounting (n²·8 B, twice that with forces), the callback count and
  weights, and the public C layout against the ctypes mirror are executable
  tests.

Test-system choice: from its default guess the focal ladder fails, or settles
on a higher UHF solution than PySCF finds, for a ²Π diatomic radical (OH)
whose cylindrical symmetry is broken. An operator that breaks it triggers this
(a point charge of 0.001 to 0.5, or random entries as small as 1e-9 Eh), but so
does a distant Ne atom (no convergence) or Li⁺ ion (3.0 and 4.4 mEh above
PySCF at two distances) with no operator at all, while PySCF converges every
case. Seeded with the converged PySCF
density, the operator solve of OH with a +0.5 point charge reproduces the PySCF
energy to 1e-12 Eh, so the operator path is not the cause. Tests with
symmetry-breaking operators therefore use a nonlinear doublet.

## Consequences

The descriptor and two entries are permanent public ABI. Each new focal owner
consumer has to decide explicitly whether it supports operator references. The
callback runs inside the native call while the context is locked, so callers
must evaluate their derivative in another context or in pure host code.

## Revisit when

- DF-MP2 or a CC consumer needs operator support: add an operator-aware entry
  that contracts the same callback with its relaxed density.
- Spin-dependent, complex or density-dependent operators are needed.
- V must combine with system X2C-1e or a second operator.

## References

- `include/generativeqc/ucc_fitting.h`: descriptor, callback type and entries.
- `src/scf/one_electron_operator.hpp`, `src/scf/fock_prepared.cpp`,
  `src/api/c_api_f12_focal_reference.cpp`.
- `python/generativeqc/_f12_focal_reference.py` (`FocalOneElectronOperator`,
  `df_reference(one_electron_operator=...)`).
- `tests/python/test_perf2_one_electron_operator.py`.
