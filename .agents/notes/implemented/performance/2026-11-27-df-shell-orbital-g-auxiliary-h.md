# Decision: generated DF shell derivatives for orbital g and auxiliary h

Status: implemented; endpoint qualification recorded below
Date: 2026-11-27

## Problem

Before this change, one orbital-g or auxiliary-h shell sent the complete
three-center derivative response of a DF-HF force call to the generic six-term
component consumer. The generated shell consumer covered orbital s/p/d/f with
auxiliary s through g only. On one L20 (sm_89) prior to generated orbital-g and auxiliary-h derivative units,
the generic contraction took most of the DF-HF energy-and-force wall time:

| System (fit) | DF-HF E+F (s) | Three-center contraction (s) | Share |
| --- | ---: | ---: | ---: |
| C4H6Br2O ha-D (66 of 1017 fit functions are h) | 361.5 | 236.1 | 65% |
| C4H6OI2 ha-D (66 of 921 are h) | 322.8 | 245.4 | 76% |
| IL16 ha-Q (orbital g, auxiliary through g) | 911 | 473.7 | 52% |
| CNa3O3+ ha-Q (orbital g, auxiliary through g) | 1210 | 613.6 | 51% |

Br and I take auxiliary h from def2-universal-JKFIT (three h shells, 33
functions per atom). Orbital g first appears at QZ.

## Decision

Generate shell units for all 70 classes with an orbital g shell (a or b = 4)
or an auxiliary h shell (c = 5), for 150 classes in total. As before, each class
has its own compilation units; the CMake unit loops cover orbital 0..4 and
auxiliary 0..5.

- Each unit evaluates geometry, Boys values and axis moments in the narrowest
  generated scalar domain that covers its derivative raise: F_10 for through-f,
  the raised auxiliary-g F_11 domain, or the F_14 domain of the generic
  six-term evaluator for any orbital-g or auxiliary-h class. A unit never mixes
  domains. The generated sources of the 80 existing classes are unchanged
  except for the four declarations listed under Evidence.
- Shared storage. Schedules keep static shared storage below 48 KiB. Classes
  345, 435, 444 and 445 cannot fit one group in that bound. They run one group
  per block in opt-in dynamic shared storage of at most 99 KiB, the smallest
  per-block opt-in limit of the supported consumer and datacenter
  architectures.
- Bounded fallback. Before admitting shell execution, the force bridge compares
  the largest dynamic request for the bases' angular domain with the device's
  `cudaDevAttrMaxSharedMemoryPerBlockOptin`. If the device cannot grant it, the
  complete generic six-term route runs for that force call and the bridge
  records `response_shell_storage_refused`. `GENERATIVEQC_DF_SHELL_SHARED_LIMIT`
  can only lower the device limit, so qualification can force this fallback.
  The variable is part of the CUDA schedule identity used by prepared
  resources and checkpoints.
- Orbital-g and auxiliary-h units are FP64 only. They emit no FP32 contraction
  and no Rys lowering. The Rys availability guard also requires a, b and c
  below 4, because the `16a+4b+c` class mask aliases once any index reaches 4.
  Mixed precision and packed pairs stay disabled for any system with an
  l >= 4 shell.
- Long-range operators with orbital g or auxiliary h remain rejected.
  Metric response keeps its independent complete contraction.

## Rejected alternatives

- Partition by angular momentum, as in the 2026-10-20 auxiliary-g precedent:
  shell consumers for s–f orbitals with auxiliary through g, and the generic
  consumer for the h and orbital-g remainder. This was the planned fallback if
  full generation proved infeasible (register pressure or compile time). It
  was not needed. At QZ, every pair that touches an orbital g shell would stay
  on the generic consumer, and that is a large part of the pair space.
- An FP32 contraction for the F_14 domain. These polynomials have no FP32
  qualification, and the mixed path is already excluded for l >= 4 systems.
  Adding one would need its own independent precision gate.
- Pruning `axis_polynomial` per class to emit only the powers a class needs,
  to cut register pressure. Deferred: it changes the generated mathematics of
  every class. Revisit only if measured spills dominate endpoint time.
- Static-storage decompositions of the four large classes, for example
  splitting auxiliary components across blocks. That would add a schedule
  family; opt-in dynamic storage fits every supported device.

## Invariants

- The generic six-term consumer remains complete and selectable with
  `GENERATIVEQC_DF_WEIGHTED_EXECUTION=generic`. It is also the fallback whenever
  opt-in storage is refused.
- A unit uses exactly one scalar domain. No orbital-g or auxiliary-h class has
  an FP32 or Rys variant.
- Dynamic shared requests stay at or below 99 KiB, and admission checks the
  actual device grant rather than assuming one.
- Existing classes keep their generated mathematics, schedules and kernels.

## Evidence

- Generated-source comparison against the base revision, normalizing only four
  declarations. The first three are `dynamic_shared=false`,
  `narrow_contraction_available=true` and the registry's dynamic-bytes
  initializer. The fourth is the widened Rys guard, which is false for every
  pre-existing orbital-g class anyway. Of the 320 pre-existing unit files, 80
  are byte-identical and 240 differ only in those declarations. There are 280
  new unit files. The monolithic through-f header is also equivalent after
  normalization.
- Local sm_89 object builds with nvcc 12.9 and the release configure options:
  - Compile time is 22–50 s per new unit, against 27–29 s for existing f
    units.
  - Every F_14 unit is register-limited (255 registers) and spills modestly:
    88–184 bytes of stack and at most 344 bytes of spill stores per kernel.
    Existing class 333 uses 252–254 registers with no spills.
  - Classes 345, 435 and 444 request 51–54 KiB, and class 445 requests
    71.9 KiB, each as one 32-lane group per block. sm_89 has 100 KiB of shared
    memory per SM, so each of these classes runs one block per SM there.
    sm_80 and sm_90 hold two to four.
- Compiler tests cover the domain bounds, rejection outside the domain,
  narrowest-domain selection, the portable storage bounds, rejection of FP32
  lowering, single-domain units and Rys mask aliasing. A compiled host probe
  checks that the dispatch registry reports dynamic storage for exactly the
  requested angular domain.
- Same-device, same-build energy and force parity against the base revision,
  Richardson finite differences, and endpoint timings with work counts are
  appended below once qualified.

## Consequences

The library carries 280 more generated unit files. Because the F_14 units are
register-limited, a later per-class pruning or a different group size may pay
off. Measure that on complete endpoints rather than isolated kernels. A device
with less opt-in shared memory than the largest request silently runs the
complete generic route, but the refusal is traced and is still correct.

## Revisit when

- Spills, or the one-block-per-SM occupancy of the four dynamic-storage
  classes, dominate measured endpoint time on a supported architecture.
- A supported device grants less than 99 KiB of per-block opt-in shared memory.
- An FP32 F_14 contraction gains an independent precision qualification.

## References

- `docs/developer/df_shell_derivatives.md`
- [Auxiliary-g shell partition](2026-10-20-df-g-shell-partition.md)
- [Auxiliary-g derivative polynomials](../numerics/2026-10-04-auxiliary-g-derivative-polynomials.md)
- [Per-class DF shell compilation units](2026-09-19-df-shell-compilation-units.md)
