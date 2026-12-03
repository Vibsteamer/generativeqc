"""Converged physical DF-HF references for the experimental focal-point API."""

from __future__ import annotations

import ctypes as ct
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any
from weakref import finalize

import numpy as np

from . import _native
from .elements import checked_integer

if TYPE_CHECKING:
    from collections.abc import Callable

    from .calculator import Calculator
    from ._f12_frozen_core import FrozenOccupiedFrame
    from .experimental.f12_focal import Backend, FocalRequest


_OPERATOR_GRADIENT_V1 = ct.CFUNCTYPE(
    ct.c_int,
    ct.c_void_p,
    ct.POINTER(ct.c_double),
    ct.c_size_t,
    ct.POINTER(ct.c_double),
    ct.c_size_t,
)


class _OneElectronOperatorV1(ct.Structure):
    """ctypes mirror of generativeqc_one_electron_operator_v1."""

    _fields_ = [
        ("struct_size", ct.c_size_t),
        ("abi_version", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("matrix", ct.POINTER(ct.c_double)),
        ("matrix_count", ct.c_size_t),
        ("identity", ct.c_uint8 * 32),
        ("gradient", _OPERATOR_GRADIENT_V1),
        ("gradient_user", ct.c_void_p),
    ]


@dataclass(frozen=True, eq=False)
class FocalOneElectronOperator:
    """Spin-independent one-electron operator V added to the focal core Hamiltonian.

    matrix is the symmetric (nbf, nbf) public-AO matrix in Eh of the request's
    orbital basis at its geometry; a read-only float64 copy is kept.
    gradient(weights) receives the (nbf, nbf) total density in electrons and
    returns +d/dR sum(weights * V) with shape (natom, 3) in Eh/Bohr, with basis
    centres moving with their nuclei and external sources held fixed. It is
    required for forces. identity is the caller's 32-byte identity of the
    operator definition at this geometry and basis.
    """

    matrix: np.ndarray
    identity: bytes
    gradient: Callable[[np.ndarray], np.ndarray] | None = None

    def __post_init__(self) -> None:
        if np.iscomplexobj(self.matrix):
            raise TypeError("one-electron operator matrix must be real")
        matrix = np.array(self.matrix, dtype=np.float64, order="C")
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not matrix.size:
            raise ValueError("one-electron operator matrix must be square")
        if not np.isfinite(matrix).all():
            raise ValueError("one-electron operator matrix must be finite")
        scale = max(1.0, float(np.abs(matrix).max()))
        if float(np.abs(matrix - matrix.T).max()) > 1e-12 * scale:
            raise ValueError("one-electron operator matrix must be symmetric")
        matrix.setflags(write=False)
        object.__setattr__(self, "matrix", matrix)
        if (
            not isinstance(self.identity, (bytes, bytearray))
            or len(self.identity) != 32
        ):
            raise ValueError("one-electron operator identity must be 32 bytes")
        object.__setattr__(self, "identity", bytes(self.identity))
        if self.gradient is not None and not callable(self.gradient):
            raise TypeError("one-electron operator gradient must be callable")


def _operator_descriptor(
    op: FocalOneElectronOperator, natom: int, failures: list[BaseException]
) -> tuple[_OneElectronOperatorV1, tuple[object, ...]]:
    """Describe op for one native call; keep the returned owners alive through it.

    The trampoline hands the callback a read-only copy of the weights, so no
    native buffer outlives the call, and stores any exception in failures.
    """
    n = op.matrix.shape[0]
    callback = _OPERATOR_GRADIENT_V1()
    if op.gradient is not None:
        contract = op.gradient

        def gradient(
            _user: int | None, weights: Any, matrix_count: int, out: Any, out_count: int
        ) -> int:
            try:
                if matrix_count != n * n or out_count != 3 * natom:
                    raise RuntimeError(
                        "native operator gradient request has another shape"
                    )
                w = np.ctypeslib.as_array(weights, shape=(n, n)).copy()
                w.setflags(write=False)
                result = contract(w)
                if np.iscomplexobj(result):
                    raise TypeError("one-electron operator gradient must be real")
                g = np.asarray(result, dtype=np.float64)
                if g.shape != (natom, 3) or not np.isfinite(g).all():
                    raise ValueError(
                        "one-electron operator gradient must be finite with shape (natom, 3)"
                    )
                np.ctypeslib.as_array(out, shape=(out_count,))[:] = g.reshape(-1)
                return 0
            except BaseException as error:  # noqa: BLE001 - Never unwind through libffi.
                failures.append(error)
                return 1

        callback = _OPERATOR_GRADIENT_V1(gradient)
    descriptor = _OneElectronOperatorV1(
        ct.sizeof(_OneElectronOperatorV1),
        _native.ABI_VERSION,
        0,
        op.matrix.ctypes.data_as(ct.POINTER(ct.c_double)),
        op.matrix.size,
        (ct.c_uint8 * 32)(*op.identity),
        callback,
        None,
    )
    return descriptor, (op.matrix, callback)


class _NativeFocalReference:
    """Own an immutable native determinant independently of its original context."""

    def __init__(self, library: ct.CDLL, handle: ct.c_void_p) -> None:
        self.library = library
        self.handle = handle
        release = library.generativeqc_focal_reference_destroy_v1
        release.argtypes = [ct.c_void_p]
        release.restype = None
        finalize(self, release, handle)

    def permute_occupied(
        self, orders: tuple[tuple[int, ...], ...], budget_bytes: int
    ) -> _NativeFocalReference:
        native = getattr(self.library, "generativeqc_focal_reference_permute_occupied_v1", None)
        if native is None:
            raise RuntimeError("the native library lacks focal occupied-frame permutation")
        size_ptr = ct.POINTER(ct.c_size_t)
        native.argtypes = [ct.c_void_p, size_ptr, ct.c_size_t, size_ptr,
                           ct.c_size_t, ct.c_size_t, ct.POINTER(ct.c_void_p)]
        native.restype = ct.c_int
        alpha, beta = ((ct.c_size_t * len(order))(*order) for order in (orders[0], orders[-1]))
        handle = ct.c_void_p()
        _native.check(self.library, native(
            self.handle, alpha, len(alpha), beta, len(beta), budget_bytes, ct.byref(handle),
        ))
        return _NativeFocalReference(self.library, handle)


@dataclass(frozen=True)
class FocalReference:
    """One converged DF-HF solution in the orbital basis declared by the request.

    Spin-major coefficients[:, AO, MO], Fock and density have one RHF or two UHF
    channels. The RHF density includes both electrons per occupied orbital.
    Energies are in Eh and forces are negative derivatives in Eh/Bohr.
    executed_backend identifies J/K execution. execution_mode describes the
    SCF solve, including host diagonalization in the focal-source fallback.
    one_electron_operator_identity is set when a FocalOneElectronOperator V
    entered the solve; hcore and fock then include V, and energy and forces
    include its expectation value and nuclear derivative.
    """

    energy: float
    forces: np.ndarray | None
    overlap: np.ndarray
    hcore: np.ndarray
    coefficients: np.ndarray
    orbital_energies: np.ndarray
    density: np.ndarray
    fock: np.ndarray
    occupied: tuple[int, ...]
    iterations: int
    executed_backend: Backend
    surface_id: str
    basis_id: str
    orbital_id: str
    jk_fit_id: str
    occupied_overlaps: tuple[float, ...] | None = None
    _native_owner: _NativeFocalReference | None = field(
        default=None, repr=False, compare=False
    )
    execution_mode: str | None = None
    frozen_frame: FrozenOccupiedFrame | None = None
    one_electron_operator_identity: bytes | None = None

    def _pair_spin_indices(self, request: FocalRequest) -> tuple[int, int]:
        """Map physical alpha/beta lines to the canonical orbital variables."""
        if (
            request.root_id == "rhf"
            and request.multiplicity == 1
            and len(self.occupied) == 1
        ):
            return (0, 0)
        if request.root_id == "uhf" and len(self.occupied) == 2:
            return (0, 1)
        raise ValueError("Pair request and canonical reference spin channels disagree")


def partition_focal_reference(
    request: FocalRequest, reference: FocalReference, budget_mib: int,
    *, additional_space: str | None = None,
) -> FocalReference:
    """Expose the selected frozen sets as contiguous prefixes to every consumer."""
    from ._f12_frozen_core import select_frozen_occupied_frame

    spaces = (request.correlation_space_id,)
    if additional_space is not None:
        spaces += (additional_space,)
    elif spaces == ("all-active",) and getattr(reference, "frozen_frame", None) is None:
        return reference
    existing = reference.frozen_frame
    if existing is not None and all(space in dict(existing.partitions) for space in spaces):
        return reference
    if request.backend == "cuda" and any(space in ("frozen-core", "frozen-core-spd", "cv-active") for space in spaces):
        from ._f12_ram_hygiene import disclose_host_assisted_stage

        disclose_host_assisted_stage(
            "frozen_core_selection", requested_backend=request.backend,
            detail="Spherical atomic HF and occupied core projections select the molecular core",
            scientific_contraction=False,
        )

    originals = tuple(tuple(range(occ)) for occ in reference.occupied)
    current = existing.occupied_order if existing is not None else originals
    inverse = tuple(np.argsort(order) for order in current)
    coefficients = tuple(
        c[:, :o] if order == old else c[:, inv]
        for c, o, order, old, inv in zip(
            reference.coefficients, reference.occupied, current, originals, inverse, strict=True
        )
    )
    orbital_energies = tuple(
        e[:o] if order == old else e[inv]
        for e, o, order, old, inv in zip(
            reference.orbital_energies, reference.occupied, current, originals, inverse, strict=True
        )
    )
    frame = select_frozen_occupied_frame(
        request.atoms, request.basis.orbital, reference.overlap, coefficients,
        orbital_energies, reference.occupied, *spaces,
    )
    if frame.occupied_order == current:
        return replace(reference, frozen_frame=frame)
    orders = tuple(
        tuple(int(inv[i]) for i in order)
        for inv, order in zip(inverse, frame.occupied_order, strict=True)
    )
    coeff = reference.coefficients.copy()
    energies = reference.orbital_energies.copy()
    for k, order in enumerate(orders):
        coeff[k, :, :len(order)] = reference.coefficients[k][:, order]
        energies[k, :len(order)] = reference.orbital_energies[k, order]
    coeff.setflags(write=False)
    energies.setflags(write=False)
    return replace(
        reference, coefficients=coeff, orbital_energies=energies, frozen_frame=frame,
        _native_owner=(reference._native_owner.permute_occupied(orders, budget_mib << 20)
                       if reference._native_owner is not None else None),
    )


@dataclass(frozen=True)
class FocalReferenceSeed:
    """Transport a converged determinant between geometries of one ordered molecule.

    The projected occupied orbitals initialize an independent target SCF. The
    smallest singular value of the source/target occupied overlap in every
    populated spin channel must meet minimum_overlap after convergence.
    """

    request: FocalRequest
    reference: FocalReference
    minimum_overlap: float = 0.99

    def __post_init__(self) -> None:
        req, ref = self.request, self.reference
        if (
            ref.surface_id != req.surface_id
            or ref.basis_id != req.basis.basis_id
            or ref.orbital_id != req.basis.orbital.identity
            or ref.jk_fit_id != req.basis.jk_fit.identity
        ):
            raise ValueError("Seed determinant and reference request identities differ")
        if isinstance(self.minimum_overlap, bool) or not 0 < self.minimum_overlap <= 1:
            raise ValueError("minimum_overlap must be in (0, 1]")

    def _project(
        self, request: FocalRequest, calculator: Calculator, budget: int
    ) -> tuple[np.ndarray, np.ndarray]:
        from .overlap import cross_overlap
        from .projection import project_occupied

        source, ref = self.request, self.reference
        if (
            source.root_id,
            source.charge,
            source.multiplicity,
            tuple(a.atomic_number for a in source.atoms),
        ) != (
            request.root_id,
            request.charge,
            request.multiplicity,
            tuple(a.atomic_number for a in request.atoms),
        ):
            raise ValueError(
                "Seed and target must have the same ordered nuclei, charge and spin reference"
            )
        if (ref.orbital_id, ref.jk_fit_id) != (
            request.basis.orbital.identity,
            request.basis.jk_fit.identity,
        ):
            raise ValueError("Seed and target require identical OBS and JKFit")
        options = {
            "charge": request.charge,
            "multiplicity": request.multiplicity,
            "maximum_bytes": budget,
        }
        cross = cross_overlap(
            calculator, calculator, request.atoms, source_atoms=source.atoms, **options
        )
        target = cross_overlap(calculator, calculator, request.atoms, **options)
        occupancy = 2 if request.root_id == "rhf" else 1
        spin_density = []
        for coeff, nocc in zip(ref.coefficients, ref.occupied, strict=True):
            if nocc:
                projected = project_occupied(
                    ref.overlap, target, cross, coeff[:, :nocc], occupation=occupancy
                )
                spin_density.append(projected.density)
            else:
                spin_density.append(np.zeros_like(target))
        return np.ascontiguousarray(spin_density).reshape(-1), cross

    def _checked_overlaps(
        self, cross: np.ndarray, coefficients: np.ndarray, occupied: tuple[int, ...]
    ) -> tuple[float, ...]:
        if occupied != self.reference.occupied:
            raise ValueError("Target SCF changed the seed spin occupations")
        overlaps = []
        for source, target, nocc in zip(
            self.reference.coefficients, coefficients, occupied, strict=True
        ):
            m = target[:, :nocc].T @ cross @ source[:, :nocc]
            overlaps.append(
                float(np.linalg.svd(m, compute_uv=False)[-1]) if nocc else 1.0
            )
        if not np.isfinite(overlaps).all() or min(overlaps) < self.minimum_overlap:
            raise ValueError(
                f"Target SCF changed occupied subspace: overlaps {overlaps}"
            )
        return tuple(overlaps)


def df_reference(
    request: FocalRequest,
    *,
    forces: bool = True,
    budget_mib: int = 512,
    seed: FocalReferenceSeed | None = None,
    initial_density: np.ndarray | None = None,
    x2c1e_mode: str = "none",
    x2c1e_speed_of_light: float = 0.0,
    one_electron_operator: FocalOneElectronOperator | None = None,
) -> FocalReference:
    """Solve canonical DF-RHF/DF-UHF using the declared OBS and JKFit.

    Use root_id="rhf" or "uhf" and optionally transport an occupied seed.
    Seed projection and the cross-geometry overlap check use host setup. Both J and K
    use the same Coulomb metric with relative cutoff 1e-10. A scalar ECP on
    the OBS uses native CUDA FP64 fitted HF on admitted hydrides, C/H monohalides,
    and Br/I-water systems.
    The JKFit supplies only Coulomb fitting functions. With forces=True
    the same solve also evaluates the reference's analytic nuclear forces.
    The CUDA path uses the native CUDA DF operator and derivative providers
    with host SCF control. Its fitted g-shell value and first-derivative routes
    cover general all-electron real-spherical RHF and UHF systems with explicit
    JKFit auxiliaries as well as the admitted scalar ECP halide domain. The
    budget limits detached output and native reference capacity separately and
    sets the CUDA DF provider workspace allowance.
    CPU DF integral scratch is additional. Results use public AO order.
    ``x2c1e_speed_of_light`` is in atomic units; 0 selects CODATA
    137.03599967994 and negative or non-finite values are rejected.
    A one_electron_operator V is added to the core Hamiltonian of the same
    solve on either backend. Its copy counts against the reference capacity,
    not the CUDA DF workspace. With forces=True its gradient is called once,
    after the final state, with the total density. It cannot be combined with
    x2c1e_mode, and native owner consumers that do not support it reject the
    returned reference.
    """
    if seed is not None and not isinstance(seed, FocalReferenceSeed):
        raise TypeError("seed must be a FocalReferenceSeed")
    if seed is not None and initial_density is not None:
        raise ValueError("df_reference accepts either seed or initial_density, not both")
    if request.backend not in ("cpu_reference", "cuda"):
        raise ValueError("DF focal reference requires an explicit CPU or CUDA backend")
    if request.root_id not in ("rhf", "uhf") or (
        request.root_id == "rhf" and request.multiplicity != 1
    ):
        raise ValueError(
            "DF focal reference requires a singlet rhf or a canonical uhf root"
        )
    if type(forces) is not bool:
        raise TypeError("forces must be Boolean")
    op = one_electron_operator
    if op is not None:
        if not isinstance(op, FocalOneElectronOperator):
            raise TypeError("one_electron_operator must be a FocalOneElectronOperator")
        if x2c1e_mode != "none":
            raise ValueError("a one-electron operator excludes x2c1e_mode in v1")
        if forces and op.gradient is None:
            raise ValueError("forces with a one-electron operator require its gradient")
    budget = (
        checked_integer(
            budget_mib, "reference budget in MiB", low=1, high=(2**63 - 1) >> 20
        )
        << 20
    )
    orb, jk = request.basis.orbital, request.basis.jk_fit
    for record in (orb, jk):
        if record.representation != "spherical":
            raise ValueError("DF focal reference requires real-spherical OBS and JKFit")
        if any(
            record.by_element[a.atomic_number].nuclear_charge != a.atomic_number
            for a in request.atoms
        ):
            raise NotImplementedError(
                "DF focal reference requires physical nuclear charges"
            )
    if any(jk.by_element[a.atomic_number].ecp_core_electrons for a in request.atoms):
        raise ValueError("the focal JKFit describes Coulomb fitting functions only")
    has_ecp = any(
        orb.by_element[a.atomic_number].ecp_core_electrons for a in request.atoms
    )
    if has_ecp and request.backend == "cuda":
        from .ecp import fitted_hf_ecp_domain

        if not fitted_hf_ecp_domain(
            request.root_id, orb, request.atoms, request.charge, request.multiplicity
        ):
            raise NotImplementedError(
                "focal scalar ECP requires the native CUDA fitted HF ECP domain"
            )

    from .calculator import Calculator

    cuda = request.backend == "cuda"
    calc = Calculator(
        method=request.root_id,
        basis=orb,
        auxiliary_basis=jk,
        density_fitting=request.backend,
        device="cuda" if cuda else "cpu",
        initial_guess=None,
        precision="fp64",
    )
    spin = 2 if request.root_id == "uhf" else 1
    natom = len(request.atoms)
    n = sum(
        (2 * shell.angular_momentum + 1) * len(shell.coefficients)
        for a in request.atoms
        for shell in orb.by_element[a.atomic_number].shells
    )
    nf = 3 * natom if forces else 0
    count = 3 + spin + (2 + 3 * spin) * n**2 + spin * n + nf
    if 8 * count > budget:
        raise MemoryError("DF focal reference output exceeds its numeric budget")
    if op is not None and op.matrix.shape != (n, n):
        raise ValueError(f"one-electron operator matrix must have shape {(n, n)}")
    direct_density: np.ndarray | None = None
    if initial_density is not None:
        raw_density = np.asarray(initial_density)
        allowed_shapes = (
            ((n, n), (1, n, n), (n * n,))
            if spin == 1
            else ((2, n, n), (2 * n * n,))
        )
        if (
            raw_density.dtype != np.float64
            or raw_density.shape not in allowed_shapes
            or not np.isfinite(raw_density).all()
        ):
            raise ValueError(
                f"initial_density must be a finite float64 array with shape in {allowed_shapes}"
            )
        direct_density = np.ascontiguousarray(raw_density, dtype=np.float64).ravel()
    with ExitStack() as owners:
        owners.callback(calc.clear_cache)
        lib = calc._library
        has_seed = seed is not None or direct_density is not None
        name = (
            "generativeqc_focal_df_reference_v1"
            if not has_seed
            else "generativeqc_focal_df_reference_seeded_v1"
        )
        owned = getattr(lib, "generativeqc_focal_df_reference_owned_v1", None)
        if op is not None:
            name = "generativeqc_focal_df_reference_operator_v1"
            owned = getattr(lib, name, None)
            if owned is None:
                raise RuntimeError(f"the native library lacks {name}")
        native = owned if owned is not None else getattr(lib, name, None)
        if native is None:
            raise RuntimeError(f"the native library lacks {name}")
        array = np.ctypeslib.ndpointer(np.float64, ndim=1, flags="C_CONTIGUOUS")
        signature = [ct.c_void_p] * 3 + [ct.c_int, ct.c_int, ct.c_size_t]
        if owned is not None:
            signature.extend([ct.c_void_p, ct.c_size_t])
        elif has_seed:
            signature.extend([array, ct.c_size_t])
        if op is not None:
            signature.append(ct.POINTER(_OneElectronOperatorV1))
        signature.extend([array, ct.c_size_t])
        if owned is not None:
            signature.append(ct.POINTER(ct.c_void_p))
        native.argtypes = signature
        native.restype = ct.c_int
        if cuda or not has_ecp:
            calc._preflight_hf_basis(request.atoms, compute_forces=forces)
        ctx = ct.c_void_p()
        _native.check(
            lib,
            lib.generativeqc_context_create(
                ct.byref(calc._context_descriptor()), ct.byref(ctx)
            ),
        )
        owners.callback(lib.generativeqc_context_destroy, ctx)
        geometry = (ctx, request.atoms, request.charge, request.multiplicity)
        system = calc._create_native_system(*geometry)
        owners.callback(lib.generativeqc_system_destroy, system)
        if x2c1e_mode != "none":
            mode_map = {"none": 0, "dlu1e": 1, "global1e": 2, "dlu_local_r": 3}
            if x2c1e_mode not in mode_map:
                raise ValueError(f"unsupported x2c1e_mode {x2c1e_mode!r}")
            _native.check(
                lib,
                lib.generativeqc_system_set_x2c1e_v1(
                    ctx,
                    system,
                    ct.c_uint32(mode_map[x2c1e_mode]),
                    ct.c_double(float(x2c1e_speed_of_light)),
                ),
                context=ctx,
            )
        auxiliary = calc._create_native_system(*geometry, jk)
        owners.callback(lib.generativeqc_system_destroy, auxiliary)
        handle = ct.c_void_p()
        native_owner = None
        arguments = (None, 0) if owned is not None else ()
        if seed is not None:
            density, cross = seed._project(request, calc, budget)
            arguments = (
                density.ctypes.data if owned is not None else density,
                density.size,
            )
        elif direct_density is not None:
            density = direct_density
            arguments = (
                density.ctypes.data if owned is not None else density,
                density.size,
            )
        failures: list[BaseException] = []
        operator_arguments: tuple[object, ...] = ()
        if op is not None:
            descriptor, keepalive = _operator_descriptor(op, natom, failures)
            operator_arguments = (ct.byref(descriptor),)
        raw = np.empty(count)
        status = native(
            ctx,
            system,
            auxiliary,
            spin,
            forces,
            budget,
            *arguments,
            *operator_arguments,
            raw,
            count,
            *((ct.byref(handle),) if owned is not None else ()),
        )
        if owned is not None and handle.value:
            native_owner = _NativeFocalReference(lib, handle)
        if failures:
            try:
                _native.check(lib, status, context=ctx)
            except RuntimeError as native_error:
                raise failures[0] from native_error
            raise RuntimeError(
                "the native focal reference ignored a failed operator gradient"
            ) from failures[0]
        _native.check(lib, status, context=ctx)
        if owned is not None and native_owner is None:
            raise RuntimeError("The focal DF solve returned no native reference")
        if op is not None:
            del keepalive
            query = lib.generativeqc_focal_reference_operator_identity_v1
            query.argtypes = [
                ct.c_void_p,
                ct.POINTER(ct.c_int),
                ct.POINTER(ct.c_uint8),
                ct.c_size_t,
            ]
            query.restype = ct.c_int
            present, recorded = ct.c_int(), (ct.c_uint8 * 32)()
            _native.check(lib, query(handle, ct.byref(present), recorded, 32))
            if present.value != 1 or bytes(recorded) != op.identity:
                raise RuntimeError(
                    "the native focal reference lost its one-electron operator identity"
                )
    if not np.isfinite(raw).all() or raw[2] != (
        _native.BACKEND_CUDA if cuda else _native.BACKEND_CPU_REFERENCE
    ):
        raise RuntimeError(
            "native DF reference returned nonfinite data or used another backend"
        )
    raw.setflags(write=False)
    energy, iterations = raw[:2]
    occupied = tuple(int(v) for v in raw[3 : 3 + spin])
    off = 3 + spin
    overlap, hcore = raw[off : off + 2 * n**2].reshape(2, n, n)
    off += 2 * n**2
    extent = spin * (3 * n**2 + n)
    channels = raw[off : off + extent].reshape(spin, 3 * n**2 + n)
    coeff, density, fock = (
        channels[:, : 3 * n**2].reshape(spin, 3, n, n).transpose(1, 0, 2, 3)
    )
    return FocalReference(
        float(energy),
        raw[-nf:].reshape(natom, 3) if forces else None,
        overlap,
        hcore,
        coeff,
        channels[:, 3 * n**2 :],
        density,
        fock,
        occupied,
        int(iterations),
        request.backend,
        request.surface_id,
        request.basis.basis_id,
        orb.identity,
        jk.identity,
        seed._checked_overlaps(cross, coeff, occupied) if seed is not None else None,
        native_owner,
        execution_mode="native",
        one_electron_operator_identity=None if op is None else op.identity,
    )


def reference_diagnostics(reference: FocalReference) -> dict[str, float | None]:
    """Compute zero-iteration SCF diagnostics (HOMO/LUMO, <S^2>, spin contamination)."""
    n_channels = len(reference.occupied)
    if n_channels == 1:
        nocc = int(reference.occupied[0])
        eps = np.asarray(reference.orbital_energies[0], dtype=np.float64)
        homo = float(np.max(eps[:nocc])) if nocc > 0 else None
        lumo = float(np.min(eps[nocc:])) if nocc < eps.size else None
        return {
            "homo_energy_hartree": homo,
            "homo_alpha_hartree": homo,
            "homo_beta_hartree": homo,
            "lumo_energy_hartree": lumo,
            "s_squared": 0.0,
            "s_squared_exact": 0.0,
            "spin_contamination": 0.0,
        }
    na, nb = int(reference.occupied[0]), int(reference.occupied[1])
    eps_a = np.asarray(reference.orbital_energies[0], dtype=np.float64)
    eps_b = np.asarray(reference.orbital_energies[1], dtype=np.float64)
    homo_a = float(np.max(eps_a[:na])) if na > 0 else None
    homo_b = float(np.max(eps_b[:nb])) if nb > 0 else None
    homos = [v for v in (homo_a, homo_b) if v is not None]
    homo = max(homos) if homos else None
    lumos = []
    if na < eps_a.size:
        lumos.append(float(np.min(eps_a[na:])))
    if nb < eps_b.size:
        lumos.append(float(np.min(eps_b[nb:])))
    lumo = min(lumos) if lumos else None
    sz = 0.5 * (na - nb)
    s2_exact = sz * (sz + 1.0)
    if na > 0 and nb > 0:
        ca = np.asarray(reference.coefficients[0, :, :na], dtype=np.float64)
        cb = np.asarray(reference.coefficients[1, :, :nb], dtype=np.float64)
        ov = np.asarray(reference.overlap, dtype=np.float64)
        sab = ca.T @ ov @ cb
        contam = max(0.0, float(min(na, nb) - float(np.sum(sab * sab))))
    else:
        contam = 0.0
    return {
        "homo_energy_hartree": homo,
        "homo_alpha_hartree": homo_a,
        "homo_beta_hartree": homo_b,
        "lumo_energy_hartree": lumo,
        "s_squared": float(s2_exact + contam),
        "s_squared_exact": float(s2_exact),
        "spin_contamination": float(contam),
    }


def project_reference_density_across_bases(
    source_request: FocalRequest,
    source_reference: FocalReference,
    target_request: FocalRequest,
    *,
    budget_mib: int = 512,
) -> tuple[np.ndarray, float]:
    """Project a converged occupied subspace onto a different OBS/JKFit at the same geometry.

    Returns ``(initial_density, max_projection_residual)`` suitable for passing as
    ``initial_density`` to ``df_reference(target_request, ...)``. Unlike
    ``FocalReferenceSeed``, this helper explicitly supports cross-basis warm-start
    transport (e.g. ha-D-F12 -> ha-T-F12 / ha-Q-F12 / ord-ha-D,T / ha-pwCVTZ / x2c-TZVPall)
    without modifying same-basis displacement continuation semantics.
    """
    from .calculator import Calculator
    from .overlap import cross_overlap
    from .projection import project_occupied

    if (
        source_request.root_id,
        source_request.charge,
        source_request.multiplicity,
        tuple(a.atomic_number for a in source_request.atoms),
    ) != (
        target_request.root_id,
        target_request.charge,
        target_request.multiplicity,
        tuple(a.atomic_number for a in target_request.atoms),
    ):
        raise ValueError(
            "Cross-basis projection requires matching ordered nuclei, charge, multiplicity, and root_id"
        )
    src_orb = source_request.basis.orbital
    tgt_orb = target_request.basis.orbital
    if src_orb.representation != "spherical" or tgt_orb.representation != "spherical":
        raise ValueError("Cross-basis projection requires real-spherical orbital bases")
    budget = (
        checked_integer(
            budget_mib, "projection budget in MiB", low=1, high=(2**63 - 1) >> 20
        )
        << 20
    )
    src_calc = Calculator(
        method=source_request.root_id,
        basis=src_orb,
        auxiliary_basis=source_request.basis.jk_fit,
        density_fitting="cpu_reference",
        device="cpu",
        initial_guess=None,
        precision="fp64",
    )
    tgt_calc = Calculator(
        method=target_request.root_id,
        basis=tgt_orb,
        auxiliary_basis=target_request.basis.jk_fit,
        density_fitting="cpu_reference",
        device="cpu",
        initial_guess=None,
        precision="fp64",
    )
    try:
        options = {
            "charge": target_request.charge,
            "multiplicity": target_request.multiplicity,
            "maximum_bytes": budget,
        }
        cross = cross_overlap(
            tgt_calc, src_calc, target_request.atoms, source_atoms=source_request.atoms, **options
        )
        target_ov = cross_overlap(tgt_calc, tgt_calc, target_request.atoms, **options)
        occupancy = 2 if target_request.root_id == "rhf" else 1
        spin_densities = []
        max_residual = 0.0
        for coeff, nocc in zip(
            source_reference.coefficients, source_reference.occupied, strict=True
        ):
            if nocc:
                projected = project_occupied(
                    source_reference.overlap,
                    target_ov,
                    cross,
                    coeff[:, :nocc],
                    occupation=occupancy,
                )
                spin_densities.append(np.asarray(projected.density, dtype=np.float64))
                max_residual = max(
                    max_residual, float(projected.diagnostics.projection_residual)
                )
            else:
                spin_densities.append(np.zeros_like(target_ov, dtype=np.float64))
    finally:
        src_calc.clear_cache()
        tgt_calc.clear_cache()
    if len(spin_densities) == 1:
        return np.ascontiguousarray(spin_densities[0], dtype=np.float64), max_residual
    return np.ascontiguousarray(np.stack(spin_densities, axis=0), dtype=np.float64), max_residual


def diagnose_rhf_external_stability(
    request: FocalRequest,
    reference: FocalReference,
    *,
    budget_mib: int = 512,
    perturbation: float = 0.05,
    energy_tolerance: float = 1e-6,
) -> dict[str, float | bool | str | None]:
    """Read-only RHF->UHF external stability diagnostic; never switches the RHF reference.

    Perturbs the converged closed-shell RHF HOMO/LUMO pair asymmetrically in alpha/beta
    channels to probe for a lower-energy broken-symmetry UHF determinant, returning
    diagnostic flags only.
    """
    if request.root_id != "rhf" or request.multiplicity != 1 or len(reference.occupied) != 1:
        return {
            "checked": False,
            "external_stable": None,
            "energy_lowering_hartree": 0.0,
            "bs_uhf_spin_contamination": None,
            "status": "not_closed_shell_rhf",
        }
    nocc = int(reference.occupied[0])
    c = np.asarray(reference.coefficients[0], dtype=np.float64)
    nbf = c.shape[0]
    if nocc <= 0 or nocc >= nbf:
        return {
            "checked": True,
            "external_stable": True,
            "energy_lowering_hartree": 0.0,
            "bs_uhf_spin_contamination": 0.0,
            "status": "no_virtual_space",
        }
    eps = np.asarray(reference.orbital_energies[0], dtype=np.float64)
    homo_idx = int(np.argmax(eps[:nocc]))
    lumo_idx = int(nocc + np.argmin(eps[nocc:]))
    theta = float(perturbation)
    ct, st = float(np.cos(theta)), float(np.sin(theta))
    ca = c[:, :nocc].copy()
    cb = c[:, :nocc].copy()
    h_vec = c[:, homo_idx]
    l_vec = c[:, lumo_idx]
    ca[:, homo_idx] = ct * h_vec + st * l_vec
    cb[:, homo_idx] = ct * h_vec - st * l_vec
    seed_density = np.stack([ca @ ca.T, cb @ cb.T], axis=0)
    uhf_req = replace(request, root_id="uhf")
    try:
        uhf_ref = df_reference(
            uhf_req,
            forces=False,
            budget_mib=budget_mib,
            initial_density=seed_density,
        )
    except Exception as exc:
        return {
            "checked": False,
            "external_stable": None,
            "energy_lowering_hartree": None,
            "bs_uhf_spin_contamination": None,
            "status": f"probe_failed:{type(exc).__name__}",
        }
    lowering = float(reference.energy - uhf_ref.energy)
    diag = reference_diagnostics(uhf_ref)
    unstable = lowering > float(energy_tolerance)
    return {
        "checked": True,
        "external_stable": not unstable,
        "energy_lowering_hartree": max(0.0, lowering),
        "bs_uhf_spin_contamination": diag["spin_contamination"],
        "status": "external_rhf_to_uhf_unstable" if unstable else "stable",
    }


def df_reference_warm_started(
    request: FocalRequest,
    *,
    forces: bool = True,
    budget_mib: int = 512,
    warm_source: tuple[FocalRequest, FocalReference] | None = None,
    dual_guess: bool = False,
) -> FocalReference:
    """Solve canonical DF-HF with optional cross-basis projection warm-start and safe fallback.

    If ``warm_source=(src_request, src_reference)`` is provided, projects the converged
    occupied subspace onto ``request`` as ``initial_density``; if projection is ineligible
    or the warm-started solve fails to converge, safely falls back to a fresh default solve
    (which still runs native RHF/UHF internal stability verification and downhill restarts).
    When ``warm_source is None`` and ``dual_guess=True``, also tries a core-Hamiltonian
    diagonalization initial density and retains the lower-energy internally stable determinant.
    """
    if warm_source is not None:
        src_req, src_ref = warm_source
        try:
            projected_density, _ = project_reference_density_across_bases(
                src_req, src_ref, request, budget_mib=budget_mib
            )
            return df_reference(
                request,
                forces=forces,
                budget_mib=budget_mib,
                initial_density=projected_density,
            )
        except Exception:
            pass
    primary = df_reference(request, forces=forces, budget_mib=budget_mib)
    if not dual_guess or warm_source is not None:
        return primary
    # Alternate core-Hamiltonian density guess to break SAD/Huckel basin traps on base cardinal.
    try:
        ov = np.asarray(primary.overlap, dtype=np.float64)
        hc = np.asarray(primary.hcore, dtype=np.float64)
        evals_s, evecs_s = np.linalg.eigh(0.5 * (ov + ov.T))
        keep = evals_s > 1e-10 * max(1.0, float(evals_s[-1]))
        x = evecs_s[:, keep] * (evals_s[keep] ** -0.5)
        _, c_orth = np.linalg.eigh(x.T @ (0.5 * (hc + hc.T)) @ x)
        c_core = x @ c_orth
        if len(primary.occupied) == 1:
            nocc = int(primary.occupied[0])
            core_density = 2.0 * (c_core[:, :nocc] @ c_core[:, :nocc].T)
        else:
            na, nb = int(primary.occupied[0]), int(primary.occupied[1])
            da = c_core[:, :na] @ c_core[:, :na].T if na > 0 else np.zeros_like(ov)
            db = c_core[:, :nb] @ c_core[:, :nb].T if nb > 0 else np.zeros_like(ov)
            core_density = np.stack([da, db], axis=0)
        alt = df_reference(
            request,
            forces=forces,
            budget_mib=budget_mib,
            initial_density=np.ascontiguousarray(core_density, dtype=np.float64),
        )
        if alt.energy < primary.energy - 1e-7:
            return alt
    except Exception:
        pass
    return primary


