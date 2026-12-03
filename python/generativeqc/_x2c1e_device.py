"""Device route of the pure additive Delta-SR (DF-HF and DF-MP2) on the focal DF building blocks.

Both states solve DF-HF without forces on the focal backend; the SR state adds the retained
X2C-1e Delta h as a one-electron operator. Each state then supplies uncontracted nuclear
weights of its DF-HF energy and of its single-space DF-MP2 correlation energy through the AOT
DF-MP2 kernels. Signed in-place sums of the SR and NR weights are contracted once per reported
force against the shared one-electron Jacobians and DF derivative integrals. The Delta h
adjoint runs on a CPU thread with its own native context while the device works.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from inspect import signature
from math import fsum
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from ._f12_frozen_core import (
    FROZEN_CORE_DEFINITION_VERSION,
    FrozenOccupiedFrame,
    select_frozen_occupied_frame,
)
from ._x2c1e import (
    DELTA_SR_WORK_COUNTS,
    DeltaSrResult,
    X2c1eModeName,
    X2c1eState,
    _ao_count,
)
from .elements import checked_integer

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from ._api_types import Atom
    from ._f12_cv_dfmp2_native import DeltaCVNativeBindings
    from ._f12_focal_molecular import MolecularFocalProvider
    from ._f12_focal_reference import FocalReference
    from ._f12_focal_ump2 import FocalCoulombSource
    from .basis import BasisSet
    from .experimental.f12_focal import FocalRequest


class DeltaSrDeviceRefusal(MemoryError):
    """The device route declined a Delta-SR evaluation for host or device capacity."""


class DeltaSrScfNotConverged(RuntimeError):
    """A device DF-HF solve of one Delta-SR state did not converge."""

    def __init__(self, state: str, detail: str) -> None:
        super().__init__(f"{state}: {detail}")
        self.state = state


@dataclass(frozen=True)
class DeltaSrDevice:
    """Placement and failure policy of evaluate_delta_sr(backend="cuda").

    provider supplies the focal shell, metric/response and canonical libraries and the numeric
    budget; its reference_seed is not used. focal_backend="cpu_reference" runs the same
    orchestration on the host reference kernels and serves validation only.
    capacity_fallback="cpu" answers a capacity refusal with the host route in this process;
    "raise" leaves the refusal to the caller, for example a spawned CPU helper.
    scf_failure="cpu" answers a non-converged device SCF the same way and is for development
    runs only. host_bytes_limit replaces the available host bytes in the device precheck.
    """

    provider: MolecularFocalProvider
    focal_backend: Literal["cuda", "cpu_reference"] = "cuda"
    capacity_fallback: Literal["cpu", "raise"] = "cpu"
    scf_failure: Literal["raise", "cpu"] = "raise"
    host_bytes_limit: int | None = None

    def __post_init__(self) -> None:
        if self.focal_backend not in ("cuda", "cpu_reference"):
            raise ValueError("focal_backend must be 'cuda' or 'cpu_reference'")
        if self.capacity_fallback not in ("cpu", "raise"):
            raise ValueError("capacity_fallback must be 'cpu' or 'raise'")
        if self.scf_failure not in ("raise", "cpu"):
            raise ValueError("scf_failure must be 'raise' or 'cpu'")
        if self.host_bytes_limit is not None:
            checked_integer(
                self.host_bytes_limit, "host byte limit", low=0, high=2**63 - 1
            )


def _read_int(path: str) -> int | None:
    try:
        with open(path, encoding="ascii") as handle:
            text = handle.read().strip()
    except OSError:
        return None
    return int(text) if text.isdigit() else None


def _cgroup_headroom() -> int | None:
    for limit_path, usage_path, stat_path, inactive_key in (
        (
            "/sys/fs/cgroup/memory.max",
            "/sys/fs/cgroup/memory.current",
            "/sys/fs/cgroup/memory.stat",
            "inactive_file",
        ),
        (
            "/sys/fs/cgroup/memory/memory.limit_in_bytes",
            "/sys/fs/cgroup/memory/memory.usage_in_bytes",
            "/sys/fs/cgroup/memory/memory.stat",
            "total_inactive_file",
        ),
    ):
        limit = _read_int(limit_path)
        usage = _read_int(usage_path)
        if limit is None or usage is None or limit >= 1 << 60:
            continue
        inactive = 0
        try:
            with open(stat_path, encoding="ascii") as handle:
                for line in handle:
                    key, _, value = line.partition(" ")
                    if key == inactive_key:
                        inactive = int(value)
                        break
        except (OSError, ValueError):
            inactive = 0
        return max(0, limit - max(0, usage - inactive))
    return None


def available_host_bytes() -> int:
    """Host bytes this process may still allocate: MemAvailable bounded by the cgroup headroom."""
    candidates = []
    try:
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    candidates.append(int(line.split()[1]) << 10)
                    break
    except (OSError, ValueError):
        candidates.append(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    headroom = _cgroup_headroom()
    if headroom is not None:
        candidates.append(headroom)
    return min(candidates)


def device_route_host_bytes(
    nbf: int,
    naux_jk: int,
    naux_mp2: int,
    *,
    natom: int,
    nocc: tuple[int, int],
    frozen: tuple[int, int],
    unrestricted: bool,
    same_fit: bool,
) -> dict[str, int]:
    """Upper bounds of the host bytes the device route holds at once, with and without forces.

    With forces the JKFit panel, the MO DF tensors of one state, the HF and correlation
    accumulators and one transient weight are resident together, beside the dense
    one-electron Jacobians and the MP2Fit factors and their cotangents.
    """
    spins = 2 if unrestricted else 1
    panel = 8 * nbf * nbf * naux_jk
    mp2_panel = 0 if same_fit else 8 * nbf * nbf * naux_mp2
    factors = (
        16
        * naux_mp2
        * sum(
            (o - f) * (nbf - o)
            for o, f in zip(nocc[:spins], frozen[:spins], strict=True)
        )
    )
    reserve = 256 << 20
    jacobians = 24 * (1 + 3 * natom) * nbf * nbf
    return {
        "energies": panel + mp2_panel + factors + reserve,
        "forces": (4 + spins) * panel + 3 * mp2_panel + factors + jacobians + reserve,
    }


_CAPACITY_STATUS = re.compile(r"GENERATIVEQC error (7|10):|failed with status 4$")
_SCF_STATUS = "GENERATIVEQC error 4:"


@contextmanager
def _stage(name: str, *, scf: bool = False) -> Iterator[None]:
    """Map capacity and SCF failures of one stage to the typed Delta-SR device errors."""
    try:
        yield
    except (DeltaSrDeviceRefusal, DeltaSrScfNotConverged):
        raise
    except MemoryError as exc:
        raise DeltaSrDeviceRefusal(f"{name}: {exc}") from exc
    except RuntimeError as exc:
        text = str(exc)
        if _CAPACITY_STATUS.search(text):
            raise DeltaSrDeviceRefusal(f"{name}: {text}") from exc
        if scf and text.startswith(_SCF_STATUS):
            raise DeltaSrScfNotConverged(name, text) from exc
        raise


class _X2cThread:
    """Own one X2C-1e state on a dedicated CPU thread with its own native context."""

    def __init__(
        self,
        atoms: Sequence[Atom],
        basis: BasisSet,
        *,
        mode: X2c1eModeName,
        speed_of_light: float,
        charge: int,
        multiplicity: int,
    ) -> None:
        self._pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="gqc-delta-sr-x2c"
        )
        self._state: X2c1eState | None = None
        self.adjoint_s = 0.0
        self.delta_h = self._pool.submit(
            self._build, atoms, basis, mode, speed_of_light, charge, multiplicity
        )

    def _build(
        self,
        atoms: Sequence[Atom],
        basis: BasisSet,
        mode: X2c1eModeName,
        speed_of_light: float,
        charge: int,
        multiplicity: int,
    ) -> tuple[np.ndarray, dict[str, int], float]:
        start = time.perf_counter()
        self._state = X2c1eState(
            atoms,
            basis,
            mode=mode,
            speed_of_light=speed_of_light,
            charge=charge,
            multiplicity=multiplicity,
        )
        delta = self._state.hcore(delta_only=True)
        return delta, self._state.info(), time.perf_counter() - start

    def _adjoint(self, weights: np.ndarray) -> np.ndarray:
        assert self._state is not None
        start = time.perf_counter()
        try:
            return self._state.weighted_gradient(weights, delta_only=True)
        finally:
            self.adjoint_s += time.perf_counter() - start

    def adjoint(self, weights: np.ndarray) -> Future[np.ndarray]:
        """Queue +d/dR Tr(W Delta h) after the state build."""
        return self._pool.submit(self._adjoint, np.array(weights, dtype=np.float64))

    def close(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)
        if self._state is not None:
            self._state.close()
            self._state = None


def _request(
    atoms: Sequence[Atom],
    orbital_basis: BasisSet,
    jk_fit_basis: BasisSet,
    mp2_fit_basis: BasisSet,
    *,
    unrestricted: bool,
    charge: int,
    multiplicity: int,
    correlation_space: str,
    backend: str,
) -> FocalRequest:
    from ._f12_focal_cv import conventional_mp2_request
    from .experimental.f12_focal import FocalBasis

    # The conventional DF-MP2 building blocks read no cardinal number.
    basis = FocalBasis(
        2, "delta-sr-x2c1e", orbital_basis, jk_fit=jk_fit_basis, mp2_fit=mp2_fit_basis
    )
    return conventional_mp2_request(
        atoms,
        basis,
        root_id="uhf" if unrestricted else "rhf",
        correlation_space_id=correlation_space,
        charge=charge,
        multiplicity=multiplicity,
        backend=backend,
        protocol_id="delta-sr-x2c1e",
    )


def _operator_identity(
    request: FocalRequest, mode: str, speed_of_light: float, delta_h: np.ndarray
) -> bytes:
    definition = {
        "operator": "x2c1e-delta-h",
        "mode": mode,
        "speed_of_light": float(speed_of_light).hex(),
        "surface_id": request.surface_id,
        "orbital_id": request.basis.orbital.identity,
    }
    digest = hashlib.sha256(json.dumps(definition, sort_keys=True).encode())
    digest.update(np.ascontiguousarray(delta_h, dtype=np.float64).tobytes())
    return digest.digest()


class DfWeights:
    """Signed in-place sums of uncontracted nuclear weights; a first term is adopted, not copied.

    Keys: overlap and hcore (nbf, nbf), jk_three_center (naux, nbf, nbf), jk_metric (naux, naux),
    and mp2_three_center/mp2_metric when the MP2Fit differs from the JKFit.
    """

    def __init__(self) -> None:
        self.terms: dict[str, np.ndarray] = {}

    def add(self, key: str, value: np.ndarray, sign: float) -> None:
        current = self.terms.get(key)
        if current is None:
            self.terms[key] = value if sign > 0 else np.negative(value, out=value)
        elif sign > 0:
            np.add(current, value, out=current)
        else:
            np.subtract(current, value, out=current)

    def absorb(self, other: DfWeights) -> None:
        for key, value in other.terms.items():
            self.add(key, value, 1.0)
        other.terms = {}


def _spin_occupations(
    ref: FocalReference,
) -> tuple[bool, tuple[int, int], tuple[int, int]]:
    restricted = len(ref.occupied) == 1
    occs = (
        (ref.occupied[0], ref.occupied[0])
        if restricted
        else (ref.occupied[0], ref.occupied[1])
    )
    return restricted, occs, ((0, 0) if restricted else (0, 1))


def df_hf_weights(
    aot: DeltaCVNativeBindings,
    ref: FocalReference,
    jk_src: FocalCoulombSource,
    out: DfWeights,
    sign: float,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray | None], float]:
    """Add sign times the nuclear weights of the DF-HF electronic energy of ref to out.

    Returns the hcore weight (the total density), the MO DF tensors of ref for its correlation
    weights, and the largest deviation of the JKFit Fock from the canonical orbital energies.
    """
    restricted, occs, _ = _spin_occupations(ref)
    n = ref.hcore.shape[0]
    ca = np.ascontiguousarray(ref.coefficients[0])
    cb = None if restricted else np.ascontiguousarray(ref.coefficients[1])
    df_a, df_b, fock_a, fock_b = aot.run_jk_mo_fock_fwd(
        jk_src.three_center,
        ref.hcore,
        jk_src.whitener,
        ca,
        cb,
        occs[0],
        occs[1],
        restricted=restricted,
    )
    focks = (fock_a,) if restricted else (fock_a, fock_b)
    deviation = max(
        float(np.max(np.abs(f - np.diag(e))))
        for f, e in zip(focks, ref.orbital_energies, strict=True)
    )
    if deviation > 2e-8:
        raise ValueError("JKFit does not reproduce the canonical physical HF Fock")
    scale = 2.0 if restricted else 1.0
    half = []
    for o in occs[: 1 if restricted else 2]:
        p = np.zeros((n, n), dtype=np.float64)
        p[np.arange(o), np.arange(o)] = 0.5
        half.append(p)
    zero = np.zeros((n, n), dtype=np.float64)
    _, _, bar_dr, bar_dj = aot.run_nuclear_source_weights(
        jk_src.whitener,
        ca,
        cb,
        df_a,
        df_b,
        half[0],
        None if restricted else half[1],
        zero,
        None if restricted else zero,
        occs[0],
        occs[1],
        restricted=restricted,
    )
    density = np.zeros((n, n), dtype=np.float64)
    energy_weighted = np.zeros((n, n), dtype=np.float64)
    for coeff, eps, o in zip(
        ref.coefficients, ref.orbital_energies, occs, strict=False
    ):
        co = coeff[:, :o]
        density += scale * (co @ co.T)
        energy_weighted += scale * ((co * eps[:o]) @ co.T)
    density = 0.5 * (density + density.T)
    out.add("overlap", -0.5 * (energy_weighted + energy_weighted.T), sign)
    out.add("hcore", density.copy(), sign)
    out.add("jk_three_center", bar_dr, sign)
    out.add("jk_metric", bar_dj, sign)
    return density, (df_a, df_b), deviation


def _mp2_factors(
    aot: DeltaCVNativeBindings,
    mp2_src: FocalCoulombSource,
    ref: FocalReference,
    frozen: tuple[int, int],
) -> dict[int, tuple[np.ndarray, np.ndarray, int, np.ndarray]]:
    restricted, occs, idx = _spin_occupations(ref)
    q, n, _ = mp2_src.three_center.shape
    q_chunk = max(1, min(q, 50_000_000 // max(1, n * n)))
    factors = {}
    for s in (0,) if restricted else (0, 1):
        o, f = occs[s], frozen[s]
        if o - f > 0:
            coeff = ref.coefficients[idx[s]]
            co = np.ascontiguousarray(coeff[:, f:o])
            cv = np.ascontiguousarray(coeff[:, o:])
            b = aot.run_mp2_factors_fwd(
                mp2_src.three_center, mp2_src.whitener, co, cv, q_chunk=q_chunk
            )
            factors[s] = (co, cv, q_chunk, b)
    return factors


def _mp2_pairs(
    aot: DeltaCVNativeBindings,
    ref: FocalReference,
    frozen: tuple[int, int],
    factors: dict[int, tuple[np.ndarray, np.ndarray, int, np.ndarray]],
    *,
    need_cotangents: bool,
) -> tuple[float, tuple[Any, ...]]:
    """Return the correlation energy of the occupied space above frozen and its cotangents.

    Shifting the frozen-core partition of the Delta-CV pair kernel by every active orbital
    leaves an empty frozen-core space, so the cotangents are those of this energy alone.
    """
    restricted, occs, idx = _spin_occupations(ref)
    n = ref.hcore.shape[0]
    act = (occs[0] - frozen[0], occs[1] - frozen[1])
    eps = [ref.orbital_energies[k] for k in idx]
    eo = [
        np.ascontiguousarray(e[f:o]) for e, f, o in zip(eps, frozen, occs, strict=True)
    ]
    ev = [np.ascontiguousarray(e[o:]) for e, o in zip(eps, occs, strict=True)]
    va, vb = n - occs[0], n - occs[1]
    max_ol = max(act[0], act[1], 1)
    max_vv = max(va * va, va * vb, vb * vb, 1)
    cv_e, fc_e, *cotangents = aot.run_mp2_pairs(
        restricted=restricted,
        need_cotangents=need_cotangents,
        B_a=factors[0][3] if 0 in factors else None,
        B_b=None if restricted else (factors[1][3] if 1 in factors else None),
        eo_a=eo[0],
        eo_b=None if restricted else eo[1],
        ev_a=ev[0],
        ev_b=None if restricted else ev[1],
        sh_a=act[0],
        sh_b=act[1],
        tile_limit=max(1, 40_000_000 // (max_ol * max_vv)),
    )
    if any(fc_e):
        raise RuntimeError(
            "the single-space DF-MP2 pair kernel kept a frozen-core energy"
        )
    return fsum(cv_e), tuple(cotangents)


def df_mp2_correlation_energy(
    aot: DeltaCVNativeBindings,
    ref: FocalReference,
    mp2_src: FocalCoulombSource,
    frozen: tuple[int, int],
) -> float:
    """DF-MP2 correlation energy of ref with frozen (alpha, beta) occupied orbitals."""
    return _mp2_pairs(
        aot, ref, frozen, _mp2_factors(aot, mp2_src, ref, frozen), need_cotangents=False
    )[0]


def df_mp2_correlation_weights(
    aot: DeltaCVNativeBindings,
    ref: FocalReference,
    jk_src: FocalCoulombSource,
    mp2_src: FocalCoulombSource,
    df: tuple[np.ndarray, np.ndarray | None],
    frozen: tuple[int, int],
    out: DfWeights,
    sign: float,
    *,
    same_fit: bool,
    cuda: bool,
    budget_mib: int,
    canonical_library: Any,
) -> tuple[float, np.ndarray, dict[str, Any]]:
    """Add sign times the relaxed nuclear weights of the DF-MP2 correlation energy of ref.

    The weights include the DF-HF orbital response, solved matrix-free with the MO DF
    tensors df of ref. Returns the energy, its hcore weight and response diagnostics.
    """
    from scipy.sparse.linalg import LinearOperator, minres

    from ._canonical_frame import canonical_frame_seed
    from ._f12_focal_increment import _canonical_occupied_virtual_blocks

    restricted, occs, idx = _spin_occupations(ref)
    n = ref.hcore.shape[0]
    spins = ("alpha", "beta")
    factors = _mp2_factors(aot, mp2_src, ref, frozen)
    e_corr, cotangents = _mp2_pairs(aot, ref, frozen, factors, need_cotangents=True)
    bar_ba, bar_bb, bar_fo_a, bar_fo_b, bar_fv_a, bar_fv_b = cotangents
    seeds = {s: np.zeros((n, n), dtype=np.float64) for s in spins}
    for k, (fo, fv) in enumerate(((bar_fo_a, bar_fv_a), (bar_fo_b, bar_fv_b))):
        targets = spins if restricted else (spins[k],)
        if restricted and k:
            break
        f, o = frozen[k], occs[k]
        for spin in targets:
            if fo is not None:
                seeds[spin][f:o, f:o] = fo
            if fv is not None:
                seeds[spin][o:, o:] = fv
    bars = {0: bar_ba, 1: bar_bb}
    cbar = np.zeros_like(ref.coefficients)
    raw_key, metric_key = (
        ("jk_three_center", "jk_metric")
        if same_fit
        else ("mp2_three_center", "mp2_metric")
    )
    for s, (co, cv, q_chunk, b) in factors.items():
        bar_b = bars[s] if bars[s] is not None else np.zeros_like(b)
        bar_co, bar_cv, bar_ao, metric_bar = aot.run_mp2_factors_rev(
            mp2_src.three_center, mp2_src.whitener, co, cv, b, bar_b, q_chunk=q_chunk
        )
        del bar_b
        f, o = frozen[s], occs[s]
        cbar[idx[s]][:, f:o] += bar_co
        cbar[idx[s]][:, o:] += bar_cv
        out.add(raw_key, bar_ao, sign)
        out.add(metric_key, metric_bar, sign)
    del factors, bars, cotangents, bar_ba, bar_bb

    ca = np.ascontiguousarray(ref.coefficients[0])
    cb = None if restricted else np.ascontiguousarray(ref.coefficients[1])
    df_a, df_b = df

    def pullback(
        seed_a: np.ndarray, seed_b: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sb = None if restricted and np.array_equal(seed_a, seed_b) else seed_b
        bca, bcb, bh, bao, bmet = aot.run_jk_fock_pullback(
            jk_src.three_center,
            ref.hcore,
            jk_src.whitener,
            ca,
            cb,
            df_a,
            df_b,
            seed_a,
            sb,
            occs[0],
            occs[1],
            restricted=restricted,
        )
        out.add("jk_three_center", bao, sign)
        out.add("jk_metric", bmet, sign)
        return bca, bcb, bh

    bca, bcb, hcore_weight = pullback(seeds["alpha"], seeds["beta"])
    share = 0.5 if restricted else 1.0
    coefficient_bars = {
        "alpha": bca + share * cbar[idx[0]],
        "beta": bcb + share * cbar[idx[1]],
    }
    canonical = {}
    for k, spin in enumerate(spins):
        rotation = ref.coefficients[idx[k]].T @ coefficient_bars[spin]
        eps = ref.orbital_energies[idx[k]]
        canonical[spin] = (
            canonical_frame_seed(
                rotation,
                eps,
                occs[k],
                maximum_bytes=budget_mib << 20,
                library=canonical_library,
            )[0]
            if cuda
            else _canonical_occupied_virtual_blocks(rotation, eps, occs[k])
        )
    bca, bcb, bh = pullback(canonical["alpha"], canonical["beta"])
    coefficient_bars["alpha"] += bca
    coefficient_bars["beta"] += bcb
    hcore_weight += bh

    total = np.zeros_like(ref.coefficients)
    for k, spin in enumerate(spins):
        total[idx[k]] += coefficient_bars[spin]
    overlap_bar = np.zeros((n, n), dtype=np.float64)
    drivers: list[np.ndarray] = []
    gaps: dict[str, np.ndarray] = {}
    gauge = 0.0
    for k, spin in enumerate(spins):
        coeff, eps, o = ref.coefficients[idx[k]], ref.orbital_energies[idx[k]], occs[k]
        rotation = coeff.T @ (total[idx[k]] * share)
        torque = rotation - rotation.T
        for block in (torque[:o, :o], torque[o:, o:]):
            if block.size:
                gauge = max(gauge, float(np.max(np.abs(block))))
        if gauge > 1e-8:
            raise ValueError(
                "electronic observable fails occupied or virtual orbital gauge invariance"
            )
        mask = np.full((n, n), -0.5, dtype=np.float64)
        mask[:o, o:] = -1.0
        mask[o:, :o] = 0.0
        scaled = mask * rotation
        weight = coeff @ (0.5 * (scaled + scaled.T)) @ coeff.T
        overlap_bar += 0.5 * (weight + weight.T)
        if o:
            drivers.append(torque[o:, :o].ravel())
            gaps[spin] = np.ascontiguousarray(
                eps[o:, None] - eps[None, :o], dtype=np.float64
            )

    tol_key = "rtol" if "rtol" in signature(minres).parameters else "tol"
    oa, ob = occs
    va, vb = n - oa, n - ob
    if restricted:
        driver = drivers[0]
        if not np.allclose(driver, drivers[1], atol=1e-10, rtol=1e-10):
            raise ValueError("RHF orbital response driver is not spin-symmetric")
        gap_vec = gaps["alpha"].ravel()

        def matvec(vector: np.ndarray) -> np.ndarray:
            out_a, _ = aot.run_cphf_matvec(
                df_a,
                None,
                gaps["alpha"],
                None,
                vector.reshape(va, oa),
                None,
                oa,
                ob,
                restricted=True,
            )
            return out_a.ravel()
    else:
        driver = np.concatenate(drivers)
        gap_vec = np.concatenate(
            [gaps[s].ravel() for s, o in zip(spins, occs, strict=True) if o]
        )
        ra = va * oa
        empty_a = np.empty((va, 0), dtype=np.float64)
        empty_b = np.empty((vb, 0), dtype=np.float64)

        def matvec(vector: np.ndarray) -> np.ndarray:
            out_a, out_b = aot.run_cphf_matvec(
                df_a,
                df_b,
                gaps.get("alpha", empty_a),
                gaps.get("beta", empty_b),
                vector[:ra].reshape(va, oa) if oa else empty_a,
                vector[ra:].reshape(vb, ob) if ob else empty_b,
                oa,
                ob,
                restricted=False,
            )
            parts = [out_a.ravel()] if oa else []
            if ob:
                assert out_b is not None
                parts.append(out_b.ravel())
            return np.concatenate(parts)

    r = driver.size
    inv_diag = 1.0 / np.maximum(np.abs(gap_vec), 1e-2)
    iterations = 0

    def counted(vector: np.ndarray) -> np.ndarray:
        nonlocal iterations
        iterations += 1
        return matvec(vector)

    z, status = minres(
        LinearOperator((r, r), matvec=counted, dtype=np.float64),
        driver,
        M=LinearOperator((r, r), matvec=lambda x: x * inv_diag, dtype=np.float64),
        **{tol_key: 1e-12},
        maxiter=max(128, 4 * r),
    )
    if status:
        raise RuntimeError(
            f"matrix-free DF-HF orbital response did not converge ({status})"
        )
    residual = float(np.linalg.norm(matvec(z) - driver))
    if residual > 1e-9 * max(1.0, float(np.linalg.norm(driver))):
        raise ValueError(
            f"matrix-free DF-HF orbital response residual {residual:.3e} exceeds tolerance"
        )

    p_a = np.zeros((n, n), dtype=np.float64)
    sm_a = np.zeros((n, n), dtype=np.float64)
    if oa:
        z_a = z[: va * oa].reshape(va, oa)
        p_a[oa:, :oa] = -z_a
        sm_a[oa:, :oa] = z_a * ref.orbital_energies[0][:oa][None, :]
    p_b = sm_b = None
    if not restricted:
        p_b = np.zeros((n, n), dtype=np.float64)
        sm_b = np.zeros((n, n), dtype=np.float64)
        if ob:
            z_b = z[va * oa : va * oa + vb * ob].reshape(vb, ob)
            p_b[ob:, :ob] = -z_b
            sm_b[ob:, :ob] = z_b * ref.orbital_energies[1][:ob][None, :]
    bar_ds, bar_dh, bar_dr, bar_dj = aot.run_nuclear_source_weights(
        jk_src.whitener,
        ca,
        cb,
        df_a,
        df_b,
        p_a,
        p_b,
        sm_a,
        sm_b,
        oa,
        ob,
        restricted=restricted,
    )
    hcore_weight += bar_dh
    hcore_weight = 0.5 * (hcore_weight + hcore_weight.T)
    out.add("overlap", overlap_bar + bar_ds, sign)
    out.add("hcore", hcore_weight.copy(), sign)
    out.add("jk_three_center", bar_dr, sign)
    out.add("jk_metric", bar_dj, sign)
    return (
        e_corr,
        hcore_weight,
        {
            "response_matvecs": iterations,
            "response_residual": residual,
            "gauge_torque_max_abs": gauge,
        },
    )


def _overlap_only_cpu(
    atoms: Sequence[Atom],
    orbital_basis: BasisSet,
    *,
    charge: int,
    multiplicity: int,
) -> np.ndarray:
    """Compute the AO overlap matrix on CPU without triggering ECP quadrature."""
    from ._x2c1e import one_electron_integrals_cpu
    from .basis import BasisSet, ElementBasis

    if any(
        orbital_basis.by_element[a.atomic_number].ecp_core_electrons for a in atoms
    ):
        stripped = BasisSet(
            f"{orbital_basis.name}-noecp-overlap",
            tuple(
                ElementBasis(
                    e.atomic_number,
                    e.shells,
                    ecp_core_electrons=0,
                    ecp_data=None,
                )
                for e in orbital_basis.elements
            ),
            orbital_basis.provenance,
            orbital_basis.representation,
        )
        # Overlap depends only on basis shells and geometry, never on charge/ECP.
        total_z = sum(a.atomic_number for a in atoms)
        s_mat, _, _ = one_electron_integrals_cpu(
            atoms,
            stripped,
            x2c1e_mode="none",
            charge=0,
            multiplicity=1 + (total_z % 2),
        )
        return s_mat
    s_mat, _, _ = one_electron_integrals_cpu(
        atoms,
        orbital_basis,
        x2c1e_mode="none",
        charge=charge,
        multiplicity=multiplicity,
    )
    return s_mat


def _idempotent_sad_seed(
    atoms: Sequence[Atom],
    orbital_basis: BasisSet,
    jk_src: FocalCoulombSource,
    nocc: tuple[int, int],
    *,
    unrestricted: bool,
    charge: int,
    multiplicity: int,
) -> np.ndarray | None:
    """Build a strictly idempotent SAD initial density (RHF: (n,n); UHF: (2,n,n)).

    Each unique element's neutral-atom DF-HF density is solved on its diagonal block
    of jk_src, then purified against the molecular overlap S via Lowdin natural
    orbitals so D S D = scale * D to machine precision (satisfying strict_initial_density).
    """
    import scipy.linalg

    from ._api_types import Atom as _Atom
    from ._x2c1e import one_electron_integrals_cpu

    nbf = jk_src.three_center.shape[1]
    if nbf == 0:
        return None
    overlap = _overlap_only_cpu(
        atoms, orbital_basis, charge=charge, multiplicity=multiplicity
    )
    spherical = orbital_basis.representation == "spherical"
    slices: list[tuple[int, int, int, int]] = []
    cur = 0
    for atom in atoms:
        eb = orbital_basis.by_element[atom.atomic_number]
        cnt = sum(
            (
                (2 * sh.angular_momentum + 1)
                if spherical
                else ((sh.angular_momentum + 1) * (sh.angular_momentum + 2) // 2)
            )
            * len(sh.coefficients)
            for sh in eb.shells
        )
        slices.append((cur, cur + cnt, atom.atomic_number, eb.ecp_core_electrons))
        cur += cnt
    if cur != nbf:
        return None

    w = jk_src.whitener
    nrank = w.shape[0]
    d_tot = np.zeros((nbf, nbf), dtype=np.float64)
    atom_cache: dict[int, np.ndarray] = {}
    for p0, p1, z, ecp_core in slices:
        na_e = z - ecp_core
        nb_a = p1 - p0
        if na_e <= 0 or nb_a == 0:
            continue
        if z in atom_cache:
            d_tot[p0:p1, p0:p1] = atom_cache[z]
            continue
        s_a, h_a, _ = one_electron_integrals_cpu(
            [_Atom(z, (0.0, 0.0, 0.0))],
            orbital_basis,
            x2c1e_mode="none",
            charge=0,
            multiplicity=1 + (na_e % 2),
        )
        raw_a = np.ascontiguousarray(
            jk_src.three_center[:, p0:p1, p0:p1].reshape(w.shape[1], nb_a * nb_a)
        )
        b_a_2d = w @ raw_a  # (nrank, nb_a * nb_a)
        b_a = b_a_2d.reshape(nrank, nb_a, nb_a)
        es, vs = scipy.linalg.eigh(s_a)
        keep = es > 1e-12
        xa = vs[:, keep] / np.sqrt(es[keep])
        occ = np.zeros(xa.shape[1], dtype=np.float64)
        d_a = np.zeros((nb_a, nb_a), dtype=np.float64)
        c_a = np.zeros((nb_a, xa.shape[1]), dtype=np.float64)
        for it in range(30):
            if it == 0:
                f_a = h_a
            else:
                vq = b_a_2d @ d_a.reshape(-1)
                j_a = (vq @ b_a_2d).reshape(nb_a, nb_a)
                w_occ = np.sqrt(np.maximum(occ, 0.0) * 0.5)
                c_w = c_a * w_occ[None, :]
                x_k = (b_a.reshape(nrank * nb_a, nb_a) @ c_w).reshape(nrank, nb_a, -1)
                xk_2d = np.ascontiguousarray(x_k.transpose(1, 0, 2)).reshape(nb_a, -1)
                k_a = xk_2d @ xk_2d.T
                f_a = h_a + j_a - k_a
            f_o = xa.T @ f_a @ xa
            f_o = 0.5 * (f_o + f_o.T)
            eps_a, co_a = scipy.linalg.eigh(f_o)
            c_a = xa @ co_a
            occ[:] = 0.0
            rem = float(na_e)
            idx = 0
            nmo = len(eps_a)
            while rem > 1e-12 and idx < nmo:
                j = idx + 1
                while j < nmo and abs(eps_a[j] - eps_a[idx]) < 1e-3:
                    j += 1
                deg = j - idx
                cap = 2.0 * deg
                if rem >= cap:
                    occ[idx:j] = 2.0
                    rem -= cap
                else:
                    occ[idx:j] = rem / deg
                    rem = 0.0
                idx = j
            d_new = (c_a * occ[None, :]) @ c_a.T
            if it > 0 and float(np.max(np.abs(d_new - d_a))) < 1e-5:
                d_a = d_new
                break
            d_a = 0.5 * d_new + 0.5 * d_a if it > 0 else d_new
        atom_cache[z] = d_a
        d_tot[p0:p1, p0:p1] = d_a

    # Lowdin natural-orbital purification -> strictly idempotent D_0 (D_0 S D_0 = scale * D_0).
    evals_s, evecs_s = scipy.linalg.eigh(0.5 * (overlap + overlap.T))
    keep = evals_s > 1e-12
    n_orth = int(np.count_nonzero(keep))
    na, nb = nocc
    if n_orth < max(na, nb):
        return None
    v_keep = evecs_s[:, keep]
    x_half = v_keep * np.sqrt(evals_s[keep])[None, :]
    x_invhalf = v_keep / np.sqrt(evals_s[keep])[None, :]
    p_sub = x_half.T @ d_tot @ x_half
    p_sub = 0.5 * (p_sub + p_sub.T)
    _, u_sub = scipy.linalg.eigh(p_sub)
    if not unrestricted:
        c_occ = x_invhalf @ u_sub[:, n_orth - na :]
        d_rhf = 2.0 * (c_occ @ c_occ.T)
        d_rhf = 0.5 * (d_rhf + d_rhf.T)
        return np.ascontiguousarray(d_rhf, dtype=np.float64)
    c_a = x_invhalf @ u_sub[:, n_orth - na :] if na > 0 else np.empty((nbf, 0))
    c_b = x_invhalf @ u_sub[:, n_orth - nb :] if nb > 0 else np.empty((nbf, 0))
    d_a = c_a @ c_a.T if na > 0 else np.zeros((nbf, nbf), dtype=np.float64)
    d_b = c_b @ c_b.T if nb > 0 else np.zeros((nbf, nbf), dtype=np.float64)
    d_a = 0.5 * (d_a + d_a.T)
    d_b = 0.5 * (d_b + d_b.T)
    return np.ascontiguousarray(np.stack((d_a, d_b), axis=0), dtype=np.float64)


def _check_reference(
    ref: FocalReference,
    request: FocalRequest,
    nocc: tuple[int, int],
    unrestricted: bool,
) -> None:
    occupied = (nocc[0], nocc[1]) if unrestricted else (nocc[0],)
    if (
        ref.surface_id != request.surface_id
        or ref.basis_id != request.basis.basis_id
        or ref.orbital_id != request.basis.orbital.identity
        or ref.jk_fit_id != request.basis.jk_fit.identity
    ):
        raise RuntimeError("the Delta-SR DF-HF reference answered another request")
    if ref.occupied != occupied:
        raise RuntimeError(
            f"the Delta-SR DF-HF reference occupies {ref.occupied}, the host route {occupied}"
        )


def _partition_reference(
    request: FocalRequest,
    ref: FocalReference,
    budget: int,
    atoms: Sequence[Atom],
    orbital_basis: BasisSet,
    correlation_space: str,
) -> tuple[FocalReference, FrozenOccupiedFrame]:
    from ._f12_focal_reference import partition_focal_reference

    ref = partition_focal_reference(request, ref, budget)
    frame = ref.frozen_frame
    if frame is None:
        frame = select_frozen_occupied_frame(
            atoms,
            orbital_basis,
            ref.overlap,
            tuple(c[:, :o] for c, o in zip(ref.coefficients, ref.occupied, strict=True)),
            tuple(e[:o] for e, o in zip(ref.orbital_energies, ref.occupied, strict=True)),
            ref.occupied,
            correlation_space,
        )
    return ref, frame


def evaluate_delta_sr_device(
    *,
    atoms: Sequence[Atom],
    orbital_basis: BasisSet,
    jk_fit_basis: BasisSet,
    mp2_fit_basis: BasisSet,
    charge: int,
    multiplicity: int,
    unrestricted: bool,
    nocc: tuple[int, int],
    frozen: tuple[int, int],
    mode: X2c1eModeName,
    speed_of_light: float,
    correlation_space: str,
    forces: bool,
    include_hf_forces: bool,
    device: DeltaSrDevice,
    initial_density: np.ndarray | None = None,
) -> DeltaSrResult:
    """Device route of evaluate_delta_sr; see the module docstring for the stages."""
    from ._f12_cv_dfmp2_native import bind_delta_cv_native
    from ._f12_focal_one_electron import one_electron_sources
    from ._f12_focal_reference import FocalOneElectronOperator, df_reference

    t0 = time.perf_counter()
    counts = dict.fromkeys(DELTA_SR_WORK_COUNTS, 0)
    times: dict[str, float] = {}
    provider = device.provider
    cuda = device.focal_backend == "cuda"
    budget = checked_integer(
        provider.budget_mib,
        "molecular focal budget in MiB",
        low=1,
        high=(2**63 - 1) >> 20,
    )
    natom = len(atoms)
    nbf = _ao_count(atoms, orbital_basis)
    same_fit = jk_fit_basis.identity == mp2_fit_basis.identity
    host_need = device_route_host_bytes(
        nbf,
        _ao_count(atoms, jk_fit_basis),
        _ao_count(atoms, mp2_fit_basis),
        natom=natom,
        nocc=nocc,
        frozen=frozen,
        unrestricted=unrestricted,
        same_fit=same_fit,
    )["forces" if forces else "energies"]
    host_available = (
        device.host_bytes_limit
        if device.host_bytes_limit is not None
        else available_host_bytes()
    )
    if host_need > host_available:
        raise DeltaSrDeviceRefusal(
            f"host precheck: the device route needs {host_need >> 20} MiB and "
            f"{host_available >> 20} MiB are available"
        )
    if cuda and (provider.metric_library is None or provider.canonical_library is None):
        raise ValueError(
            "the CUDA Delta-SR route requires the metric and canonical libraries"
        )
    aot = bind_delta_cv_native(
        provider.shell_library,
        host_reference=not cuda,
        budget_bytes=(budget << 20) if cuda else 0,
    )
    if aot is None:
        raise RuntimeError("the focal shell library lacks the AOT DF-MP2 kernels")
    request = _request(
        atoms,
        orbital_basis,
        jk_fit_basis,
        mp2_fit_basis,
        unrestricted=unrestricted,
        charge=charge,
        multiplicity=multiplicity,
        correlation_space=correlation_space,
        backend=device.focal_backend,
    )
    telemetry: dict[str, Any] = {
        "focal_backend": device.focal_backend,
        "budget_mib": budget,
        "host_bytes_estimate": host_need,
        "host_bytes_available": host_available,
        "same_fit": same_fit,
    }
    x2c = (
        None
        if mode == "none"
        else _X2cThread(
            atoms,
            orbital_basis,
            mode=mode,
            speed_of_light=speed_of_light,
            charge=charge,
            multiplicity=multiplicity,
        )
    )
    try:
        start = time.perf_counter()
        with _stage("JKFit panel"):
            jk = provider._panel(request, "jk_fit", orbital_only=True)
            mp2 = (
                jk
                if same_fit
                else provider._panel(request, "mp2_fit", orbital_only=True)
            )
        if (jk.fit_id, mp2.fit_id) != (
            request.basis.jk_fit.identity,
            request.basis.mp2_fit.identity,
        ):
            raise RuntimeError("a Delta-SR DF panel answered another fitting basis")
        jk_src = jk.obs(request, nbf)
        mp2_src = jk_src if same_fit else mp2.obs(request, nbf)
        times["df_integrals_s"] = time.perf_counter() - start

        sad_seed: np.ndarray | None = None
        if nbf > 0:
            try:
                sad_seed = _idempotent_sad_seed(
                    atoms,
                    orbital_basis,
                    jk_src,
                    nocc,
                    unrestricted=unrestricted,
                    charge=charge,
                    multiplicity=multiplicity,
                )
            except Exception:
                sad_seed = None

        start = time.perf_counter()
        with _stage("NR DF-HF", scf=True):
            nr_init = initial_density if initial_density is not None else sad_seed
            try:
                ref_nr = df_reference(
                    request, forces=False, budget_mib=budget, initial_density=nr_init
                )
            except RuntimeError:
                if initial_density is None:
                    raise
                ref_nr = df_reference(
                    request, forces=False, budget_mib=budget, initial_density=sad_seed
                )
        counts["scf_solves"] += 1
        times["df_hf_nr_s"] = time.perf_counter() - start
        _check_reference(ref_nr, request, nocc, unrestricted)
        ref_nr, frozen_nr = _partition_reference(
            request, ref_nr, budget, atoms, orbital_basis, correlation_space
        )
        if frozen_nr.counts(correlation_space) != frozen:
            raise RuntimeError(
                "the frozen-core resolution changed with NR orbital energies"
            )

        start = time.perf_counter()
        if x2c is None:
            delta_h = np.zeros((nbf, nbf), dtype=np.float64)
        else:
            delta_h, telemetry["x2c_state"], times["x2c_state_s"] = x2c.delta_h.result()
            counts["x2c_state_builds"] += 1
        times["x2c_wait_s"] = time.perf_counter() - start
        e_hf_nr = ref_nr.energy
        telemetry["scf_iterations"] = {"nr": ref_nr.iterations}

        if not np.any(delta_h):
            start = time.perf_counter()
            with _stage("NR DF-MP2"):
                e_corr_nr = df_mp2_correlation_energy(aot, ref_nr, mp2_src, frozen)
            counts["mp2_energy_evaluations"] += 1
            times["df_mp2_s"] = time.perf_counter() - start
            zeros = np.zeros((natom, 3), dtype=np.float64) if forces else None
            return _result(
                mode,
                correlation_space,
                nbf,
                nocc,
                frozen,
                e_hf_nr,
                e_hf_nr,
                e_corr_nr,
                e_corr_nr,
                zeros if include_hf_forces else None,
                zeros,
                counts,
                times,
                t0,
                telemetry,
                device.focal_backend,
                frozen_nr=frozen_nr,
                frozen_sr=frozen_nr,
                delta_hf=0.0,
                delta_mp2=0.0,
            )

        delta_h = 0.5 * (delta_h + delta_h.T)
        identity = _operator_identity(request, mode, speed_of_light, delta_h)
        operator = FocalOneElectronOperator(delta_h, identity)
        telemetry["operator_identity"] = identity.hex()
        nr_seed = np.ascontiguousarray(ref_nr.density, dtype=np.float64)
        start = time.perf_counter()
        with _stage("SR DF-HF", scf=True):
            ref_sr = df_reference(
                request,
                forces=False,
                budget_mib=budget,
                initial_density=nr_seed,
                one_electron_operator=operator,
            )
        counts["scf_solves"] += 1
        times["df_hf_sr_s"] = time.perf_counter() - start
        telemetry["scf_iterations"]["sr"] = ref_sr.iterations
        _check_reference(ref_sr, request, nocc, unrestricted)
        if ref_sr.one_electron_operator_identity != identity:
            raise RuntimeError("the SR DF-HF reference lost its Delta h identity")
        scale = max(1.0, float(np.max(np.abs(ref_sr.hcore))))
        operator_error = float(np.max(np.abs((ref_sr.hcore - ref_nr.hcore) - delta_h)))
        telemetry["hcore_operator_max_abs"] = operator_error
        if operator_error > 8 * np.finfo(np.float64).eps * scale:
            raise RuntimeError("the SR core Hamiltonian is not the NR one plus Delta h")
        ref_sr, frozen_sr = _partition_reference(
            request, ref_sr, budget, atoms, orbital_basis, correlation_space
        )
        if frozen_sr.counts(correlation_space) != frozen:
            raise RuntimeError("Delta-SR changed the requested frozen occupied counts")
        times["df_hf_s"] = times["df_hf_nr_s"] + times["df_hf_sr_s"]
        e_hf_sr = ref_sr.energy

        if not forces:
            start = time.perf_counter()
            with _stage("DF-MP2 energies"):
                e_corr_sr = df_mp2_correlation_energy(aot, ref_sr, mp2_src, frozen)
                e_corr_nr = df_mp2_correlation_energy(aot, ref_nr, mp2_src, frozen)
            counts["mp2_energy_evaluations"] += 2
            times["df_mp2_s"] = time.perf_counter() - start
            return _result(
                mode,
                correlation_space,
                nbf,
                nocc,
                frozen,
                e_hf_nr,
                e_hf_sr,
                e_corr_nr,
                e_corr_sr,
                None,
                None,
                counts,
                times,
                t0,
                telemetry,
                device.focal_backend,
                frozen_nr=frozen_nr,
                frozen_sr=frozen_sr,
            )

        assert x2c is not None
        common = {
            "same_fit": same_fit,
            "cuda": cuda,
            "budget_mib": budget,
            "canonical_library": provider.canonical_library,
        }
        acc_hf = DfWeights()
        acc_corr = DfWeights() if include_hf_forces else acc_hf
        start = time.perf_counter()
        with _stage("one-electron Jacobians"):
            one = one_electron_sources(
                request,
                library=provider.one_electron_library or provider.shell_library,
                derivatives=True,
                orbital_only=True,
                budget_mib=budget,
            )
        counts["one_electron_jacobian_builds"] += 1
        times["one_electron_s"] = time.perf_counter() - start
        if one.d_overlap is None or one.d_hcore is None or one.obs_ao_count != nbf:
            raise RuntimeError("the one-electron sources lack the OBS Jacobians")
        source_error = max(
            float(np.max(np.abs(one.overlap - ref_nr.overlap))),
            float(np.max(np.abs(one.hcore - ref_nr.hcore)))
            / max(1.0, float(np.max(np.abs(ref_nr.hcore)))),
        )
        telemetry["one_electron_vs_reference"] = source_error
        if source_error > 1e-9:
            raise RuntimeError(
                "the one-electron Jacobian sources disagree with the NR DF-HF state"
            )

        start = time.perf_counter()
        with _stage("SR weights"):
            density_sr, df, telemetry["fock_check_sr"] = df_hf_weights(
                aot, ref_sr, jk_src, acc_hf, 1.0
            )
            adjoint_hf = x2c.adjoint(density_sr) if include_hf_forces else None
            e_corr_sr, hcore_corr_sr, telemetry["response_sr"] = (
                df_mp2_correlation_weights(
                    aot, ref_sr, jk_src, mp2_src, df, frozen, acc_corr, 1.0, **common
                )
            )
            del df
        adjoint_corr = x2c.adjoint(
            hcore_corr_sr if include_hf_forces else density_sr + hcore_corr_sr
        )
        times["weights_sr_s"] = time.perf_counter() - start
        start = time.perf_counter()
        with _stage("NR weights"):
            _, df, telemetry["fock_check_nr"] = df_hf_weights(
                aot, ref_nr, jk_src, acc_hf, -1.0
            )
            e_corr_nr, _, telemetry["response_nr"] = df_mp2_correlation_weights(
                aot, ref_nr, jk_src, mp2_src, df, frozen, acc_corr, -1.0, **common
            )
            del df
        counts["hf_weight_evaluations"] += 2
        counts["mp2_weight_evaluations"] += 2
        times["weights_nr_s"] = time.perf_counter() - start
        times["df_mp2_s"] = times["weights_sr_s"] + times["weights_nr_s"]

        def contract(acc: DfWeights) -> np.ndarray:
            terms = acc.terms
            with _stage("DF derivative contraction"):
                grad = provider._gradient(
                    request,
                    jk,
                    {
                        "metric": terms["jk_metric"],
                        "ao_coulomb": terms["jk_three_center"],
                    },
                    coulomb_only=True,
                )
                counts["df_derivative_contractions"] += 1
                if "mp2_three_center" in terms:
                    grad = grad + provider._gradient(
                        request,
                        mp2,
                        {
                            "metric": terms["mp2_metric"],
                            "ao_coulomb": terms["mp2_three_center"],
                        },
                        coulomb_only=True,
                    )
                    counts["df_derivative_contractions"] += 1
            grad = grad + (
                one.d_overlap.reshape(-1, nbf * nbf) @ terms["overlap"].ravel()
                + one.d_hcore.reshape(-1, nbf * nbf) @ terms["hcore"].ravel()
            ).reshape(natom, 3)
            counts["one_electron_derivative_contractions"] += 1
            return grad

        start = time.perf_counter()
        delta_forces_hf = None
        x2c_hf = None
        if adjoint_hf is not None:
            grad_hf = contract(acc_hf)
            x2c_hf = adjoint_hf.result()
            counts["x2c_adjoint_contractions"] += 1
            delta_forces_hf = -(grad_hf + x2c_hf)
            acc_corr.absorb(acc_hf)
        grad_mp2 = contract(acc_corr)
        x2c_mp2 = adjoint_corr.result()
        counts["x2c_adjoint_contractions"] += 1
        if x2c_hf is not None:
            x2c_mp2 = x2c_mp2 + x2c_hf
        delta_forces_mp2 = -(grad_mp2 + x2c_mp2)
        times["contract_s"] = time.perf_counter() - start
        times["x2c_adjoint_s"] = x2c.adjoint_s
        times["gradient_s"] = times["one_electron_s"] + times["contract_s"]
        for value in (delta_forces_hf, delta_forces_mp2):
            if value is not None and not np.isfinite(value).all():
                raise ArithmeticError("nonfinite device Delta-SR forces")
        return _result(
            mode,
            correlation_space,
            nbf,
            nocc,
            frozen,
            e_hf_nr,
            e_hf_sr,
            e_corr_nr,
            e_corr_sr,
            delta_forces_hf,
            delta_forces_mp2,
            counts,
            times,
            t0,
            telemetry,
            device.focal_backend,
            frozen_nr=frozen_nr,
            frozen_sr=frozen_sr,
        )
    finally:
        if x2c is not None:
            x2c.close()


def _result(
    mode: X2c1eModeName,
    correlation_space: str,
    nbf: int,
    nocc: tuple[int, int],
    frozen: tuple[int, int],
    e_hf_nr: float,
    e_hf_sr: float,
    e_corr_nr: float,
    e_corr_sr: float,
    delta_forces_hf: np.ndarray | None,
    delta_forces_mp2: np.ndarray | None,
    counts: dict[str, int],
    times: dict[str, float],
    t0: float,
    telemetry: dict[str, Any],
    backend: Literal["cuda", "cpu_reference"],
    *,
    frozen_nr: FrozenOccupiedFrame | None = None,
    frozen_sr: FrozenOccupiedFrame | None = None,
    delta_hf: float | None = None,
    delta_mp2: float | None = None,
) -> DeltaSrResult:
    values = (e_hf_nr, e_hf_sr, e_corr_nr, e_corr_sr)
    if not all(np.isfinite(values)):
        raise ArithmeticError("nonfinite device Delta-SR energies")
    times["total_s"] = time.perf_counter() - t0
    return DeltaSrResult(
        mode=mode,
        correlation_space=correlation_space,
        frozen_core_definition_version=FROZEN_CORE_DEFINITION_VERSION,
        frozen_nr=frozen_nr,
        frozen_sr=frozen_sr,
        nbf=nbf,
        nocc=nocc,
        e_hf_nr=e_hf_nr,
        e_hf_sr=e_hf_sr,
        delta_sr_hf=e_hf_sr - e_hf_nr if delta_hf is None else delta_hf,
        e_mp2_corr_nr=e_corr_nr,
        e_mp2_corr_sr=e_corr_sr,
        e_mp2_nr=e_hf_nr + e_corr_nr,
        e_mp2_sr=e_hf_sr + e_corr_sr,
        delta_sr_mp2=(
            (e_hf_sr + e_corr_sr) - (e_hf_nr + e_corr_nr)
            if delta_mp2 is None
            else delta_mp2
        ),
        forces_hf_nr=None,
        forces_hf_sr=None,
        delta_forces_hf=delta_forces_hf,
        forces_mp2_nr=None,
        forces_mp2_sr=None,
        delta_forces_mp2=delta_forces_mp2,
        timings_s=times,
        delta_sr_backend=backend,
        frozen_occupied=frozen,
        work_counts=counts,
        telemetry=telemetry,
    )
