"""Focal DF-HF with a caller one-electron operator V added to the core Hamiltonian.

Covers zero-operator bitwise invariance, exact and PySCF-independent oracles,
Richardson finite differences of the analytic forces, the X2C-1e operator
route against the system route, C ABI status/lifetime contracts and the
rejection of operator-bearing owners by unsupported native consumers.
"""

import ctypes as ct
import hashlib
import json
import os
import re
import shutil
import subprocess
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pytest
from generativeqc import _native
from generativeqc._f12_focal_reference import (
    _OPERATOR_GRADIENT_V1,
    FocalOneElectronOperator,
    _OneElectronOperatorV1,
)
from generativeqc.basis import BasisProvenance, BasisSet, BasisShell, ElementBasis
from generativeqc.experimental.f12_focal import (
    FocalBasis,
    FocalSeries,
    df_reference,
    plan_singlepoint,
)
from generativeqc.profiles import canonical_hash

ROOT = Path(__file__).resolve().parents[2]
CUDA = pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_TEST_CUDA") != "1",
    reason="explicit CUDA qualification",
)
WATER = (
    ("O", (0.02, -0.03, 0.12)),
    ("H", (1.43, 0.05, -0.91)),
    ("H", (-1.38, 0.11, -0.97)),
)
HYDROXYL = (("O", (0.05, -0.02, 0.01)), ("H", (0.31, 0.22, 1.83)))
# (atoms, root, charge, multiplicity)
RHF_WATER = (WATER, "rhf", 0, 1)
UHF_HYDROXIDE = (HYDROXYL, "uhf", -1, 1)
UHF_HYDROXYL = (HYDROXYL, "uhf", 0, 2)
# From its default guess the focal ladder does not reach the UHF ground state of
# a 2Pi diatomic radical whose cylinder V breaks, with or without an operator
# (a distant Ne atom reproduces it); symmetry-breaking operators use a
# nonlinear doublet instead.
UHF_WATER_CATION = (WATER, "uhf", 1, 2)
IDENTITY = hashlib.sha256(b"perf2 one-electron operator test").digest()
STEPS = (4e-4, 8e-4)


def bitwise_equal(a: object, b: object) -> bool:
    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return x.shape == y.shape and np.array_equal(x.view(np.uint64), y.view(np.uint64))


@pytest.fixture(scope="module")
def bases() -> tuple[FocalBasis, dict]:
    gto = pytest.importorskip("pyscf.gto")

    def record(name: str) -> tuple[BasisSet, dict]:
        elements, raw = [], {}
        for symbol, z in (("H", 1), ("O", 8)):
            data = gto.basis.load(name, symbol)
            raw[symbol] = data
            shells = []
            for angular, *rows in data:
                exponents, *coefficients = zip(*rows, strict=True)
                shells.append(BasisShell(angular, exponents, tuple(coefficients)))
            elements.append(ElementBasis(z, tuple(shells)))
        return BasisSet(
            name,
            tuple(elements),
            BasisProvenance(
                "PySCF basis library",
                name,
                "basis data for testing",
                canonical_hash(raw),
            ),
            representation="spherical",
        ), raw

    orbital, obs = record("cc-pvdz")
    jkfit, _ = record("cc-pvdz-jkfit")
    ri, _ = record("cc-pvdz-ri")
    optri, _ = record("cc-pvdz-f12-optri")
    basis = FocalBasis(
        2,
        "cc-pVDZ/JKFit",
        orbital,
        jk_fit=jkfit,
        mp2_fit=ri,
        f12_fit=ri,
        cabs=optri,
        beta=0.9,
    )
    return basis, obs


def request_for(bases: tuple, system: tuple, backend: str = "cpu_reference") -> object:
    atoms, root, charge, multiplicity = system
    basis, _ = bases
    plan = plan_singlepoint(
        list(atoms),
        FocalSeries(basis),
        FocalSeries(basis),
        basis,
        root_id=root,
        correlation_space_id="all-active",
        charge=charge,
        multiplicity=multiplicity,
        backend=backend,
    )
    return plan.steps[0][0]


def displaced(atoms: tuple, atom: int, axis: int, step: float) -> tuple:
    return tuple(
        (
            s,
            tuple(
                x + (step if (i, k) == (atom, axis) else 0.0) for k, x in enumerate(p)
            ),
        )
        for i, (s, p) in enumerate(atoms)
    )


def richardson_gradient(
    energy: object, atoms: tuple, points: list | None = None
) -> np.ndarray:
    """Return dE/dR from central differences at h and 2h, extrapolated in h**2.

    points, when given, receives every displaced value in evaluation order.
    """
    out = np.empty((len(atoms), 3))
    for a in range(len(atoms)):
        for k in range(3):
            d = []
            for h in STEPS:
                plus = energy(displaced(atoms, a, k, h))
                minus = energy(displaced(atoms, a, k, -h))
                if points is not None:
                    points += [
                        {"atom": a, "axis": k, "step": s, "energy": e}
                        for s, e in ((h, plus), (-h, minus))
                    ]
                d.append((plus - minus) / (2 * h))
            out[a, k] = (4 * d[0] - d[1]) / 3
    return out


def richardson_error(
    name: str, atoms: tuple, reference: object, energy: object
) -> float:
    """Return max |F + dE/dR| of a solved reference against Richardson differences.

    With GENERATIVEQC_TEST_FD_RECORD naming a directory, the case is also
    written there as NAME.json: every displaced energy, both central
    differences, the extrapolated gradient, the analytic forces and the
    per-coordinate errors.
    """
    points: list = []
    fd = richardson_gradient(energy, atoms, points)
    forces = np.asarray(reference.forces, dtype=np.float64).reshape(len(atoms), 3)
    error = np.abs(forces + fd)
    directory = os.environ.get("GENERATIVEQC_TEST_FD_RECORD")
    if directory:
        values = {(p["atom"], p["axis"], p["step"]): p["energy"] for p in points}
        central = [
            [
                [(values[a, k, h] - values[a, k, -h]) / (2 * h) for h in STEPS]
                for k in range(3)
            ]
            for a in range(len(atoms))
        ]
        record = {
            "case": name,
            "steps_bohr": list(STEPS),
            "bound": 1e-8,
            "atoms": [[s, list(p)] for s, p in atoms],
            "center_energy": float(reference.energy),
            "center_energy_hex": float(reference.energy).hex(),
            "analytic_forces": forces.tolist(),
            "points": [{**p, "energy_hex": float(p["energy"]).hex()} for p in points],
            "central_differences": central,
            "richardson_gradient": fd.tolist(),
            "error": error.tolist(),
            "max_error": float(error.max()),
        }
        path = Path(directory) / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', name)}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return float(error.max())


def total_density(reference: object) -> np.ndarray:
    return (
        reference.density[0]
        if reference.density.shape[0] == 1
        else reference.density.sum(0)
    )


def electrons(system: tuple) -> int:
    atoms, _, charge, _ = system
    return sum({"H": 1, "O": 8}[s] for s, _ in atoms) - charge


def pyscf_molecule(
    bases: tuple, atoms: tuple, charge: int, multiplicity: int
) -> object:
    from pyscf import gto

    return gto.M(
        atom=[(s, p) for s, p in atoms],
        unit="Bohr",
        basis=bases[1],
        charge=charge,
        spin=multiplicity - 1,
        verbose=0,
    )


class RawFocal:
    """Native context, OBS and JKFit handles of one request for direct C ABI calls."""

    def __init__(self, request: object, stack: ExitStack) -> None:
        from generativeqc.calculator import Calculator

        orb, jk = request.basis.orbital, request.basis.jk_fit
        calc = Calculator(
            method=request.root_id,
            basis=orb,
            auxiliary_basis=jk,
            density_fitting=request.backend,
            device="cuda" if request.backend == "cuda" else "cpu",
            initial_guess=None,
            precision="fp64",
        )
        stack.callback(calc.clear_cache)
        self.lib = lib = calc._library
        self.ctx = ct.c_void_p()
        _native.check(
            lib,
            lib.generativeqc_context_create(
                ct.byref(calc._context_descriptor()), ct.byref(self.ctx)
            ),
        )
        stack.callback(lib.generativeqc_context_destroy, self.ctx)
        geometry = (self.ctx, request.atoms, request.charge, request.multiplicity)
        self.system = calc._create_native_system(*geometry)
        stack.callback(lib.generativeqc_system_destroy, self.system)
        self.jk = calc._create_native_system(*geometry, jk)
        stack.callback(lib.generativeqc_system_destroy, self.jk)
        self.calc = calc
        self.spins = 2 if request.root_id == "uhf" else 1
        self.natom = len(request.atoms)
        self.n = sum(
            (2 * shell.angular_momentum + 1) * len(shell.coefficients)
            for a in request.atoms
            for shell in orb.by_element[a.atomic_number].shells
        )
        self.stack = stack
        destroy = lib["generativeqc_focal_reference_destroy_v1"]
        destroy.argtypes, destroy.restype = [ct.c_void_p], None
        self.destroy = destroy

    def count(self, forces: bool) -> int:
        n, s = self.n, self.spins
        return 3 + s + (2 + 3 * s) * n * n + s * n + (3 * self.natom if forces else 0)

    def detail(self) -> str:
        return self.lib.generativeqc_context_get_last_detail(self.ctx).decode()

    def _finish(self, status: int, owner: ct.c_void_p) -> None:
        assert (status == 0) == bool(owner.value)
        if owner.value:
            self.stack.callback(self.destroy, ct.c_void_p(owner.value))

    def owned(
        self, forces: bool, budget: int = 512 << 20
    ) -> tuple[int, np.ndarray, ct.c_void_p]:
        fn = self.lib["generativeqc_focal_df_reference_owned_v1"]
        fn.argtypes = (
            [ct.c_void_p] * 3
            + [ct.c_int, ct.c_int, ct.c_size_t]
            + [
                ct.c_void_p,
                ct.c_size_t,
                ct.c_void_p,
                ct.c_size_t,
                ct.c_void_p,
            ]
        )
        fn.restype = ct.c_int
        out, owner = np.full(self.count(forces), 7.25), ct.c_void_p(0xDEAD)
        status = fn(
            self.ctx, self.system, self.jk, self.spins, int(forces), budget, None, 0,
            out.ctypes.data, out.size, ct.addressof(owner),
        )  # fmt: skip
        self._finish(status, owner)
        return status, out, owner

    def operator(
        self,
        descriptor: _OneElectronOperatorV1 | None,
        forces: bool,
        budget: int = 512 << 20,
        owner_slot: bool = True,
    ) -> tuple[int, np.ndarray, ct.c_void_p]:
        fn = self.lib["generativeqc_focal_df_reference_operator_v1"]
        fn.argtypes = (
            [ct.c_void_p] * 3
            + [ct.c_int, ct.c_int, ct.c_size_t]
            + [
                ct.c_void_p,
                ct.c_size_t,
                ct.c_void_p,
                ct.c_void_p,
                ct.c_size_t,
                ct.c_void_p,
            ]
        )
        fn.restype = ct.c_int
        out, owner = np.full(self.count(forces), 7.25), ct.c_void_p(0xDEAD)
        status = fn(
            self.ctx, self.system, self.jk, self.spins, int(forces), budget, None, 0,
            None if descriptor is None else ct.addressof(descriptor),
            out.ctypes.data, out.size, ct.addressof(owner) if owner_slot else None,
        )  # fmt: skip
        if not owner_slot:
            return status, out, ct.c_void_p()
        self._finish(status, owner)
        return status, out, owner


def descriptor(
    matrix: np.ndarray, gradient: object = None, /, **overrides: object
) -> tuple[_OneElectronOperatorV1, tuple]:
    m = np.ascontiguousarray(matrix, dtype=np.float64)
    callback = (
        _OPERATOR_GRADIENT_V1() if gradient is None else _OPERATOR_GRADIENT_V1(gradient)
    )
    d = _OneElectronOperatorV1(
        ct.sizeof(_OneElectronOperatorV1),
        _native.ABI_VERSION,
        0,
        m.ctypes.data_as(ct.POINTER(ct.c_double)),
        m.size,
        (ct.c_uint8 * 32)(*IDENTITY),
        callback,
        None,
    )
    for name, value in overrides.items():
        setattr(d, name, value)
    return d, (m, callback)


def zero_writer(calls: list) -> object:
    def gradient(
        user: object, weights: object, count: int, out: object, out_count: int
    ) -> int:
        calls.append(np.ctypeslib.as_array(weights, shape=(count,)).copy())
        for i in range(out_count):
            out[i] = -0.0
        return 0

    return gradient


# Gate A: a zero operator, a NULL operator and owned_v1 publish identical bits.
@pytest.mark.parametrize("system", [RHF_WATER, UHF_HYDROXYL], ids=["rhf", "uhf"])
@pytest.mark.parametrize("forces", [False, True])
def test_zero_and_null_operator_are_bitwise_owned_v1(
    bases: tuple, system: tuple, forces: bool
) -> None:
    request = request_for(bases, system)
    with ExitStack() as stack:
        raw = RawFocal(request, stack)
        status, baseline, owner = raw.owned(forces)
        assert status == 0 and owner.value
        status, null, owner = raw.operator(None, forces)
        assert status == 0 and owner.value
        assert bitwise_equal(null, baseline)
        zero = np.zeros((raw.n, raw.n))
        zero[::2] = -0.0
        calls: list = []
        d, keep = descriptor(zero, zero_writer(calls))
        status, out, owner = raw.operator(d, forces)
        assert status == 0 and owner.value, raw.detail()
        assert bitwise_equal(out, baseline)
        assert len(calls) == int(forces)
        del keep


@pytest.mark.parametrize("system", [RHF_WATER, UHF_HYDROXYL], ids=["rhf", "uhf"])
def test_python_zero_operator_is_bitwise_reference(bases: tuple, system: tuple) -> None:
    request = request_for(bases, system)
    base = df_reference(request)
    n = base.hcore.shape[0]
    zero = FocalOneElectronOperator(
        np.zeros((n, n)), IDENTITY, lambda w: np.zeros((len(request.atoms), 3))
    )
    ref = df_reference(request, one_electron_operator=zero)
    for name in (
        "forces",
        "overlap",
        "hcore",
        "coefficients",
        "orbital_energies",
        "density",
    ):
        assert bitwise_equal(getattr(ref, name), getattr(base, name)), name
    assert bitwise_equal(ref.fock, base.fock) and bitwise_equal(ref.energy, base.energy)
    assert ref.iterations == base.iterations and ref.occupied == base.occupied
    assert ref.one_electron_operator_identity == IDENTITY
    assert base.one_electron_operator_identity is None


def _trace_events(path: Path) -> tuple[list[tuple], int]:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return [
        (r["event"], r["status"], r["execution"], r["name"], r.get("key"))
        for r in rows
        if r["name"] != "one_electron_operator_derivative"
    ], sum(
        r["name"] == "one_electron_operator_derivative" and r["event"] == "BEGIN"
        for r in rows
    )


@pytest.mark.parametrize("forces", [False, True])
def test_zero_operator_traces_the_same_scopes(
    bases: tuple, forces: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = request_for(bases, UHF_HYDROXYL)
    n = sum(
        (2 * s.angular_momentum + 1) * len(s.coefficients)
        for a in request.atoms
        for s in request.basis.orbital.by_element[a.atomic_number].shells
    )
    zero = FocalOneElectronOperator(
        np.zeros((n, n)), IDENTITY, lambda w: np.zeros((len(request.atoms), 3))
    )
    events = []
    for name, op in (("null", None), ("zero", zero)):
        path = tmp_path / f"{name}.jsonl"
        monkeypatch.setenv("GENERATIVEQC_DF_PROGRESS_TRACE", str(path))
        df_reference(request, forces=forces, one_electron_operator=op)
        monkeypatch.delenv("GENERATIVEQC_DF_PROGRESS_TRACE")
        events.append(_trace_events(path))
    (null, null_calls), (zero_events, zero_calls) = events
    assert null and zero_events == null
    assert (null_calls, zero_calls) == (0, int(forces))


# Gate B: V = lambda*S shifts every orbital energy by lambda and leaves forces unchanged.
@pytest.mark.parametrize("system", [RHF_WATER, UHF_HYDROXYL], ids=["rhf", "uhf"])
def test_overlap_multiple_shifts_energy_and_keeps_forces(
    bases: tuple, system: tuple
) -> None:
    from generativeqc._x2c1e import one_electron_gradient_cpu

    lam = 0.37
    request = request_for(bases, system)
    base = df_reference(request)
    v = lam * base.overlap
    v = 0.5 * (v + v.T)
    atoms, basis = request.atoms, request.basis.orbital
    op = FocalOneElectronOperator(
        v,
        IDENTITY,
        lambda w: (
            lam
            * one_electron_gradient_cpu(
                atoms,
                basis,
                w,
                None,
                include_nuclear_repulsion=False,
                charge=request.charge,
                multiplicity=request.multiplicity,
            )
        ),
    )
    ref = df_reference(request, one_electron_operator=op)
    assert abs((ref.energy - base.energy) - lam * electrons(system)) <= 1e-10
    assert np.abs(ref.forces - base.forces).max() <= 1e-9
    assert np.array_equal(ref.hcore, base.hcore + v)
    for spin, nocc in enumerate(ref.occupied):
        shift = ref.orbital_energies[spin] - base.orbital_energies[spin]
        assert nocc and np.abs(shift - lam).max() <= 1e-8
    assert np.abs(ref.density - base.density).max() <= 1e-8


def point_charge(mol: object, q: float, origin: tuple) -> tuple[np.ndarray, np.ndarray]:
    with mol.with_rinv_origin(origin):
        return -q * mol.intor("int1e_rinv"), mol.intor("int1e_iprinv")


def point_charge_gradient(
    mol: object, q: float, ip: np.ndarray, w: np.ndarray
) -> np.ndarray:
    """+d/dR sum(w * V) for V = -q <mu|1/|r-C||nu>, the charge fixed at C."""
    g = np.zeros((mol.natm, 3))
    for atom, (*_, start, stop) in enumerate(mol.aoslice_by_atom()):
        g[atom] = 2 * q * np.einsum("kmn,mn->k", ip[:, start:stop], w[start:stop])
    return g


def pyscf_energy(mol: object, root: str, v: np.ndarray) -> float:
    """Independent DF-HF energy of h + V with the same JK fit."""
    from pyscf import scf

    mf = (scf.RHF if root == "rhf" else scf.UHF)(mol).density_fit(
        auxbasis="cc-pvdz-jkfit"
    )
    h = mf.get_hcore() + v
    mf.get_hcore = lambda *_: h
    mf.conv_tol = 1e-12
    energy = mf.kernel()
    assert mf.converged
    return energy


def point_charge_operator(bases: tuple, system: tuple, geometry: tuple) -> tuple:
    """Charge 0.5 held at a fixed origin, evaluated with basis centres at geometry."""
    q, origin = 0.5, (1.7, -0.9, 2.3)
    _, _, charge, multiplicity = system
    mol = pyscf_molecule(bases, geometry, charge, multiplicity)
    v, ip = point_charge(mol, q, origin)
    op = FocalOneElectronOperator(
        v, IDENTITY, lambda w: point_charge_gradient(mol, q, ip, w)
    )
    return op, mol


def point_charge_richardson_error(
    bases: tuple, system: tuple, backend: str, name: str
) -> float:
    atoms = system[0]
    op, _ = point_charge_operator(bases, system, atoms)
    ref = df_reference(request_for(bases, system, backend), one_electron_operator=op)

    def energy(geometry: tuple) -> float:
        return df_reference(
            request_for(bases, (geometry, *system[1:]), backend),
            forces=False,
            one_electron_operator=point_charge_operator(bases, system, geometry)[0],
        ).energy

    return richardson_error(name, atoms, ref, energy)


# Gate C: an external point charge from an independent PySCF oracle.
@pytest.mark.parametrize(
    "system",
    [RHF_WATER, UHF_HYDROXIDE, UHF_WATER_CATION],
    ids=["h2o", "oh-", "h2o+"],
)
def test_point_charge_forces_match_richardson_differences(
    bases: tuple, system: tuple, request: pytest.FixtureRequest
) -> None:
    atoms = system[0]
    op, mol = point_charge_operator(bases, system, atoms)
    rng = np.random.default_rng(7)
    w = rng.standard_normal((mol.nao, mol.nao))
    w = w + w.T
    fd = richardson_gradient(
        lambda g: float(np.sum(w * point_charge_operator(bases, system, g)[0].matrix)),
        atoms,
    )
    assert np.abs(op.gradient(w) - fd).max() <= 1e-9

    ref = df_reference(request_for(bases, system), one_electron_operator=op)
    assert np.abs(ref.overlap - mol.intor("int1e_ovlp")).max() <= 1e-13
    assert abs(ref.energy - pyscf_energy(mol, system[1], op.matrix)) <= 1e-9
    error = point_charge_richardson_error(
        bases, system, "cpu_reference", request.node.name
    )
    assert error < 1e-8


# Gate D: V = lambda * h(R) through the native one-electron derivative contraction.
@pytest.mark.parametrize("system", [RHF_WATER, UHF_HYDROXYL], ids=["rhf", "uhf"])
def test_scaled_core_hamiltonian_forces_match_richardson_differences(
    bases: tuple, system: tuple, request: pytest.FixtureRequest
) -> None:
    from generativeqc._x2c1e import (
        one_electron_gradient_cpu,
        one_electron_integrals_cpu,
    )

    lam = 0.05
    atoms, _, charge, multiplicity = system

    def solve(geometry: tuple, forces: bool) -> object:
        focal = request_for(bases, (geometry, *system[1:]))
        a, basis = focal.atoms, focal.basis.orbital
        _, h, _ = one_electron_integrals_cpu(
            a, basis, charge=charge, multiplicity=multiplicity
        )
        h = lam * 0.5 * (h + h.T)
        op = FocalOneElectronOperator(
            h,
            IDENTITY,
            lambda w: (
                lam
                * one_electron_gradient_cpu(
                    a,
                    basis,
                    None,
                    w,
                    include_nuclear_repulsion=False,
                    charge=charge,
                    multiplicity=multiplicity,
                )
            ),
        )
        return df_reference(focal, forces=forces, one_electron_operator=op)

    ref = solve(atoms, True)
    error = richardson_error(
        request.node.name, atoms, ref, lambda g: solve(g, False).energy
    )
    assert error < 1e-8


# Gate E: X2C-1e delta h as an operator reproduces the system-level X2C-1e route.
@pytest.mark.parametrize("system", [RHF_WATER, UHF_HYDROXYL], ids=["rhf", "uhf"])
def test_x2c1e_operator_route_matches_system_route(bases: tuple, system: tuple) -> None:
    from generativeqc._x2c1e import x2c1e_hcore, x2c1e_weighted_gradient

    request = request_for(bases, system)
    atoms, basis = request.atoms, request.basis.orbital
    options = {
        "mode": "dlu1e",
        "delta_only": True,
        "charge": request.charge,
        "multiplicity": request.multiplicity,
    }
    dh = x2c1e_hcore(atoms, basis, **options)
    op = FocalOneElectronOperator(
        0.5 * (dh + dh.T),
        IDENTITY,
        lambda w: x2c1e_weighted_gradient(atoms, basis, w, **options),
    )
    operator_route = df_reference(request, one_electron_operator=op)
    system_route = df_reference(request, x2c1e_mode="dlu1e")
    assert abs(operator_route.energy - system_route.energy) <= 1e-10
    assert np.abs(operator_route.forces - system_route.forces).max() <= 1e-9
    nonrelativistic = df_reference(request)
    assert abs(system_route.energy - nonrelativistic.energy) > 1e-3


# Gate F: every descriptor defect returns its exact status before any SCF work.
def _defects(n: int) -> list[tuple[str, dict, object, int]]:
    good = np.zeros((n, n))
    nan = good.copy()
    nan[1, 1] = np.nan
    skew = good.copy()
    skew[0, 1] = 1e-9
    return [
        (
            "struct_size",
            {"struct_size": ct.sizeof(_OneElectronOperatorV1) - 8},
            good,
            2,
        ),
        ("abi_version", {"abi_version": _native.ABI_VERSION + 1}, good, 2),
        ("flags", {"flags": 1}, good, 1),
        ("matrix", {"matrix": ct.POINTER(ct.c_double)()}, good, 1),
        ("matrix_count", {"matrix_count": n * n - 1}, good, 1),
        ("nonfinite", {}, nan, 1),
        ("asymmetric", {}, skew, 1),
        ("gradient", {"gradient": _OPERATOR_GRADIENT_V1()}, good, 1),
    ]


@pytest.mark.parametrize("index", range(8))
def test_descriptor_defects_return_exact_status_without_output(
    bases: tuple, index: int
) -> None:
    request = request_for(bases, UHF_HYDROXYL)
    with ExitStack() as stack:
        raw = RawFocal(request, stack)
        name, overrides, matrix, expected = _defects(raw.n)[index]
        d, keep = descriptor(matrix, zero_writer([]), **overrides)
        status, out, owner = raw.operator(d, forces=True)
        assert status == expected, (name, raw.detail())
        assert owner.value is None and np.all(out == 7.25)
        del keep


def test_owner_slot_is_required(bases: tuple) -> None:
    request = request_for(bases, UHF_HYDROXYL)
    with ExitStack() as stack:
        raw = RawFocal(request, stack)
        d, keep = descriptor(np.zeros((raw.n, raw.n)), zero_writer([]))
        status, out, _ = raw.operator(d, forces=True, owner_slot=False)
        assert status == 1 and np.all(out == 7.25)
        del keep


def test_system_x2c1e_excludes_an_operator(bases: tuple) -> None:
    request = request_for(bases, RHF_WATER)
    with ExitStack() as stack:
        raw = RawFocal(request, stack)
        _native.check(
            raw.lib,
            raw.lib.generativeqc_system_set_x2c1e_v1(
                raw.ctx, raw.system, ct.c_uint32(1), ct.c_double(0.0)
            ),
            context=raw.ctx,
        )
        d, keep = descriptor(np.zeros((raw.n, raw.n)), zero_writer([]))
        status, out, owner = raw.operator(d, forces=False)
        assert status == 1 and "X2C" in raw.detail()
        assert owner.value is None and np.all(out == 7.25)
        del keep


@pytest.mark.parametrize(
    "result,expected,detail",
    [(7, 1, "returned 7"), ("nan", 5, "nonfinite")],
)
def test_callback_failures_publish_nothing(
    bases: tuple, result: object, expected: int, detail: str
) -> None:
    request = request_for(bases, RHF_WATER)
    calls = []

    def gradient(
        user: object, weights: object, count: int, out: object, out_count: int
    ) -> int:
        calls.append(count)
        if result == "nan":
            for i in range(out_count):
                out[i] = 0.0
            out[out_count - 1] = float("nan")
            return 0
        return result

    with ExitStack() as stack:
        raw = RawFocal(request, stack)
        d, keep = descriptor(np.zeros((raw.n, raw.n)), gradient)
        status, out, owner = raw.operator(d, forces=True)
        assert status == expected and detail in raw.detail()
        assert owner.value is None and np.all(out == 7.25) and len(calls) == 1
        del keep


@pytest.mark.parametrize("forces", [False, True])
def test_operator_copy_counts_against_reference_capacity(
    bases: tuple, forces: bool
) -> None:
    request = request_for(bases, UHF_HYDROXYL)
    with ExitStack() as stack:
        raw = RawFocal(request, stack)
        d, keep = descriptor(np.zeros((raw.n, raw.n)), zero_writer([]))

        def minimal(call: object) -> int:
            low, high = 1, 64 << 20
            while low < high:
                middle = (low + high) // 2
                if call(middle) == _native.STATUS_OUT_OF_MEMORY:
                    low = middle + 1
                else:
                    high = middle
            return low

        plain = minimal(lambda b: raw.owned(forces, b)[0])
        with_operator = minimal(lambda b: raw.operator(d, forces, b)[0])
        # The weights of the derivative contraction are a second matrix.
        assert with_operator == plain + (16 if forces else 8) * raw.n * raw.n
        status, out, owner = raw.operator(d, forces, with_operator - 1)
        assert status == _native.STATUS_OUT_OF_MEMORY
        assert owner.value is None and np.all(out == 7.25)
        status, _, owner = raw.operator(d, forces, with_operator)
        assert status == 0 and owner.value
        del keep


def test_python_operator_validation(bases: tuple) -> None:
    request = request_for(bases, RHF_WATER)
    n = sum(
        (2 * s.angular_momentum + 1) * len(s.coefficients)
        for a in request.atoms
        for s in request.basis.orbital.by_element[a.atomic_number].shells
    )
    with pytest.raises(ValueError, match="square"):
        FocalOneElectronOperator(np.zeros((n, n + 1)), IDENTITY)
    with pytest.raises(ValueError, match="finite"):
        FocalOneElectronOperator(np.full((n, n), np.inf), IDENTITY)
    skew = np.zeros((n, n))
    skew[0, 1] = 1e-6
    with pytest.raises(ValueError, match="symmetric"):
        FocalOneElectronOperator(skew, IDENTITY)
    with pytest.raises(ValueError, match="32 bytes"):
        FocalOneElectronOperator(np.zeros((n, n)), IDENTITY[:31])
    with pytest.raises(TypeError, match="real"):
        FocalOneElectronOperator(np.zeros((n, n), dtype=complex), IDENTITY)
    with pytest.raises(TypeError, match="callable"):
        FocalOneElectronOperator(np.zeros((n, n)), IDENTITY, gradient=1.0)
    source = np.zeros((n, n))
    op = FocalOneElectronOperator(source, IDENTITY)
    source[0, 0] = 1.0
    assert op.matrix[0, 0] == 0.0 and not op.matrix.flags.writeable
    with pytest.raises(TypeError, match="FocalOneElectronOperator"):
        df_reference(request, one_electron_operator=np.zeros((n, n)))
    with pytest.raises(ValueError, match="gradient"):
        df_reference(request, one_electron_operator=op)
    with pytest.raises(ValueError, match="x2c1e_mode"):
        df_reference(
            request, forces=False, x2c1e_mode="dlu1e", one_electron_operator=op
        )
    small = FocalOneElectronOperator(np.zeros((n - 1, n - 1)), IDENTITY)
    with pytest.raises(ValueError, match="shape"):
        df_reference(request, forces=False, one_electron_operator=small)


@pytest.mark.parametrize(
    "result,error",
    [
        (KeyError("callback failure"), KeyError),
        (np.zeros((2, 2)), ValueError),
        (np.nan, ValueError),
    ],
)
def test_python_callback_errors_are_reraised(
    bases: tuple, result: object, error: type
) -> None:
    request = request_for(bases, RHF_WATER)
    natom = len(request.atoms)
    n = sum(
        (2 * s.angular_momentum + 1) * len(s.coefficients)
        for a in request.atoms
        for s in request.basis.orbital.by_element[a.atomic_number].shells
    )

    def gradient(w: np.ndarray) -> np.ndarray:
        if isinstance(result, BaseException):
            raise result
        return np.full((natom, 3), result) if np.isscalar(result) else result

    op = FocalOneElectronOperator(np.zeros((n, n)), IDENTITY, gradient)
    with pytest.raises(error) as caught:
        df_reference(request, one_electron_operator=op)
    assert isinstance(caught.value.__cause__, RuntimeError)
    assert "GENERATIVEQC error 1" in str(caught.value.__cause__)


# Gate G: operator-bearing owners are rejected by every unsupported owner consumer.
def test_owner_consumers_reject_operator_references(bases: tuple) -> None:
    request = request_for(bases, RHF_WATER)
    base = df_reference(request)
    n = base.hcore.shape[0]
    ref = df_reference(
        request,
        one_electron_operator=FocalOneElectronOperator(
            np.zeros((n, n)), IDENTITY, lambda w: np.zeros((len(request.atoms), 3))
        ),
    )
    lib = ref._native_owner.library
    owner = ref._native_owner.handle
    P, S, I, U, D = ct.c_void_p, ct.c_size_t, ct.c_int, ct.c_uint32, ct.c_double
    buffer = np.zeros(64)
    out = buffer.ctypes.data
    with ExitStack() as stack:
        raw = RawFocal(request, stack)
        descriptor_ = raw.calc._method_descriptor()
        plan = ct.c_void_p()
        _native.check(
            lib,
            lib.generativeqc_calculation_prepare(
                raw.ctx, raw.system, ct.byref(descriptor_), ct.byref(plan)
            ),
            context=raw.ctx,
        )
        stack.callback(lib.generativeqc_calculation_destroy, plan)
        coupling = ct.create_string_buffer(4096)
        calls = {
            "generativeqc_focal_ucc_triples_v1": (
                [P, P, I, P, S],
                [plan, owner, 0, out, 1],
            ),
            "generativeqc_focal_rcc_triples_energy_v1": ([P, P, P], [plan, owner, out]),
            "generativeqc_focal_rcc_triples_occupied_v1": (
                [P, P, P, S],
                [plan, owner, out, 6],
            ),
            "generativeqc_focal_rcc_triples_v2": (
                [P, P, I, I, S, P, S, U, I, P, P, S, P, S, P, S, P, S, P, S],
                [plan, owner, 0, 0, 0, None, 0, 0, 0, out] + [None, 0] * 5,
            ),
            "generativeqc_focal_rcc_f12b_v1": (
                [P, P, I, S, P, S, P, S, P, S, D, U, P] + [P, S] * 8,
                [plan, owner, 0, 0, out, 0, out, 0, out, 0, 0.0, 0, out]
                + [None, 0] * 8,
            ),
            "generativeqc_focal_ucc_triples_v2": (
                [P, P, P, P, S, I, I, S, S, P, S, P, S, U, I, P, P] + [P, S] * 8,
                [
                    raw.ctx,
                    raw.system,
                    raw.jk,
                    owner,
                    1 << 30,
                    0,
                    0,
                    0,
                    0,
                    None,
                    0,
                    None,
                    0,
                ]
                + [0, 0, None, out]
                + [None, 0] * 8,
            ),
            "generativeqc_focal_ucc_f12b_v1": (
                [P, P, P, P, S, I, S, S, U, P, P, P] + [P, S] * 6,
                [raw.ctx, raw.system, raw.jk, owner, 1 << 30, 0, 0, 0, 0]
                + [ct.addressof(coupling), out, None]
                + [None, 0] * 6,
            ),
        }
        for name, (argtypes, arguments) in calls.items():
            fn = lib[name]
            fn.argtypes, fn.restype = argtypes, ct.c_int
            assert len(argtypes) == len(arguments)
            assert fn(*arguments) == _native.STATUS_NOT_IMPLEMENTED, name
            assert raw.detail() == (
                "focal reference carries a one-electron operator this consumer does not support"
            )
    assert np.all(buffer == 0)

    query = lib["generativeqc_focal_reference_operator_identity_v1"]
    query.argtypes, query.restype = [P, ct.POINTER(I), ct.POINTER(ct.c_uint8), S], I
    present, identity = I(-1), (ct.c_uint8 * 32)()
    assert query(owner, ct.byref(present), identity, 32) == 0
    assert present.value == 1 and bytes(identity) == IDENTITY
    assert query(base._native_owner.handle, ct.byref(present), identity, 32) == 0
    assert present.value == 0 and bytes(identity) == bytes(32)
    assert (
        query(owner, ct.byref(present), identity, 31) == _native.STATUS_INVALID_ARGUMENT
    )
    assert (
        query(None, ct.byref(present), identity, 32) == _native.STATUS_INVALID_ARGUMENT
    )


# Gate H: one callback after the final state with the total density; no borrowed buffer.
@pytest.mark.parametrize("system", [RHF_WATER, UHF_WATER_CATION], ids=["rhf", "uhf"])
@pytest.mark.parametrize("forces", [False, True])
def test_callback_lifetime_and_weights(
    bases: tuple, system: tuple, forces: bool
) -> None:
    request = request_for(bases, system)
    natom = len(request.atoms)
    seen: list[np.ndarray] = []
    n = sum(
        (2 * s.angular_momentum + 1) * len(s.coefficients)
        for a in request.atoms
        for s in request.basis.orbital.by_element[a.atomic_number].shells
    )

    def gradient(w: np.ndarray) -> np.ndarray:
        seen.append(w)
        return np.zeros((natom, 3))

    rng = np.random.default_rng(3)
    v = 1e-5 * rng.standard_normal((n, n))
    v = v + v.T
    ref = df_reference(
        request,
        forces=forces,
        one_electron_operator=FocalOneElectronOperator(v, IDENTITY, gradient),
    )
    assert len(seen) == int(forces)
    if forces:
        (w,) = seen
        assert bitwise_equal(w, total_density(ref)) and not w.flags.writeable
        assert np.abs(w - w.T).max() <= 1e-13 * max(1.0, np.abs(w).max())

    with ExitStack() as stack:
        raw = RawFocal(request, stack)
        calls: list = []
        d, (matrix, callback) = descriptor(v.copy(), zero_writer(calls))
        status, out, owner = raw.operator(d, forces)
        assert status == 0 and owner.value and len(calls) == int(forces)
        hcore = 3 + raw.spins + n * n
        assert bitwise_equal(out[hcore : hcore + n * n].reshape(n, n), ref.hcore)
        matrix[...] = np.nan
        del d, callback
        query = raw.lib["generativeqc_focal_reference_operator_identity_v1"]
        query.argtypes = [
            ct.c_void_p,
            ct.POINTER(ct.c_int),
            ct.POINTER(ct.c_uint8),
            ct.c_size_t,
        ]
        present, identity = ct.c_int(), (ct.c_uint8 * 32)()
        assert query(owner, ct.byref(present), identity, 32) == 0
        assert present.value == 1 and bytes(identity) == IDENTITY
    assert np.array_equal(ref.hcore, df_reference(request, forces=False).hcore + v)


# Gate I: the public C declarations and the ctypes mirror share one layout.
def test_public_c_layout_matches_ctypes_mirror(tmp_path: Path) -> None:
    compiler = shutil.which("cc") or shutil.which("gcc")
    if compiler is None:
        pytest.skip("no C compiler")
    header = '#include <stddef.h>\n#include <stdio.h>\n#include "generativeqc/ucc_fitting.h"\n'
    prototypes = tmp_path / "prototypes.c"
    prototypes.write_text(
        header
        + "typedef int (*callback)(void*, const double*, size_t, double*, size_t);\n"
        "static generativeqc_status (*entry)(generativeqc_context*, const generativeqc_system*,"
        " const generativeqc_system*, int, int, size_t, const double*, size_t,"
        " const generativeqc_one_electron_operator_v1*, double*, size_t,"
        " generativeqc_focal_reference**) = generativeqc_focal_df_reference_operator_v1;\n"
        "static generativeqc_status (*query)(const generativeqc_focal_reference*, int*,"
        " uint8_t*, size_t) = generativeqc_focal_reference_operator_identity_v1;\n"
        "static generativeqc_one_electron_operator_gradient_v1 gradient = (callback)0;\n"
        "int main(void) { return entry == 0 || query == 0 || gradient != 0; }\n"
    )
    layout = tmp_path / "layout.c"
    layout.write_text(
        header + "typedef generativeqc_one_electron_operator_v1 op;\n"
        'int main(void) { printf("%zu %zu %zu %zu %zu %zu %zu %zu %zu\\n", sizeof(op),'
        " offsetof(op, struct_size), offsetof(op, abi_version), offsetof(op, flags),"
        " offsetof(op, matrix), offsetof(op, matrix_count), offsetof(op, identity),"
        " offsetof(op, gradient), offsetof(op, gradient_user)); return 0; }\n"
    )
    include = ["-std=c11", "-Wall", "-Wextra", "-Werror", "-I", str(ROOT / "include")]
    subprocess.run([compiler, *include, "-fsyntax-only", str(prototypes)], check=True)
    binary = tmp_path / "layout"
    subprocess.run([compiler, *include, str(layout), "-o", str(binary)], check=True)
    run = subprocess.run([str(binary)], capture_output=True, text=True, check=True)
    mirror = [ct.sizeof(_OneElectronOperatorV1)] + [
        getattr(_OneElectronOperatorV1, name).offset
        for name, _ in _OneElectronOperatorV1._fields_
    ]
    assert [int(x) for x in run.stdout.split()] == mirror


# Gate A on CUDA: energies and arrays bitwise, forces within the owned_v1 repeat spread.
@CUDA
@pytest.mark.parametrize("system", [RHF_WATER, UHF_HYDROXYL], ids=["rhf", "uhf"])
@pytest.mark.parametrize("forces", [False, True])
def test_cuda_zero_operator_matches_owned_v1(
    bases: tuple, system: tuple, forces: bool
) -> None:
    request = request_for(bases, system, "cuda")
    with ExitStack() as stack:
        raw = RawFocal(request, stack)
        repeats = []
        for _ in range(3):
            status, out, owner = raw.owned(forces)
            assert status == 0 and owner.value, raw.detail()
            repeats.append(out)
        start = raw.count(forces) - (3 * raw.natom if forces else 0)
        for repeat in repeats[1:]:
            assert bitwise_equal(repeat[:start], repeats[0][:start])
        spread = max(
            float(np.abs(r[start:] - repeats[0][start:]).max(initial=0))
            for r in repeats
        )
        bound = min(1e-12, 3 * spread)
        d, keep = descriptor(np.zeros((raw.n, raw.n)), zero_writer([]))
        for status, out, owner in (raw.operator(None, forces), raw.operator(d, forces)):
            assert status == 0 and owner.value, raw.detail()
            assert bitwise_equal(out[:start], repeats[0][:start])
            assert (
                float(np.abs(out[start:] - repeats[0][start:]).max(initial=0)) <= bound
            )
        del keep


@CUDA
@pytest.mark.parametrize("system", [RHF_WATER, UHF_WATER_CATION], ids=["rhf", "uhf"])
def test_cuda_point_charge_matches_cpu(bases: tuple, system: tuple) -> None:
    atoms, _, charge, multiplicity = system
    mol = pyscf_molecule(bases, atoms, charge, multiplicity)
    v, ip = point_charge(mol, 0.5, (1.7, -0.9, 2.3))
    op = FocalOneElectronOperator(
        v, IDENTITY, lambda w: point_charge_gradient(mol, 0.5, ip, w)
    )
    cpu = df_reference(request_for(bases, system), one_electron_operator=op)
    gpu = df_reference(request_for(bases, system, "cuda"), one_electron_operator=op)
    assert abs(cpu.energy - gpu.energy) <= 1e-9
    assert np.abs(cpu.forces - gpu.forces).max() <= 1e-8


# Gate C on CUDA: operator-entry forces against Richardson differences of
# CUDA energies, each displaced point with its own PySCF point-charge operator.
@CUDA
@pytest.mark.parametrize("system", [RHF_WATER, UHF_WATER_CATION], ids=["rhf", "uhf"])
def test_cuda_point_charge_forces_match_richardson_differences(
    bases: tuple, system: tuple, request: pytest.FixtureRequest
) -> None:
    error = point_charge_richardson_error(bases, system, "cuda", request.node.name)
    assert error < 1e-8
