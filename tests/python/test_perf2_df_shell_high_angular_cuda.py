"""Generated orbital-g and auxiliary-h DF shell derivatives on CUDA.

PySCF independently supplies the DF-HF energy and the nuclear gradient with
auxiliary-basis response; only its basis tables are transferred. Each system
runs the generated shell consumer, the complete generic six-term consumer, and
a lowered dynamic-shared limit that must return the whole force call to the
generic consumer exactly when the bases reach a dynamic-storage class. Real
execution requires an explicitly allocated GPU.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
from typing import Any

import numpy as np
import pytest
from generativeqc import Calculator
from generativeqc.basis import BasisProvenance, BasisSet, BasisShell, ElementBasis

from benchmarks.df_component_ledger import read_trace

pytestmark = pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_RESOURCE_CUDA_TEST") != "1",
    reason="requires an explicitly allocated GPU",
)

# Below the smallest dynamic request (class 435, 51352 bytes). Static-storage
# classes request no dynamic storage, so only dynamic classes are refused.
REFUSING_LIMIT = "49152"

# Atoms in bohr, multiplicity, PySCF orbital and fitting bases, and whether
# the angular domain reaches a dynamic-storage class.
CASES: dict[
    str, tuple[list[tuple[str, tuple[float, float, float]]], int, Any, Any, bool]
] = {
    # Br fitting h (c = 5) with orbital s-d: static-storage classes only.
    "hbr-auxiliary-h": (
        [("Br", (0.0, 0.0, 0.0)), ("H", (0.41, 0.93, 2.47))],
        1,
        "def2-svp",
        "def2-universal-jkfit",
        False,
    ),
    # Orbital g (a = 4) and fitting h on O, up to dynamic class 445.
    "water-orbital-g-auxiliary-h": (
        [
            ("O", (0.0, 0.0, 0.0)),
            ("H", (0.05, 0.0, 1.81)),
            ("H", (1.72, 0.08, -0.55)),
        ],
        1,
        {"O": "cc-pvqz", "H": "cc-pvdz"},
        {"O": "cc-pvqz-jkfit", "H": "cc-pvdz-jkfit"},
        True,
    ),
    # Open-shell UHF over the same angular domain.
    "nh2-orbital-g-auxiliary-h": (
        [
            ("N", (0.0, 0.0, 0.0)),
            ("H", (0.03, 0.0, 1.93)),
            ("H", (1.86, 0.05, -0.47)),
        ],
        2,
        {"N": "cc-pvqz", "H": "cc-pvdz"},
        {"N": "cc-pvqz-jkfit", "H": "cc-pvdz-jkfit"},
        True,
    ),
}
ROUTES = (
    ("shell", "shell", None),
    ("generic", "generic", None),
    ("limited", "shell", REFUSING_LIMIT),
)


def _primitive_rows(shell: list[Any]) -> list[list[float]]:
    # PySCF tables may carry a kappa entry after the angular momentum.
    return shell[2:] if not isinstance(shell[1], list) else shell[1:]


def _snapshot(tables: dict[str, list[Any]], name: str) -> BasisSet:
    """Transfer only basis data from the independent reference owner."""
    import pyscf
    from pyscf import gto

    return BasisSet(
        name=name,
        elements=tuple(
            ElementBasis(
                gto.charge(symbol),
                tuple(
                    BasisShell(
                        angular_momentum=shell[0],
                        exponents=tuple(str(row[0]) for row in rows),
                        coefficients=tuple(
                            tuple(str(row[column]) for row in rows)
                            for column in range(1, len(rows[0]))
                        ),
                    )
                    for shell in shells
                    for rows in (_primitive_rows(shell),)
                ),
            )
            for symbol, shells in sorted(tables.items())
        ),
        representation="spherical",
        provenance=BasisProvenance(
            "PySCF basis tables",
            pyscf.__version__,
            "Apache-2.0",
            hashlib.sha256(json.dumps(tables, sort_keys=True).encode()).hexdigest(),
        ),
    )


@functools.cache
def _reference(case: str) -> tuple[float, np.ndarray, BasisSet, BasisSet]:
    from pyscf import gto, scf

    atoms, multiplicity, basis, auxiliary, dynamic = CASES[case]
    molecule = gto.M(
        atom=atoms, unit="Bohr", basis=basis, spin=multiplicity - 1, verbose=0
    )
    solver = (scf.UHF if multiplicity > 1 else scf.RHF)(molecule).density_fit(
        auxbasis=auxiliary
    )
    solver.conv_tol, solver.conv_tol_grad = 1e-13, 1e-10
    solver.max_cycle = 200
    energy = solver.kernel()
    assert solver.converged
    gradient = solver.nuc_grad_method()
    gradient.auxbasis_response = True
    forces = -gradient.kernel()
    fitting = solver.with_df.auxmol
    orbital_l = max(molecule.bas_angular(i) for i in range(molecule.nbas))
    fitting_l = max(fitting.bas_angular(i) for i in range(fitting.nbas))
    assert fitting_l == 5 and (orbital_l == 4) == dynamic
    return (
        float(energy),
        np.asarray(forces),
        _snapshot(molecule._basis, f"pyscf-{case}-orbital"),
        _snapshot(fitting._basis, f"pyscf-{case}-fitting"),
    )


def _shell_classes(counters: dict[str, Any]) -> set[str]:
    return {
        key[6:9]
        for key in counters
        if key.startswith("shell_") and key[6:9].isdigit() and "_p" in key
    }


@pytest.mark.parametrize("case", sorted(CASES))
def test_high_angular_shells_match_independent_forces(
    case: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """Shell, generic and refused routes each give the independent gradient.

    Counters prove which consumer ran: the shell route must execute classes
    with fitting h (and orbital g where present), and the lowered limit must
    refuse shell storage, with no shell work, only when a dynamic class exists.
    """
    atoms, multiplicity, _, _, dynamic = CASES[case]
    energy, expected, orbital, fitting = _reference(case)
    forces: dict[str, np.ndarray] = {}
    for label, route, limit in ROUTES:
        monkeypatch.setenv("GENERATIVEQC_DF_WEIGHTED_EXECUTION", route)
        monkeypatch.setenv("GENERATIVEQC_DF_SHELL_COUNTERS", "1")
        if limit is None:
            monkeypatch.delenv("GENERATIVEQC_DF_SHELL_SHARED_LIMIT", raising=False)
        else:
            monkeypatch.setenv("GENERATIVEQC_DF_SHELL_SHARED_LIMIT", limit)
        trace = tmp_path / f"{label}.jsonl"
        monkeypatch.setenv("GENERATIVEQC_DF_TRACE", str(trace))
        calculator = Calculator(
            device="cuda",
            method="uhf" if multiplicity > 1 else "rhf",
            basis=orbital,
            auxiliary_basis=fitting,
            basis_representation="spherical",
            density_fitting="cuda",
            energy_tolerance=1e-12,
            density_tolerance=1e-10,
            screening_tolerance=1e-14,
        )
        with calculator.prepare_batch([atoms], multiplicities=[multiplicity]) as owner:
            result = owner.execute(properties=("energy", "forces"), strict=True).items[
                0
            ]
        assert result.converged and result.executed_backend == "cuda"
        assert abs(result.energy - energy) <= 1e-9
        np.testing.assert_allclose(result.forces, expected, atol=1e-8, rtol=0)
        np.testing.assert_allclose(result.forces.sum(axis=0), 0, atol=1e-8)
        (record,) = [r for r in read_trace(trace) if r["operation"] == "force_response"]
        counters = record["counters"]
        shell = label == "shell" or (label == "limited" and not dynamic)
        assert counters.get("response_derivative_shell_execution", 0) == int(shell)
        assert counters.get("response_shell_storage_refused", 0) == int(
            label == "limited" and dynamic
        )
        if shell:
            classes = _shell_classes(counters)
            assert any(name[2] == "5" for name in classes)
            assert any("4" in name[:2] for name in classes) == dynamic
            assert ("445" in classes) == dynamic
        else:
            assert "shell_triples_visited" not in counters
        forces[label] = np.asarray(result.forces)
    np.testing.assert_allclose(forces["shell"], forces["generic"], atol=1e-10, rtol=0)
    if dynamic:
        # Both run the generic consumer, whose gradient atomics do not repeat
        # bitwise.
        np.testing.assert_allclose(
            forces["limited"], forces["generic"], atol=1e-12, rtol=0
        )
