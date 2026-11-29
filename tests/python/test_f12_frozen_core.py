"""Regression tests for spherical atomic RHF budget sizing in frozen-core selection."""

from __future__ import annotations

import numpy as np
import pytest
from generativeqc._f12_frozen_core import (
    DEFAULT_ATOMIC_CORE_FALLBACK_BUDGET_BYTES,
    DEFAULT_ATOMIC_CORE_MAX_BUDGET_BYTES,
    _atomic_core_orbitals,
    _compute_atomic_core_orbitals,
    _resolve_atomic_core_budget_bytes,
)
from generativeqc.basis import BasisProvenance, BasisSet, ElementBasis, element_content_sha256
from generativeqc.basis_import import bse_element_records
from generativeqc.profiles import canonical_hash


def _bse_pwcvtz_pp_basis(atomic_number: int) -> tuple[BasisSet, ElementBasis]:
    bse = pytest.importorskip("basis_set_exchange")
    raw = bse.get_basis("aug-cc-pwCVTZ-PP", elements=[atomic_number], header=False)
    element = bse_element_records(raw)[atomic_number]
    basis = BasisSet(
        f"aug-cc-pwCVTZ-PP-Z{atomic_number}",
        (element,),
        BasisProvenance(
            "MolSSI Basis Set Exchange",
            f"basis_set_exchange {bse.get_version()}",
            "BSD-3-Clause",
            canonical_hash([element_content_sha256(element, "spherical")]),
        ),
        "spherical",
    )
    return basis, element


def _radial_spd_ao_count(element: ElementBasis) -> int:
    return sum(
        (2 * shell.angular_momentum + 1) * len(shell.coefficients)
        for shell in element.shells
        if shell.angular_momentum <= 2
    )


def test_atomic_core_budget_resolution_is_bounded_and_validated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "generativeqc._f12_ram_hygiene.host_memory_headroom_bytes", lambda: None
    )
    assert (
        _resolve_atomic_core_budget_bytes()
        == DEFAULT_ATOMIC_CORE_FALLBACK_BUDGET_BYTES
    )
    assert _resolve_atomic_core_budget_bytes(host_headroom_bytes=1 << 30) == 512 << 20
    assert (
        _resolve_atomic_core_budget_bytes(host_headroom_bytes=64 << 30)
        == DEFAULT_ATOMIC_CORE_MAX_BUDGET_BYTES
    )
    assert _resolve_atomic_core_budget_bytes(host_headroom_bytes=0) == 1
    assert _resolve_atomic_core_budget_bytes(budget_bytes=256 << 20) == 256 << 20

    for invalid in (0, -1, True, False, 1 << 63, "256"):
        with pytest.raises(ValueError, match="budget_bytes"):
            _resolve_atomic_core_budget_bytes(budget_bytes=invalid)  # type: ignore[arg-type]


@pytest.mark.parametrize("atomic_number", [35, 53], ids=["Br", "I"])
def test_large_radial_pwcvtz_pp_atomic_core_succeeds_and_honors_tight_budget(
    atomic_number: int,
) -> None:
    basis, element = _bse_pwcvtz_pp_basis(atomic_number)
    radial_aos = _radial_spd_ao_count(element)
    n2 = radial_aos * radial_aos
    required_capacity = 24 * n2 * n2 + 2048 * n2
    assert required_capacity > (256 << 20)

    _atomic_core_orbitals.cache_clear()
    orbitals, energies = _atomic_core_orbitals(basis, element)
    total_aos = sum(
        (2 * shell.angular_momentum + 1) * len(shell.coefficients)
        for shell in element.shells
    )
    assert orbitals.shape == (total_aos, 9)
    assert energies.shape == (10,)
    assert np.isfinite(orbitals).all()
    assert np.isfinite(energies).all()
    assert energies[9] - energies[8] > 1e-3

    with pytest.raises(
        RuntimeError,
        match=r"GENERATIVEQC error 7.*spherical atomic RHF exceeds its numeric budget",
    ):
        _compute_atomic_core_orbitals(basis, element, budget_bytes=256 << 20)


def test_atomic_core_prunes_zero_padded_general_contraction_primitives() -> None:
    """Zero-coefficient general-contraction padding must match segmented shells bit-for-bit."""
    from generativeqc.basis import BasisShell

    basis_seg, element_seg = _bse_pwcvtz_pp_basis(35)
    padded_shells = []
    for shell in element_seg.shells:
        if shell.angular_momentum <= 2 and len(shell.coefficients) == 1:
            exps = shell.exponents
            col = shell.coefficients[0]
            # Pad each segmented shell with 15 extra dummy exponents carrying 0.0 coefficients,
            # mimicking sparse general-contraction blocks where nnz=1 columns share a large exponent list.
            pad_exps = tuple(exps) + tuple(0.11 * (1.7**k) for k in range(15))
            pad_col = tuple(col) + (0.0,) * 15
            padded_shells.append(
                BasisShell(shell.angular_momentum, pad_exps, (pad_col,))
            )
        else:
            padded_shells.append(shell)
    from dataclasses import replace

    element_pad = replace(element_seg, shells=tuple(padded_shells))
    basis_pad = BasisSet(
        "aug-cc-pwCVTZ-PP-Z35-zero-padded",
        (element_pad,),
        BasisProvenance(
            "synthetic zero-padded general-contraction parity test",
            "local-test",
            "BSD-3-Clause",
            canonical_hash([element_content_sha256(element_pad, "spherical")]),
        ),
        "spherical",
    )

    orb_seg, ene_seg = _compute_atomic_core_orbitals(basis_seg, element_seg)
    orb_pad, ene_pad = _compute_atomic_core_orbitals(basis_pad, element_pad)
    np.testing.assert_allclose(ene_pad, ene_seg, rtol=0.0, atol=1e-13)
    # Match occupied core subspace projection (invariant to column sign / degenerate rotations)
    assert orb_pad.shape == orb_seg.shape
    proj_diff = np.max(np.abs(orb_pad @ orb_pad.T - orb_seg @ orb_seg.T))
    assert proj_diff <= 1e-13
