"""Gate 1 unit tests for Z<=13 frozen core, SCF/CC diagnostics, zero-reference gates, l_aux=5 admission, and ext-Fock bounds."""

from __future__ import annotations

import math

import numpy as np
import pytest

from generativeqc._f12_focal_diagnostics import (
    KCAL_PER_HARTREE,
    evaluate_zero_reference_gates,
)
from generativeqc._f12_focal_reference import FocalReference, reference_diagnostics
from generativeqc._f12_focal_singles import _singles_from_fock
from generativeqc._f12_frozen_core import (
    FROZEN_CORE_DEFINITION_VERSION,
    cv_active_frozen_orbitals_for_atom,
    frozen_core_orbitals_for_atom,
    frozen_core_spd_orbitals_for_atom,
)
from generativeqc.basis import BasisProvenance, BasisSet, BasisShell, ElementBasis
from generativeqc.basis_capabilities import basis_capability


def test_shallow_semicore_z_le_13_unification() -> None:
    assert FROZEN_CORE_DEFINITION_VERSION == 3
    for z in (11, 12, 13):
        assert frozen_core_orbitals_for_atom(z) == 1
        assert frozen_core_spd_orbitals_for_atom(z) == 1
        assert cv_active_frozen_orbitals_for_atom(z) == 1
    for z in (14, 15, 16, 17, 18):
        assert frozen_core_orbitals_for_atom(z) == 5
        assert frozen_core_spd_orbitals_for_atom(z) == 5
        assert cv_active_frozen_orbitals_for_atom(z) == 1


def test_reference_diagnostics_homo_and_spin_contamination() -> None:
    # Unsorted occupied energies (simulating post-core-permutation frame)
    ov = np.eye(3, dtype=np.float64)
    c_rhf = np.eye(3, dtype=np.float64)[None, :, :]
    eps_rhf = np.array([[-0.4, -20.0, 0.25]], dtype=np.float64)
    ref_rhf = FocalReference(
        energy=-10.0,
        forces=None,
        overlap=ov,
        hcore=ov,
        coefficients=c_rhf,
        orbital_energies=eps_rhf,
        density=np.zeros((1, 3, 3)),
        fock=np.zeros((1, 3, 3)),
        occupied=(2,),
        iterations=5,
        executed_backend="cpu_reference",
        surface_id="s",
        basis_id="b",
        orbital_id="o",
        jk_fit_id="j",
    )
    d_rhf = reference_diagnostics(ref_rhf)
    assert d_rhf["homo_energy_hartree"] == pytest.approx(-0.4)
    assert d_rhf["lumo_energy_hartree"] == pytest.approx(0.25)
    assert d_rhf["s_squared"] == 0.0
    assert d_rhf["spin_contamination"] == 0.0

    # UHF doublet with controlled alpha/beta orbital tilt -> exact analytical spin contamination
    theta = 0.2
    ca = np.eye(3, dtype=np.float64)
    cb = np.array(
        [
            [math.cos(theta), 0.0, -math.sin(theta)],
            [0.0, 1.0, 0.0],
            [math.sin(theta), 0.0, math.cos(theta)],
        ],
        dtype=np.float64,
    )
    ref_uhf = FocalReference(
        energy=-10.0,
        forces=None,
        overlap=ov,
        hcore=ov,
        coefficients=np.stack([ca, cb], axis=0),
        orbital_energies=np.array([[-1.0, -0.3, 0.5], [-0.9, 0.4, 0.6]], dtype=np.float64),
        density=np.zeros((2, 3, 3)),
        fock=np.zeros((2, 3, 3)),
        occupied=(2, 1),
        iterations=7,
        executed_backend="cpu_reference",
        surface_id="s",
        basis_id="b",
        orbital_id="o",
        jk_fit_id="j",
    )
    d_uhf = reference_diagnostics(ref_uhf)
    expected_contam = 1.0 - math.cos(theta) ** 2
    assert d_uhf["homo_alpha_hartree"] == pytest.approx(-0.3)
    assert d_uhf["homo_beta_hartree"] == pytest.approx(-0.9)
    assert d_uhf["homo_energy_hartree"] == pytest.approx(-0.3)
    assert d_uhf["s_squared_exact"] == pytest.approx(0.75)
    assert d_uhf["spin_contamination"] == pytest.approx(expected_contam, abs=1e-12)
    assert d_uhf["s_squared"] == pytest.approx(0.75 + expected_contam, abs=1e-12)


def test_zero_reference_gates_pass_triggers_and_size_invariance() -> None:
    clean_kwargs = dict(
        n_valence_electrons=8,
        charge=0,
        hf_D=-76.0600,
        hf_T=-76.0670,
        hf_Q=-76.0680,
        hf_cabs_D=-76.0650,
        hf_cabs_T=-76.0675,
        hf_cabs_Q=-76.0681,
        mp2_f12_D=-0.3100,
        mp2_f12_T=-0.3150,
        mp2_f12_Q=-0.3160,
        cc_inc_D=-0.0050,
        cc_inc_T=-0.0045,
        ordT_D=-0.0070,
        ordT_T=-0.0090,
        hf_ord_D=-76.0400,
        hf_ord_T=-76.0600,
        homo_energy_hartree=-0.45,
        s_squared=0.0,
        spin_contamination=0.0,
        t1_diagnostic=0.011,
        d1_diagnostic=0.022,
        max_abs_t1=0.015,
        max_abs_t2=0.045,
    )
    ok = evaluate_zero_reference_gates(**clean_kwargs)
    assert ok.passed is True
    assert ok.quarantined is False
    assert ok.warnings == ()

    # Size-invariance: doubling extensive energies & N_ve gives identical intensive ratios
    doubled = {
        k: (2 * v if k == "n_valence_electrons" or k.startswith(("hf_", "mp2_", "cc_", "ordT_")) else v)
        for k, v in clean_kwargs.items()
    }
    ok2 = evaluate_zero_reference_gates(**doubled)
    assert ok2.passed is True
    assert ok2.gate_a["delta_mp2_tq_kcal_per_e"] == pytest.approx(
        ok.gate_a["delta_mp2_tq_kcal_per_e"]
    )
    assert ok2.gate_b["delta_ordT_dt_kcal_per_e"] == pytest.approx(
        ok.gate_b["delta_ordT_dt_kcal_per_e"]
    )
    assert ok2.gate_c["e_cabs_D_kcal_per_e"] == pytest.approx(ok.gate_c["e_cabs_D_kcal_per_e"])

    # Gate A hard trigger: non-monotonic MP2_Q > MP2_T
    bad_a = evaluate_zero_reference_gates(**{**clean_kwargs, "mp2_f12_Q": -0.3100})
    assert bad_a.quarantined is True
    assert any("gate_a_mp2_nonmonotonic" in r for r in bad_a.quarantine_reasons)

    # Gate A hard trigger: non-monotonic HF_Q > HF_T + 0.02*|Delta_HF_DT|
    bad_a_hf = evaluate_zero_reference_gates(**{**clean_kwargs, "hf_Q": -76.0650})
    assert bad_a_hf.quarantined is True
    assert any("gate_a_hf_nonmonotonic" in r for r in bad_a_hf.quarantine_reasons)

    # Gate B hard trigger: ordT_T > ordT_D (wrong sign step) and ratio > 0.095
    bad_b = evaluate_zero_reference_gates(**{**clean_kwargs, "ordT_T": -0.0060})
    assert bad_b.quarantined is True
    assert any("gate_b_ordT_step_out_of_range" in r for r in bad_b.quarantine_reasons)

    # Gate C hard trigger: positive CABS singles energy
    bad_c = evaluate_zero_reference_gates(**{**clean_kwargs, "hf_cabs_T": -76.0600})
    assert bad_c.quarantined is True
    assert any("gate_c_positive_cabs_T" in r for r in bad_c.quarantine_reasons)

    # Gate C soft warning: unbound anion does NOT quarantine on its own
    anion = evaluate_zero_reference_gates(
        **{**clean_kwargs, "charge": -1, "homo_energy_hartree": 0.08}
    )
    assert anion.quarantined is False
    assert anion.gate_c["hf_unbound_anion"] is True
    assert any("hf_unbound_anion" in w for w in anion.warnings)

    # Gate D soft warnings: D1 > 0.05, max|T2| > 0.12, spin_contamination > 0.15
    mr = evaluate_zero_reference_gates(
        **{**clean_kwargs, "d1_diagnostic": 0.08, "max_abs_t2": 0.18, "spin_contamination": 0.25}
    )
    assert mr.quarantined is False
    assert len(mr.gate_d["warnings"]) == 3


def test_extended_fock_scale_aware_guard() -> None:
    spectrum = np.array([-105.0, -5.0, 2.0, 300.0], dtype=np.float64)
    # 3.5e-8 drift in high-energy virtual block on max|eps|=300 Eh is within 2e-8 + 2e-10*300 = 8e-8
    fock_ok = np.diag([-105.0, -5.0, 2.0, 300.0, 10.0])
    fock_ok[3, 3] += 3.5e-8
    _, e_s, err, _ = _singles_from_fock(fock_ok, spectrum, 2, False, False, None)
    assert math.isfinite(e_s)
    assert err == pytest.approx(3.5e-8, rel=1e-3)

    # Same 3.5e-8 drift in occupied block MUST still be rejected (> 2e-8 strict occ bound)
    fock_bad_occ = np.diag([-105.0, -5.0, 2.0, 300.0, 10.0])
    fock_bad_occ[0, 1] = fock_bad_occ[1, 0] = 3.5e-8
    with pytest.raises(ValueError, match="extended Fock does not reproduce"):
        _singles_from_fock(fock_bad_occ, spectrum, 2, False, False, None)

    # Large virtual mismatch (1e-5) MUST still be rejected
    fock_bad_vir = np.diag([-105.0, -5.0, 2.0, 300.0, 10.0])
    fock_bad_vir[3, 3] += 1e-5
    with pytest.raises(ValueError, match="extended Fock does not reproduce"):
        _singles_from_fock(fock_bad_vir, spectrum, 2, False, False, None)


def test_auxiliary_h_shell_l5_admitted_across_cuda_df_consumers() -> None:
    aux = BasisSet(
        name="synthetic-h-aux",
        elements=(
            ElementBasis(
                atomic_number=13,
                nuclear_charge=13,
                shells=(
                    BasisShell(angular_momentum=0, exponents=(1.0,), coefficients=((1.0,),)),
                    BasisShell(angular_momentum=5, exponents=(0.8,), coefficients=((1.0,),)),
                ),
            ),
        ),
        provenance=BasisProvenance(source="test", version="1", license="MIT", checksum="0" * 64),
        representation="spherical",
    )
    atoms = (("Al", (0.0, 0.0, 0.0)),)
    for consumer in ("full_df", "scf_df", "correlation_df"):
        for op in ("df_metric", "df_three_center"):
            for order in (0, 1):
                rep = basis_capability(
                    aux,
                    atoms,
                    backend="cuda",
                    operator=op,
                    derivative_order=order,
                    role="auxiliary",
                    consumer=consumer,
                )
                assert rep["eligible"] is True, (consumer, op, order, rep)
                assert rep["max_angular_momentum"] == 5
                assert rep["max_supported_angular_momentum"] == 5


def test_spin_blocked_uhf_triples_16_slot_telemetry_decoding() -> None:
    from generativeqc._f12_focal_ucc_triples import _triples_execution_telemetry

    # 16-slot UHF triples v2 buffer: slots 0..9 standard, 10..11 split3/reverse, 12..15 T1/D1/maxT1/maxT2
    slots = np.array(
        [0.0, 0.0, 0.0, 42.0, 0.5, 0.8, 0.0, 0.0, 12.0, 0.0, 0.0, 0.0, 0.015, 0.032, 0.02, 0.05],
        dtype=np.float64,
    )
    tel = _triples_execution_telemetry(
        slots, forces=False, fp32_requested=False, spatial_cuda=False, cpu=False, schedule=None
    )
    assert tel["w_precision_schedule"] == "fp64"
    assert tel["triples_fp64_gemms"] == 42

