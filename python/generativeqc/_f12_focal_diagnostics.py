"""Size-intensive zero-reference focal self-check gates (A/B/C/D) and diagnostic aggregation."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

KCAL_PER_HARTREE = 627.5094740631

# Gate A: SCF & MP2-F12 cross-basis monotonicity thresholds
GATE_A_HF_NONMONOTONIC_RATIO = 0.02
GATE_A_HF_STEP_RATIO_MAX = 0.65
GATE_A_HF_MIN_DT_EH = 1e-4
GATE_A_MP2_NONMONOTONIC_KCAL_PER_E = 0.02

# Gate B: (T) & Delta-CC cross-basis consistency thresholds
GATE_B_ORDT_DIFF_UPPER_KCAL_PER_E = 0.0
GATE_B_ORDT_DIFF_LOWER_KCAL_PER_E = -0.60
GATE_B_ORDT_MP2_RATIO_MAX = 0.095
GATE_B_ORDT_MP2_MIN_DENOM_EH = 1e-3
GATE_B_CC_INC_DIFF_KCAL_PER_E = 1.0
GATE_B_ORD_HF_DIFF_WARN_KCAL_PER_E = 5.0

# Gate C: CABS singles positivity & anion boundness
GATE_C_CABS_POSITIVE_KCAL_PER_E = 0.01

# Gate D: Multireference & spin-contamination soft thresholds
GATE_D_D1_WARN = 0.05
GATE_D_MAX_T2_WARN = 0.12
GATE_D_SPIN_CONTAM_WARN = 0.15


@dataclass(frozen=True)
class FocalSelfCheckReport:
    """Structured zero-reference size-intensive gate assessment for one focal point."""

    passed: bool
    quarantined: bool
    quarantine_reasons: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    n_valence_electrons: int = 0
    gate_a: dict[str, Any] = field(default_factory=dict)
    gate_b: dict[str, Any] = field(default_factory=dict)
    gate_c: dict[str, Any] = field(default_factory=dict)
    gate_d: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "quarantined": self.quarantined,
            "quarantine_reasons": list(self.quarantine_reasons),
            "warnings": list(self.warnings),
            "n_valence_electrons": self.n_valence_electrons,
            "gate_a": dict(self.gate_a),
            "gate_b": dict(self.gate_b),
            "gate_c": dict(self.gate_c),
            "gate_d": dict(self.gate_d),
            "diagnostics": dict(self.diagnostics),
        }


def _finite(val: float | None) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def evaluate_zero_reference_gates(
    *,
    n_valence_electrons: int,
    charge: int = 0,
    hf_D: float | None = None,
    hf_T: float | None = None,
    hf_Q: float | None = None,
    hf_cabs_D: float | None = None,
    hf_cabs_T: float | None = None,
    hf_cabs_Q: float | None = None,
    mp2_f12_D: float | None = None,
    mp2_f12_T: float | None = None,
    mp2_f12_Q: float | None = None,
    cc_inc_D: float | None = None,
    cc_inc_T: float | None = None,
    ordT_D: float | None = None,
    ordT_T: float | None = None,
    hf_ord_D: float | None = None,
    hf_ord_T: float | None = None,
    homo_energy_hartree: float | None = None,
    homo_alpha_hartree: float | None = None,
    homo_beta_hartree: float | None = None,
    s_squared: float | None = None,
    spin_contamination: float | None = None,
    t1_diagnostic: float | None = None,
    d1_diagnostic: float | None = None,
    max_abs_t1: float | None = None,
    max_abs_t2: float | None = None,
    external_stability: dict[str, Any] | None = None,
) -> FocalSelfCheckReport:
    """Evaluate all size-intensive zero-reference gates (A, B, C, D).

    Hard quarantine triggers (Gates A/B/C hard errors):
      - Gate A: non-monotonic SCF (Delta_HF_TQ > +0.02 * |Delta_HF_DT|) or
        non-monotonic MP2-F12 ((MP2_Q - MP2_T) / N_ve > +0.02 kcal/mol/e).
      - Gate B: non-monotonic or explosive (T) ((ordT_T - ordT_D) / N_ve > 0 or < -0.60 kcal/mol/e),
        pathological (T)/MP2-F12 ratio (< 0 or > 0.095), or excessive Delta-CC jump
        (|cc_inc_T - cc_inc_D| / N_ve > 1.0 kcal/mol/e).
      - Gate C: positive CABS singles energy (E_CABS / N_ve > +0.01 kcal/mol/e).

    Soft warnings (non-quarantining unless coupled with hard triggers):
      - Gate A slow HF convergence (|Delta_HF_TQ / Delta_HF_DT| > 0.65)
      - Gate B ordinary-vs-F12 HF reference cross-check discrepancy
      - Gate C unbound anion (charge < 0 and HOMO > 0)
      - Gate D multireference / spin contamination (D1 > 0.05, max|T2| > 0.12, Delta<S^2> > 0.15)
    """
    n_ve = max(1, int(n_valence_electrons))
    hard_reasons: list[str] = []
    warnings: list[str] = []

    hf_d, hf_t, hf_q = _finite(hf_D), _finite(hf_T), _finite(hf_Q)
    hfc_d, hfc_t, hfc_q = _finite(hf_cabs_D), _finite(hf_cabs_T), _finite(hf_cabs_Q)
    m_d, m_t, m_q = _finite(mp2_f12_D), _finite(mp2_f12_T), _finite(mp2_f12_Q)
    cc_d, cc_t = _finite(cc_inc_D), _finite(cc_inc_T)
    ot_d, ot_t = _finite(ordT_D), _finite(ordT_T)
    hfo_d, hfo_t = _finite(hf_ord_D), _finite(hf_ord_T)

    # --- Gate A: SCF & MP2-F12 cross-basis monotonicity ---
    gate_a: dict[str, Any] = {"hard_flags": [], "warnings": []}
    if hf_d is not None and hf_t is not None and hf_q is not None:
        dhf_dt = hf_t - hf_d
        dhf_tq = hf_q - hf_t
        abs_dt = abs(dhf_dt)
        ratio = (dhf_tq / abs_dt) if abs_dt > GATE_A_HF_MIN_DT_EH else None
        gate_a["delta_hf_dt_eh"] = dhf_dt
        gate_a["delta_hf_tq_eh"] = dhf_tq
        gate_a["delta_hf_tq_over_abs_dt"] = ratio
        if abs_dt > GATE_A_HF_MIN_DT_EH and dhf_tq > GATE_A_HF_NONMONOTONIC_RATIO * abs_dt:
            flag = f"gate_a_hf_nonmonotonic(ratio={ratio:+.4f})"
            gate_a["hard_flags"].append(flag)
            hard_reasons.append(flag)
        elif ratio is not None and abs(ratio) > GATE_A_HF_STEP_RATIO_MAX:
            w = f"gate_a_hf_slow_convergence(|ratio|={abs(ratio):.4f})"
            gate_a["warnings"].append(w)
            warnings.append(w)
    if m_t is not None and m_q is not None and int(n_valence_electrons) >= 2:
        dmp2_per_e = (m_q - m_t) * KCAL_PER_HARTREE / n_ve
        gate_a["delta_mp2_tq_kcal_per_e"] = dmp2_per_e
        if dmp2_per_e > GATE_A_MP2_NONMONOTONIC_KCAL_PER_E:
            flag = f"gate_a_mp2_nonmonotonic({dmp2_per_e:+.4f} kcal/mol/e)"
            gate_a["hard_flags"].append(flag)
            hard_reasons.append(flag)

    # --- Gate B: (T) & Delta-CC cross-basis consistency + ord vs F12 HF cross-check ---
    gate_b: dict[str, Any] = {"hard_flags": [], "warnings": []}
    if ot_d is not None and ot_t is not None and int(n_valence_electrons) >= 3:
        d_ordt_per_e = (ot_t - ot_d) * KCAL_PER_HARTREE / n_ve
        gate_b["delta_ordT_dt_kcal_per_e"] = d_ordt_per_e
        if (
            d_ordt_per_e > GATE_B_ORDT_DIFF_UPPER_KCAL_PER_E
            or d_ordt_per_e < GATE_B_ORDT_DIFF_LOWER_KCAL_PER_E
        ):
            flag = f"gate_b_ordT_step_out_of_range({d_ordt_per_e:+.4f} kcal/mol/e)"
            gate_b["hard_flags"].append(flag)
            hard_reasons.append(flag)
    if ot_t is not None and m_t is not None and int(n_valence_electrons) >= 3:
        if abs(m_t) > GATE_B_ORDT_MP2_MIN_DENOM_EH:
            t_over_mp2 = ot_t / m_t
            gate_b["ordT_T_over_mp2_f12_T"] = t_over_mp2
            if t_over_mp2 < 0.0 or t_over_mp2 > GATE_B_ORDT_MP2_RATIO_MAX:
                flag = f"gate_b_ordT_mp2_ratio_out_of_range({t_over_mp2:+.4f})"
                gate_b["hard_flags"].append(flag)
                hard_reasons.append(flag)
    if cc_d is not None and cc_t is not None and int(n_valence_electrons) >= 2:
        dcc_per_e = abs(cc_t - cc_d) * KCAL_PER_HARTREE / n_ve
        gate_b["abs_delta_cc_inc_dt_kcal_per_e"] = dcc_per_e
        if dcc_per_e > GATE_B_CC_INC_DIFF_KCAL_PER_E:
            flag = f"gate_b_cc_inc_jump({dcc_per_e:.4f} kcal/mol/e)"
            gate_b["hard_flags"].append(flag)
            hard_reasons.append(flag)
    if hfo_d is not None and hf_d is not None:
        diff_d = (hfo_d - hf_d) * KCAL_PER_HARTREE / n_ve
        gate_b["hf_ord_minus_f12_D_kcal_per_e"] = diff_d
        if diff_d < -GATE_B_ORD_HF_DIFF_WARN_KCAL_PER_E:
            w = f"gate_b_hf_ord_D_below_f12_D({diff_d:+.4f} kcal/mol/e)"
            gate_b["warnings"].append(w)
            warnings.append(w)
    if hfo_t is not None and hf_t is not None:
        diff_t = (hfo_t - hf_t) * KCAL_PER_HARTREE / n_ve
        gate_b["hf_ord_minus_f12_T_kcal_per_e"] = diff_t
        if diff_t < -GATE_B_ORD_HF_DIFF_WARN_KCAL_PER_E:
            w = f"gate_b_hf_ord_T_below_f12_T({diff_t:+.4f} kcal/mol/e)"
            gate_b["warnings"].append(w)
            warnings.append(w)

    # --- Gate C: CABS singles positivity & anion boundness ---
    gate_c: dict[str, Any] = {"hard_flags": [], "warnings": [], "hf_unbound_anion": False}
    for card, e_hfc, e_hf in (("D", hfc_d, hf_d), ("T", hfc_t, hf_t), ("Q", hfc_q, hf_q)):
        if e_hfc is not None and e_hf is not None:
            cabs_per_e = (e_hfc - e_hf) * KCAL_PER_HARTREE / n_ve
            gate_c[f"e_cabs_{card}_kcal_per_e"] = cabs_per_e
            if cabs_per_e > GATE_C_CABS_POSITIVE_KCAL_PER_E:
                flag = f"gate_c_positive_cabs_{card}({cabs_per_e:+.4f} kcal/mol/e)"
                gate_c["hard_flags"].append(flag)
                hard_reasons.append(flag)
    homo_val = _finite(homo_energy_hartree)
    gate_c["homo_energy_hartree"] = homo_val
    if int(charge) < 0 and homo_val is not None and homo_val > 0.0:
        gate_c["hf_unbound_anion"] = True
        w = f"hf_unbound_anion(HOMO={homo_val:+.4f} Eh)"
        gate_c["warnings"].append(w)
        warnings.append(w)

    # --- Gate D: Multireference & spin-contamination soft flags ---
    gate_d: dict[str, Any] = {"warnings": []}
    d1_val = _finite(d1_diagnostic)
    t1_val = _finite(t1_diagnostic)
    mt1_val = _finite(max_abs_t1)
    mt2_val = _finite(max_abs_t2)
    s2_val = _finite(s_squared)
    sc_val = _finite(spin_contamination)
    if d1_val is not None and d1_val > GATE_D_D1_WARN:
        w = f"gate_d_multireference_d1({d1_val:.4f})"
        gate_d["warnings"].append(w)
        warnings.append(w)
    if mt2_val is not None and mt2_val > GATE_D_MAX_T2_WARN:
        w = f"gate_d_multireference_t2({mt2_val:.4f})"
        gate_d["warnings"].append(w)
        warnings.append(w)
    if sc_val is not None and sc_val > GATE_D_SPIN_CONTAM_WARN:
        w = f"gate_d_spin_contamination({sc_val:.4f})"
        gate_d["warnings"].append(w)
        warnings.append(w)
    if external_stability is not None and external_stability.get("external_stable") is False:
        w = f"gate_d_rhf_to_uhf_external_unstable(dE={external_stability.get('energy_lowering_hartree')})"
        gate_d["warnings"].append(w)
        warnings.append(w)

    diagnostics = {
        "homo_energy_hartree": homo_val,
        "homo_alpha_hartree": _finite(homo_alpha_hartree),
        "homo_beta_hartree": _finite(homo_beta_hartree),
        "s_squared": s2_val,
        "spin_contamination": sc_val,
        "t1_diagnostic": t1_val,
        "d1_diagnostic": d1_val,
        "max_abs_t1": mt1_val,
        "max_abs_t2": mt2_val,
        "external_stability": external_stability,
    }
    quarantined = len(hard_reasons) > 0
    return FocalSelfCheckReport(
        passed=not quarantined,
        quarantined=quarantined,
        quarantine_reasons=tuple(hard_reasons),
        warnings=tuple(warnings),
        n_valence_electrons=int(n_valence_electrons),
        gate_a=gate_a,
        gate_b=gate_b,
        gate_c=gate_c,
        gate_d=gate_d,
        diagnostics=diagnostics,
    )
