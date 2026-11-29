"""Native Delta-CV CPHF MINRES solve against SciPy and a dense oracle (host reference)."""

from __future__ import annotations

import ctypes as ct
import pickle

import numpy as np
import pytest

from generativeqc._f12_cv_dfmp2_native import (
    DeltaCVCphfBreakdown,
    DeltaCVCphfDiagnostics,
    DeltaCVCphfNotConverged,
    DeltaCVCphfResidualError,
    NativeStatusError,
    bind_delta_cv_native,
)

_RTOL = 1e-12
_GAP_FLOOR = 1e-2
_RESIDUAL_RTOL = 1e-9


@pytest.fixture(scope="module")
def host_bindings():
    from conftest import f12_host_shell

    aot = bind_delta_cv_native(f12_host_shell(), host_reference=True)
    if aot is None:
        pytest.skip("Delta-CV host-reference kernels are disabled")
    return aot


def _system(seed: int, q: int, n: int, oa: int, ob: int, restricted: bool):
    """Symmetric DF factors and positive gaps make the CPHF operator SPD."""
    rng = np.random.default_rng(seed)

    def factors():
        raw = rng.standard_normal((q, n, n))
        return 0.15 * 0.5 * (raw + raw.transpose(0, 2, 1))

    def gaps(o):
        occupied = -2.0 + 1.5 * rng.random(o)
        virtual = 0.2 + 2.8 * rng.random(n - o)
        return virtual[:, None] - occupied[None, :]

    df_a = factors()
    gap_a = gaps(oa) if oa else None
    df_b = None if restricted else factors()
    gap_b = None if restricted or ob == 0 else gaps(ob)
    sizes = [(n - oa) * oa] + ([] if restricted or ob == 0 else [(n - ob) * ob])
    rhs = rng.standard_normal(sum(sizes))
    return df_a, df_b, gap_a, gap_b, rhs


def _matvec(aot, system, oa, ob, restricted):
    df_a, df_b, gap_a, gap_b, _ = system
    n = df_a.shape[1]
    va, vb = n - oa, n - ob
    ra = va * oa

    def apply(vector: np.ndarray) -> np.ndarray:
        ta = vector[:ra].reshape(va, oa)
        tb = None if restricted or ob == 0 else vector[ra:].reshape(vb, ob)
        out_a, out_b = aot.run_cphf_matvec(
            df_a, df_b, gap_a, gap_b, ta, tb, oa, ob, restricted=restricted
        )
        parts = [out_a.ravel()]
        if tb is not None:
            parts.append(out_b.ravel())
        return np.concatenate(parts)

    return apply


def _scipy_reference(aot, system, oa, ob, restricted):
    from scipy.sparse.linalg import LinearOperator, minres

    _, _, gap_a, gap_b, rhs = system
    r = rhs.size
    gap = np.concatenate([g.ravel() for g in (gap_a, gap_b) if g is not None])
    inv_diag = 1.0 / np.maximum(np.abs(gap), _GAP_FLOOR)
    apply = _matvec(aot, system, oa, ob, restricted)
    count = [0]

    def callback(_x):
        count[0] += 1

    z, info = minres(
        LinearOperator((r, r), matvec=apply, dtype=np.float64),
        rhs,
        M=LinearOperator((r, r), matvec=lambda x: x * inv_diag, dtype=np.float64),
        rtol=_RTOL,
        maxiter=max(128, 4 * r),
        callback=callback,
    )
    assert info == 0
    dense = np.column_stack([apply(e) for e in np.eye(r)])
    return z, count[0], dense


def _solve(aot, system, oa, ob, restricted, **kwargs):
    df_a, df_b, gap_a, gap_b, rhs = system
    options = {
        "rtol": _RTOL,
        "maxiter": max(128, 4 * rhs.size),
        "gap_floor": _GAP_FLOOR,
        "residual_rtol": _RESIDUAL_RTOL,
    }
    options.update(kwargs)
    return aot.run_cphf_solve(
        df_a, df_b, gap_a, gap_b, rhs, oa, ob, restricted=restricted, **options
    )


@pytest.mark.parametrize(
    ("q", "n", "oa", "ob", "restricted"),
    [(6, 10, 3, 3, True), (6, 10, 3, 2, False), (5, 7, 1, 0, False)],
    ids=["rhf", "uhf", "uhf-empty-beta"],
)
def test_solve_matches_scipy_minres_and_dense_oracle(host_bindings, q, n, oa, ob, restricted):
    system = _system(11 + n + oa + ob, q, n, oa, ob, restricted)
    z_ref, iterations, dense = _scipy_reference(host_bindings, system, oa, ob, restricted)
    rhs = system[-1]

    z, diag = _solve(host_bindings, system, oa, ob, restricted)

    assert np.allclose(dense, dense.T, rtol=0, atol=1e-13)
    np.testing.assert_allclose(z, np.linalg.solve(dense, rhs), rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(z, z_ref, rtol=1e-10, atol=1e-13)
    assert diag.istop == 1 and diag.info == 0 and diag.status == 0
    assert diag.iterations == iterations
    assert diag.applies == iterations + 1
    assert diag.dimension == rhs.size
    assert diag.true_residual <= _RESIDUAL_RTOL * max(1.0, np.linalg.norm(rhs))
    np.testing.assert_allclose(diag.true_residual, np.linalg.norm(dense @ z - rhs), atol=1e-14)
    np.testing.assert_allclose(diag.bnorm, np.linalg.norm(rhs), rtol=1e-14)
    assert diag.resident and diag.residency_reason == 0


def test_solve_is_deterministic(host_bindings):
    system = _system(3, 6, 10, 3, 2, False)
    first, d1 = _solve(host_bindings, system, 3, 2, False)
    second, d2 = _solve(host_bindings, system, 3, 2, False)
    assert np.array_equal(first, second) and d1 == d2


def test_overflowing_operator_fails_at_the_first_non_finite_krylov_scalar(host_bindings):
    df_a, df_b, gap_a, gap_b, rhs = _system(7, 6, 10, 3, 3, True)
    with pytest.raises(DeltaCVCphfNotConverged) as caught:
        _solve(host_bindings, (df_a * 1e200, df_b, gap_a, gap_b, rhs), 3, 3, True)
    assert isinstance(caught.value, RuntimeError)
    assert caught.value.status == 12
    assert caught.value.iterations == 1
    assert caught.value.diagnostics.applies == 1


def test_iteration_limit_raises_not_converged(host_bindings):
    system = _system(9, 6, 10, 3, 2, False)
    with pytest.raises(DeltaCVCphfNotConverged, match=r"did not converge \(2\)") as caught:
        _solve(host_bindings, system, 3, 2, False, maxiter=2)
    assert caught.value.status == 0
    assert caught.value.istop == 6 and caught.value.iterations == 2
    assert caught.value.diagnostics.info == 2


def test_true_residual_acceptance_raises_residual_error(host_bindings):
    system = _system(13, 6, 10, 3, 3, True)
    with pytest.raises(DeltaCVCphfResidualError, match="exceeds tolerance") as caught:
        _solve(host_bindings, system, 3, 3, True, residual_rtol=1e-30)
    assert isinstance(caught.value, ValueError)
    assert caught.value.residual > caught.value.tolerance
    assert caught.value.istop == 1


def test_invalid_arguments_are_rejected(host_bindings):
    df_a, df_b, gap_a, gap_b, rhs = _system(17, 6, 10, 3, 3, True)
    with pytest.raises(ValueError, match="right-hand side"):
        host_bindings.run_cphf_solve(
            df_a, None, gap_a, None, rhs[:-1], 3, 3, restricted=True, rtol=_RTOL,
            maxiter=50, gap_floor=_GAP_FLOOR, residual_rtol=_RESIDUAL_RTOL,
        )
    with pytest.raises(ValueError, match="gap_floor"):
        host_bindings.run_cphf_solve(
            df_a, None, gap_a, None, rhs, 3, 3, restricted=True, rtol=_RTOL,
            maxiter=50, gap_floor=0.0, residual_rtol=_RESIDUAL_RTOL,
        )
    with pytest.raises(ValueError, match="maxiter"):
        host_bindings.run_cphf_solve(
            df_a, None, gap_a, None, rhs, 3, 3, restricted=True, rtol=_RTOL,
            maxiter=0, gap_floor=_GAP_FLOOR, residual_rtol=_RESIDUAL_RTOL,
        )


def _status_bindings(host_bindings, status: int, istop: int = 0):
    """Bindings whose solve reports a fixed native status and MINRES record."""
    import dataclasses

    @ct.CFUNCTYPE(ct.c_int, *([ct.c_int] * 7 + [ct.c_uint64] + [ct.c_double] * 2
                              + [ct.POINTER(ct.c_double)] * 7))
    def fake(*args):
        record = args[-1]
        record[0] = istop
        record[1] = 3
        record[19] = status
        return status

    return dataclasses.replace(host_bindings, cphf_solve=fake), fake


@pytest.mark.parametrize(
    ("status", "reason"),
    [(10, "indefinite preconditioner"), (11, "non-symmetric matrix")],
)
def test_lanczos_breakdowns_raise_value_errors(host_bindings, status, reason):
    bindings, _keep = _status_bindings(host_bindings, status)
    df_a, _, gap_a, _, rhs = _system(19, 6, 10, 3, 3, True)
    with pytest.raises(DeltaCVCphfBreakdown, match=reason) as caught:
        _solve(bindings, (df_a, None, gap_a, None, rhs), 3, 3, True)
    assert isinstance(caught.value, ValueError)
    assert caught.value.status == status and caught.value.iterations == 3


def test_other_native_statuses_raise_typed_runtime_errors(host_bindings):
    bindings, _keep = _status_bindings(host_bindings, 4)
    df_a, _, gap_a, _, rhs = _system(23, 6, 10, 3, 3, True)
    with pytest.raises(NativeStatusError, match="cphf_solve failed with status 4") as caught:
        _solve(bindings, (df_a, None, gap_a, None, rhs), 3, 3, True)
    assert isinstance(caught.value, RuntimeError) and caught.value.status == 4
    restored = pickle.loads(pickle.dumps(caught.value))
    assert type(restored) is NativeStatusError
    assert restored.status == 4 and restored.detail == caught.value.detail


def test_diagnostics_record_round_trips_in_abi_order():
    record = np.arange(24, dtype=np.float64)
    diag = DeltaCVCphfDiagnostics.from_record(record)
    assert diag.istop == 0 and diag.iterations == 1 and diag.true_residual == 9.0
    assert diag.resident is True and diag.status == 19 and diag.resident_bytes == 23
