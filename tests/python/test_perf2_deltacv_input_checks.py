"""Native Delta-CV kernels reject non-finite values in every input array they read."""

from __future__ import annotations

import pickle
from typing import TYPE_CHECKING

import numpy as np
import pytest

if TYPE_CHECKING:
    from collections.abc import Callable

    from generativeqc._f12_cv_dfmp2_native import DeltaCVNativeBindings

# Unrestricted dimensions with a Q chunk of two rows, so non-finite values in the last
# auxiliary rows reach the kernels in the final streamed chunk.
_Q, _N, _OA, _OB = 5, 9, 3, 2
_VA, _VB = _N - _OA, _N - _OB
_CHUNK = 2


def _symmetric(rng: np.random.Generator, *shape: int) -> np.ndarray:
    raw = rng.standard_normal(shape)
    return 0.5 * (raw + np.swapaxes(raw, -1, -2))


def _inputs(stage: str, rng: np.random.Generator) -> dict[str, np.ndarray]:
    q, n, oa, ob, va, vb = _Q, _N, _OA, _OB, _VA, _VB

    def normal(*shape: int) -> np.ndarray:
        return rng.standard_normal(shape)

    def gaps(o: int) -> np.ndarray:
        return (0.2 + 2.8 * rng.random(n - o))[:, None] + (0.5 + 1.5 * rng.random(o))[None, :]

    if stage == "df_jk_fock":
        return {
            "B_jk": _symmetric(rng, q, n, n),
            "D_tot": _symmetric(rng, n, n),
            "Co_a": normal(n, oa),
            "Co_b": normal(n, ob),
        }
    if stage == "mp2_factors_fwd":
        return {
            "ao_coulomb": _symmetric(rng, q, n, n),
            "whitener": normal(q, q),
            "co": normal(n, oa),
            "cv": normal(n, va),
        }
    if stage == "mp2_factors_rev":
        return {
            "ao_coulomb": _symmetric(rng, q, n, n),
            "whitener": normal(q, q),
            "co": normal(n, oa),
            "cv": normal(n, va),
            "B": normal(q, oa, va),
            "bar_B": normal(q, oa, va),
        }
    if stage == "mp2_pairs":
        return {
            "B_a": 0.3 * normal(q, oa, va),
            "B_b": 0.3 * normal(q, ob, vb),
            "eo_a": -2.0 + rng.random(oa),
            "eo_b": -2.0 + rng.random(ob),
            "ev_a": 0.5 + rng.random(va),
            "ev_b": 0.5 + rng.random(vb),
        }
    if stage == "jk_mo_fock_fwd":
        return {
            "ao_coulomb": _symmetric(rng, q, n, n),
            "hcore_ao": _symmetric(rng, n, n),
            "whitener": normal(q, q),
            "C_a": normal(n, n),
            "C_b": normal(n, n),
        }
    if stage == "jk_fock_pullback":
        return {
            "ao_coulomb": _symmetric(rng, q, n, n),
            "hcore_ao": _symmetric(rng, n, n),
            "whitener": normal(q, q),
            "C_a": normal(n, n),
            "C_b": normal(n, n),
            "df_a": _symmetric(rng, q, n, n),
            "df_b": _symmetric(rng, q, n, n),
            "S_a": _symmetric(rng, n, n),
            "S_b": _symmetric(rng, n, n),
        }
    if stage == "cphf_matvec":
        return {
            "df_a": _symmetric(rng, q, n, n),
            "df_b": _symmetric(rng, q, n, n),
            "gap_a": gaps(oa),
            "gap_b": gaps(ob),
            "trial_a": normal(va, oa),
            "trial_b": normal(vb, ob),
        }
    if stage == "cphf_solve":
        return {
            "df_a": 0.15 * _symmetric(rng, q, n, n),
            "df_b": 0.15 * _symmetric(rng, q, n, n),
            "gap_a": gaps(oa),
            "gap_b": gaps(ob),
            "rhs": normal(va * oa + vb * ob),
        }
    if stage == "nuclear_source_weights":
        return {
            "whitener": normal(q, q),
            "C_a": normal(n, n),
            "C_b": normal(n, n),
            "df_a": _symmetric(rng, q, n, n),
            "df_b": _symmetric(rng, q, n, n),
            "p_a": _symmetric(rng, n, n),
            "p_b": _symmetric(rng, n, n),
            "sm_a": _symmetric(rng, n, n),
            "sm_b": _symmetric(rng, n, n),
        }
    raise AssertionError(stage)


def _call(aot: DeltaCVNativeBindings, stage: str) -> Callable[..., object]:
    oa, ob = _OA, _OB
    calls: dict[str, Callable[..., object]] = {
        "df_jk_fock": lambda a: aot.run_df_jk_fock(
            a["B_jk"], a["D_tot"], a["Co_a"], a["Co_b"], restricted=False, q_chunk=_CHUNK
        ),
        "mp2_factors_fwd": lambda a: aot.run_mp2_factors_fwd(
            a["ao_coulomb"], a["whitener"], a["co"], a["cv"], q_chunk=_CHUNK
        ),
        "mp2_factors_rev": lambda a: aot.run_mp2_factors_rev(
            a["ao_coulomb"], a["whitener"], a["co"], a["cv"], a["B"], a["bar_B"], q_chunk=_CHUNK
        ),
        "mp2_pairs": lambda a: aot.run_mp2_pairs(
            restricted=False, need_cotangents=True, sh_a=0, sh_b=0, **a
        ),
        "jk_mo_fock_fwd": lambda a: aot.run_jk_mo_fock_fwd(
            a["ao_coulomb"],
            a["hcore_ao"],
            a["whitener"],
            a["C_a"],
            a["C_b"],
            oa,
            ob,
            restricted=False,
            q_chunk=_CHUNK,
        ),
        "jk_fock_pullback": lambda a: aot.run_jk_fock_pullback(
            a["ao_coulomb"],
            a["hcore_ao"],
            a["whitener"],
            a["C_a"],
            a["C_b"],
            a["df_a"],
            a["df_b"],
            a["S_a"],
            a["S_b"],
            oa,
            ob,
            restricted=False,
            q_chunk=_CHUNK,
        ),
        "cphf_matvec": lambda a: aot.run_cphf_matvec(
            a["df_a"],
            a["df_b"],
            a["gap_a"],
            a["gap_b"],
            a["trial_a"],
            a["trial_b"],
            oa,
            ob,
            restricted=False,
            q_chunk=_CHUNK,
        ),
        "cphf_solve": lambda a: aot.run_cphf_solve(
            a["df_a"],
            a["df_b"],
            a["gap_a"],
            a["gap_b"],
            a["rhs"],
            oa,
            ob,
            restricted=False,
            rtol=1e-12,
            maxiter=256,
            gap_floor=1e-2,
            residual_rtol=1e-9,
            q_chunk=_CHUNK,
        ),
        "nuclear_source_weights": lambda a: aot.run_nuclear_source_weights(
            a["whitener"],
            a["C_a"],
            a["C_b"],
            a["df_a"],
            a["df_b"],
            a["p_a"],
            a["p_b"],
            a["sm_a"],
            a["sm_b"],
            oa,
            ob,
            restricted=False,
            q_chunk=_CHUNK,
        ),
    }
    return calls[stage]


_CASES = [
    (stage, name)
    for stage in (
        "df_jk_fock",
        "mp2_factors_fwd",
        "mp2_factors_rev",
        "mp2_pairs",
        "jk_mo_fock_fwd",
        "jk_fock_pullback",
        "cphf_matvec",
        "cphf_solve",
        "nuclear_source_weights",
    )
    for name in _inputs(stage, np.random.default_rng(0))
]


@pytest.fixture(scope="module", params=["host_reference", "cuda"])
def bindings(request: pytest.FixtureRequest) -> DeltaCVNativeBindings:
    from conftest import configured_test_library, f12_host_shell
    from generativeqc._f12_cv_dfmp2_native import (
        NativeStatusError,
        bind_delta_cv_native,
    )

    if request.param == "host_reference":
        aot = bind_delta_cv_native(f12_host_shell(), host_reference=True)
        if aot is None:
            pytest.skip("Delta-CV host-reference kernels are disabled")
        return aot
    library = configured_test_library("GENERATIVEQC_F12_SHELL_LIBRARY")
    if library is None:
        pytest.skip("configure a CUDA through-i shell for device input checks")
    aot = bind_delta_cv_native(library, host_reference=False)
    probe = _inputs("cphf_matvec", np.random.default_rng(1))
    try:
        _call(aot, "cphf_matvec")(probe)
    except NativeStatusError as exc:
        if exc.status == 3:
            pytest.skip("no usable CUDA device")
        raise
    return aot


@pytest.mark.parametrize(("stage", "name"), _CASES, ids=[f"{s}-{n}" for s, n in _CASES])
def test_non_finite_input_raises_native_input_error(
    bindings: DeltaCVNativeBindings, stage: str, name: str
) -> None:
    from generativeqc._f12_cv_dfmp2_native import DeltaCVNativeInputError

    seed = 7 + _CASES.index((stage, name))
    call = _call(bindings, stage)
    call(_inputs(stage, np.random.default_rng(seed)))
    for index, value in ((-1, np.nan), (0, np.inf)):
        arrays = _inputs(stage, np.random.default_rng(seed))
        arrays[name].flat[index] = value
        with pytest.raises(DeltaCVNativeInputError, match=f"kernel {stage} rejected") as caught:
            call(arrays)
        assert caught.value.status == 1, (index, value)
        assert isinstance(caught.value, ValueError) and isinstance(caught.value, RuntimeError)


def test_native_input_error_round_trips_through_pickle() -> None:
    from generativeqc._f12_cv_dfmp2_native import (
        DeltaCVNativeInputError,
        NativeStatusError,
    )

    error = DeltaCVNativeInputError(1, "kernel cphf_matvec rejected non-finite inputs")
    restored = pickle.loads(pickle.dumps(error))  # noqa: S301
    assert type(restored) is DeltaCVNativeInputError and isinstance(restored, NativeStatusError)
    assert restored.status == 1 and restored.detail == error.detail
