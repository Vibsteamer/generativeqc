"""Condition-number gating for direct full-rank CABS overlap cotangent (Ozaki-4 vs FP64)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import cho_factor, cho_solve

import generativeqc._f12_focal_projector as projector_mod
from generativeqc._f12_focal_projector import (
    OZAKI_CABS_FRAME_COL_NORM_THRESHOLD,
    OZAKI_CABS_OVERLAP_COND_THRESHOLD,
    compensated_cabs_orthonormality,
    direct_full_rank_cabs_overlap_bar,
    full_rank_cabs_overlap_bar,
    needs_compensated_cabs_overlap_bar,
)


def _synthetic_full_rank_cabs(
    seed: int, n: int, obs: int, *, min_eig: float, max_eig: float = 4.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    eigs = np.geomspace(min_eig, max_eig, n)
    s = (q * eigs) @ q.T
    s = 0.5 * (s + s.T)

    chol = cho_factor(s[:obs, :obs], lower=True)
    cross = s[:obs, obs:]
    x = -cho_solve(chol, cross)
    lift = np.vstack((x, np.eye(n - obs)))
    gram = s[obs:, obs:] + cross.T @ x
    gram = 0.5 * (gram + gram.T)
    vals, vecs = np.linalg.eigh(gram)
    assert vals[0] > 0
    frame = lift @ (vecs / np.sqrt(vals))
    for _ in range(2):
        g_oz, _ = compensated_cabs_orthonormality(s, obs, frame)
        frame = frame @ (1.5 * np.eye(n - obs) - 0.5 * g_oz)

    u = s @ rng.normal(scale=0.1, size=(n, 3))
    bar_c = 2.0 * u @ (u.T @ frame)
    return s, frame, bar_c, u


def _exact_slope_check(
    s: np.ndarray, obs: int, u: np.ndarray, bar_s: np.ndarray, *, seed: int, rtol: float
) -> None:
    rng = np.random.default_rng(seed)
    n = len(s)
    solved = np.linalg.solve(s, u)
    solved_o = cho_solve(cho_factor(s[:obs, :obs], lower=True), u[:obs])
    l_s = np.linalg.cholesky(s)
    for _ in range(3):
        raw = rng.normal(size=(n, n))
        d_s = l_s @ (0.5 * (raw + raw.T)) @ l_s.T
        expected = -np.vdot(solved, d_s @ solved) + np.vdot(
            solved_o, d_s[:obs, :obs] @ solved_o
        )
        assert np.vdot(bar_s, d_s) == pytest.approx(expected, rel=rtol, abs=1e-13)


def test_well_conditioned_full_rank_skips_ozaki_and_matches_oracle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s, frame, bar_c, u = _synthetic_full_rank_cabs(20261128, 36, 18, min_eig=1e-3)
    obs = 18
    assert float(np.max(np.linalg.norm(frame, axis=0))) < OZAKI_CABS_FRAME_COL_NORM_THRESHOLD
    assert not needs_compensated_cabs_overlap_bar(s, obs, frame)

    expected_ozaki = full_rank_cabs_overlap_bar(s, obs, frame, bar_c)

    def _forbid_ozaki(*args, **kwargs):
        raise AssertionError("Ozaki-4 must be skipped for well-conditioned full-rank CABS")

    monkeypatch.setattr(projector_mod, "full_rank_cabs_overlap_bar", _forbid_ozaki)
    fast = direct_full_rank_cabs_overlap_bar(s, obs, frame, bar_c)

    assert np.allclose(fast, fast.T, atol=0.0, rtol=0.0)
    rel_diff = np.max(np.abs(fast - expected_ozaki)) / max(1.0, float(np.max(np.abs(expected_ozaki))))
    assert rel_diff <= 1e-12
    _exact_slope_check(s, obs, u, fast, seed=101, rtol=1e-12)


def test_ill_conditioned_diffuse_hits_ozaki_and_preserves_accuracy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s, frame, bar_c, u = _synthetic_full_rank_cabs(20261125, 40, 20, min_eig=2e-9)
    obs = 20
    assert float(np.max(np.linalg.norm(frame, axis=0))) > OZAKI_CABS_FRAME_COL_NORM_THRESHOLD
    assert needs_compensated_cabs_overlap_bar(s, obs, frame)

    calls: list[tuple[int, int]] = []
    real_ozaki = projector_mod.full_rank_cabs_overlap_bar

    def _spy_ozaki(overlap, obs_count, f, fb):
        calls.append((len(overlap), obs_count))
        return real_ozaki(overlap, obs_count, f, fb)

    monkeypatch.setattr(projector_mod, "full_rank_cabs_overlap_bar", _spy_ozaki)
    bar_s = direct_full_rank_cabs_overlap_bar(s, obs, frame, bar_c)

    assert calls == [(40, 20)]
    assert np.allclose(bar_s, bar_s.T, atol=0.0, rtol=0.0)
    _exact_slope_check(s, obs, u, bar_s, seed=202, rtol=1e-8)


def test_ill_conditioned_obs_overlap_hits_ozaki_even_with_moderate_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(77)
    obs, rank = 12, 8
    n = obs + rank
    q_o, _ = np.linalg.qr(rng.normal(size=(obs, obs)))
    s_oo = (q_o * np.geomspace(1e-8, 2.0, obs)) @ q_o.T
    s_oo = 0.5 * (s_oo + s_oo.T)
    s = np.eye(n, dtype=np.float64)
    s[:obs, :obs] = s_oo
    frame = np.vstack((np.zeros((obs, rank)), np.eye(rank)))
    assert float(np.max(np.linalg.norm(frame, axis=0))) == pytest.approx(1.0)
    assert float(np.linalg.cond(s_oo, 1)) > OZAKI_CABS_OVERLAP_COND_THRESHOLD
    assert needs_compensated_cabs_overlap_bar(s, obs, frame)

    u = s @ rng.normal(scale=0.1, size=(n, 2))
    bar_c = 2.0 * u @ (u.T @ frame)
    calls: list[int] = []
    real_ozaki = projector_mod.full_rank_cabs_overlap_bar

    def _spy_ozaki(overlap, obs_count, f, fb):
        calls.append(obs_count)
        return real_ozaki(overlap, obs_count, f, fb)

    monkeypatch.setattr(projector_mod, "full_rank_cabs_overlap_bar", _spy_ozaki)
    bar_s = direct_full_rank_cabs_overlap_bar(s, obs, frame, bar_c)
    assert calls == [obs]
    _exact_slope_check(s, obs, u, bar_s, seed=303, rtol=1e-9)
