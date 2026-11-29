"""Row-tiled extended DF Fock passes match the whole-panel natives and a NumPy oracle."""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING

import numpy as np
import pytest
from conftest import f12_host_shell
from generativeqc._f12_ext_fock_native import (
    bind_ext_fock_native,
    ext_fock_raw_bar_rows,
    tiled_ext_fock_forward,
    tiled_ext_fock_reverse,
)
from generativeqc._f12_focal_integral_sink import AuxiliaryTile

if TYPE_CHECKING:
    from generativeqc._f12_ext_fock_native import ExtFockNative

_N, _Q = 10, 29
_BOUNDS = (0, 5, 6, 17, 29)
# (oa, ob, same occupied frame)
_SPINS = [(3, 3, True), (3, 2, False), (4, 0, False), (0, 2, False)]


def _ext() -> ExtFockNative:
    ext = bind_ext_fock_native(f12_host_shell(), host_reference=True)
    if ext is None:
        pytest.skip("the host shell does not export the extended-Fock primitives")
    return ext


def _tiles() -> tuple[AuxiliaryTile, ...]:
    empty = np.empty(0, dtype=np.int64)
    return tuple(
        AuxiliaryTile(0, 0, start, stop, empty, empty, empty, {})
        for start, stop in itertools.pairwise(_BOUNDS)
    )


def _system(oa: int, ob: int, same: bool, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((_Q, _N, _N))
    raw = 0.5 * (raw + raw.swapaxes(1, 2))
    whitener = rng.standard_normal((_Q, _Q)) / np.sqrt(_Q) + np.eye(_Q)
    occ_a = rng.standard_normal((_N, oa)) if oa else None
    occ_b = occ_a if same else (rng.standard_normal((_N, ob)) if ob else None)
    return {
        "raw": raw,
        "whitener": whitener,
        "occ_a": occ_a,
        "occ_b": occ_b,
        "bar_g": rng.standard_normal((_N, _N)),
        "k_a": rng.standard_normal((_N, _N)) if oa else None,
        "k_b": rng.standard_normal((_N, _N)) if ob else None,
        "rng": rng,
    }


def _whole_forward(ext: ExtFockNative, s: dict, same: bool) -> dict:
    raw, occ_a, occ_b = s["raw"], s["occ_a"], s["occ_b"]
    empty = np.empty((_N, 0))
    r_a = ext.half_fwd(raw, occ_a) if occ_a is not None else None
    r_b = r_a if same else (ext.half_fwd(raw, occ_b) if occ_b is not None else None)
    d_a, d_b, k_a, k_b, rho = ext.fwd(
        s["whitener"],
        empty if occ_a is None else occ_a,
        empty if occ_b is None else occ_b,
        r_a,
        r_b,
        same_occ_frame=same,
    )
    j = np.zeros((_N, _N))
    ext.j_fwd(raw, rho, j)
    return {"R_a": r_a, "R_b": r_b, "D_a": d_a, "D_b": d_b, "K_a": k_a, "K_b": k_b, "rho": rho, "j": j}


def _numpy_fock(raw: np.ndarray, whitener: np.ndarray, occs: list[np.ndarray | None]) -> tuple:
    """J, per-spin K and the fitted density of the DF Fock with W.T W the inverse metric."""
    rho = np.zeros(len(raw))
    exchange = []
    for occ in occs:
        if occ is None:
            exchange.append(np.zeros((_N, _N)))
            continue
        half = np.einsum("amv,vi->aim", raw, occ)
        whitened = np.einsum("ba,aim->bim", whitener, half)
        exchange.append(np.einsum("bim,bin->mn", whitened, whitened))
        rho += np.einsum("ba,bim,mi->a", whitener, whitened, occ)
    return np.einsum("a,amn->mn", rho, raw), exchange, rho


def _close(got: np.ndarray | None, want: np.ndarray | None, scale: float = 1e-13) -> None:
    assert (got is None) == (want is None)
    if want is not None:
        np.testing.assert_allclose(got, want, rtol=0, atol=scale * max(1.0, float(np.max(np.abs(want)))))


@pytest.mark.parametrize(("oa", "ob", "same"), _SPINS)
def test_tiled_forward_matches_the_whole_panel_and_numpy(oa: int, ob: int, same: bool) -> None:
    ext = _ext()
    s = _system(oa, ob, same, 2611 + 10 * oa + ob)
    seen: list[tuple[int, int]] = []

    def inspect(tile: AuxiliaryTile, raw: np.ndarray) -> None:
        np.testing.assert_array_equal(raw, s["raw"][tile.rows])
        seen.append((tile.row_start, tile.row_stop))

    got = tiled_ext_fock_forward(
        ext,
        _tiles(),
        lambda tile: s["raw"][tile.rows].copy(),
        s["whitener"],
        _N,
        s["occ_a"],
        s["occ_b"],
        same_occ_frame=same,
        inspect=inspect,
    )
    assert seen == list(itertools.pairwise(_BOUNDS))
    want = _whole_forward(ext, s, same)
    for name in ("R_a", "R_b", "D_a", "D_b", "K_a", "K_b", "rho", "j"):
        _close(getattr(got, name), want[name])
    if same:
        assert got.R_b is got.R_a
    j, exchange, rho = _numpy_fock(s["raw"], s["whitener"], [s["occ_a"], s["occ_b"]])
    _close(got.rho, rho, 1e-12)
    _close(got.j, j, 1e-12)
    _close(got.K_a, exchange[0], 1e-12)
    _close(got.K_b, exchange[1], 1e-12)


_OBS = 6


def _obs_frames(s: dict, same: bool) -> dict:
    """The system with occupied frames that vanish beyond the leading _OBS AOs."""

    def lead(occ: np.ndarray | None) -> np.ndarray | None:
        if occ is None:
            return None
        return np.vstack((occ[:_OBS], np.zeros((_N - _OBS, occ.shape[1]))))

    occ_a = lead(s["occ_a"])
    return {**s, "occ_a": occ_a, "occ_b": occ_a if same else lead(s["occ_b"])}


@pytest.mark.parametrize(("oa", "ob", "same"), _SPINS)
def test_obs_block_forward_reads_each_tile_once(oa: int, ob: int, same: bool) -> None:
    ext = _ext()
    s = _obs_frames(_system(oa, ob, same, 3307 + 10 * oa + ob), same)
    loads: list[tuple[int, int]] = []
    seen: list[tuple[int, int]] = []

    def load(tile: AuxiliaryTile) -> np.ndarray:
        loads.append((tile.row_start, tile.row_stop))
        return s["raw"][tile.rows].copy()

    got = tiled_ext_fock_forward(
        ext,
        _tiles(),
        load,
        s["whitener"],
        _N,
        s["occ_a"],
        s["occ_b"],
        same_occ_frame=same,
        inspect=lambda tile, _: seen.append((tile.row_start, tile.row_stop)),
        obs_block=s["raw"][:, :_OBS, :_OBS].copy(),
    )
    assert loads == seen == list(itertools.pairwise(_BOUNDS))
    want = _whole_forward(ext, s, same)
    for name in ("R_a", "R_b", "D_a", "D_b", "K_a", "K_b", "rho", "j"):
        _close(getattr(got, name), want[name])
    j, exchange, rho = _numpy_fock(s["raw"], s["whitener"], [s["occ_a"], s["occ_b"]])
    _close(got.rho, rho, 1e-12)
    _close(got.j, j, 1e-12)
    _close(got.K_a, exchange[0], 1e-12)
    _close(got.K_b, exchange[1], 1e-12)


def test_obs_block_forward_rejects_frames_and_blocks_it_does_not_determine() -> None:
    ext = _ext()
    s = _obs_frames(_system(3, 2, False, 515), False)
    args = (ext, _tiles(), lambda t: s["raw"][t.rows].copy(), s["whitener"], _N)
    obs_block = s["raw"][:, :_OBS, :_OBS].copy()
    leaky = s["occ_b"].copy()
    leaky[_OBS, 0] = 1e-3
    with pytest.raises(ValueError, match="vanish beyond the OBS"):
        tiled_ext_fock_forward(*args, s["occ_a"], leaky, same_occ_frame=False, obs_block=obs_block)
    stale = obs_block.copy()
    stale[3] *= 1.01
    with pytest.raises(ArithmeticError, match="fitted density"):
        tiled_ext_fock_forward(*args, s["occ_a"], s["occ_b"], same_occ_frame=False, obs_block=stale)
    with pytest.raises(ValueError, match="shape"):
        tiled_ext_fock_forward(
            *args, s["occ_a"], s["occ_b"], same_occ_frame=False, obs_block=obs_block[1:]
        )


def test_tiled_forward_without_electrons_still_inspects_every_tile() -> None:
    ext = _ext()
    s = _system(0, 0, False, 7)
    seen: list[int] = []
    got = tiled_ext_fock_forward(
        ext,
        _tiles(),
        lambda tile: s["raw"][tile.rows].copy(),
        s["whitener"],
        _N,
        None,
        None,
        same_occ_frame=False,
        inspect=lambda tile, _: seen.append(tile.row_start),
    )
    assert seen == list(_BOUNDS[:-1])
    assert got.R_a is None and got.R_b is None and got.D_a is None and got.D_b is None
    for arr in (got.K_a, got.K_b, got.rho, got.j):
        assert not np.any(arr)
    with pytest.raises(ValueError, match="same_occ_frame"):
        tiled_ext_fock_forward(
            ext, _tiles(), lambda t: s["raw"][t.rows].copy(), s["whitener"], _N, None, None,
            same_occ_frame=True,
        )


def _functional(s: dict, occ_a: np.ndarray | None, occ_b: np.ndarray | None, raw: np.ndarray) -> float:
    j, exchange, _ = _numpy_fock(raw, s["whitener"], [occ_a, occ_b])
    value = float(np.vdot(s["bar_g"], j))
    for seed, k in zip((s["k_a"], s["k_b"]), exchange, strict=True):
        if seed is not None:
            value += float(np.vdot(seed, k))
    return value


@pytest.mark.parametrize(("oa", "ob", "same"), _SPINS)
def test_tiled_reverse_matches_the_whole_panel_and_finite_differences(
    oa: int, ob: int, same: bool
) -> None:
    ext = _ext()
    s = _system(oa, ob, same, 4410 + 10 * oa + ob)
    f = _whole_forward(ext, s, same)
    raw, occ_a, occ_b = s["raw"], s["occ_a"], s["occ_b"]
    factors = (f["R_a"], f["R_b"], f["D_a"], f["D_b"])

    whole_occ = [None if o is None else np.zeros(o.shape) for o in (occ_a, occ_b)]
    bar_rho = ext.j_rev(raw, s["bar_g"])
    want_a, want_b, want_metric = ext.rev(
        s["whitener"], _N, occ_a, occ_b, *factors, bar_rho, s["k_a"], s["k_b"], *whole_occ
    )
    want_raw = np.empty_like(raw)
    ext.half_rev(
        raw, occ_a, occ_b, want_a, want_b, want_raw, *whole_occ, rho_tile=f["rho"], bar_g=s["bar_g"]
    )

    snapshot = raw.copy()
    tiled_occ = [None if o is None else np.zeros(o.shape) for o in (occ_a, occ_b)]
    got_a, got_b, got_metric = tiled_ext_fock_reverse(
        ext,
        _tiles(),
        lambda tile: raw[tile.rows].copy(),
        s["whitener"],
        occ_a,
        occ_b,
        *factors,
        s["bar_g"],
        s["k_a"],
        s["k_b"],
        *tiled_occ,
    )
    np.testing.assert_array_equal(raw, snapshot)
    got_raw = np.concatenate(
        [
            ext_fock_raw_bar_rows(ext, t.rows, _N, occ_a, occ_b, got_a, got_b, f["rho"], s["bar_g"])
            for t in _tiles()
        ]
    )
    _close(got_a, want_a, 1e-12)
    _close(got_b, want_b, 1e-12)
    _close(got_metric, want_metric, 1e-12)
    _close(got_raw, want_raw, 1e-12)
    for got, want in zip(tiled_occ, whole_occ, strict=True):
        _close(got, want, 1e-12)

    rng = s["rng"]
    h = 1e-5
    for k, occ in enumerate((occ_a, occ_b)):
        if occ is None:
            continue
        step = rng.standard_normal(occ.shape)
        args = [occ_a, occ_b]
        args[k] = occ + h * step
        up = _functional(s, *args, raw)
        args[k] = occ - h * step
        down = _functional(s, *args, raw)
        assert tiled_occ[k] is not None
        assert (up - down) / (2 * h) == pytest.approx(float(np.vdot(tiled_occ[k], step)), rel=1e-7)
    step = rng.standard_normal(raw.shape)
    step = 0.5 * (step + step.swapaxes(1, 2))
    fd = (_functional(s, occ_a, occ_b, raw + h * step) - _functional(s, occ_a, occ_b, raw - h * step)) / (2 * h)
    assert fd == pytest.approx(float(np.vdot(got_raw, step)), rel=1e-7)


def test_tiled_reverse_requires_seeds_and_cotangents_for_occupied_frames() -> None:
    ext = _ext()
    s = _system(3, 2, False, 99)
    f = _whole_forward(ext, s, False)
    args = (s["occ_a"], s["occ_b"], f["R_a"], f["R_b"], f["D_a"], f["D_b"], s["bar_g"])
    with pytest.raises(ValueError, match="K seed"):
        tiled_ext_fock_reverse(
            ext, _tiles(), lambda t: s["raw"][t.rows].copy(), s["whitener"], *args,
            s["k_a"], None, np.zeros((_N, 3)), np.zeros((_N, 2)),
        )
    with pytest.raises(ValueError, match="K seed"):
        tiled_ext_fock_reverse(
            ext, _tiles(), lambda t: s["raw"][t.rows].copy(), s["whitener"], *args,
            s["k_a"], s["k_b"], np.zeros((_N, 3)), None,
        )
