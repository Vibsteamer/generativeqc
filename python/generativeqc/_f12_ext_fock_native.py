"""Native FP64 cuBLAS (and matching host-reference) bindings for extended AO DF Fock."""

from __future__ import annotations

import ctypes as ct
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ._f12_shell_binding import resolve_shell_binding

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from ._f12_focal_integral_sink import AuxiliaryTile

_D_PTR = ct.POINTER(ct.c_double)
_NULL_D = ct.cast(0, _D_PTR)
_CDLL_CACHE: dict[str, ct.CDLL] = {}
_C_INT_MAX = (1 << 31) - 1


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _dptr(arr: np.ndarray | None):
    if arr is None or arr.size == 0:
        return _NULL_D
    return arr.ctypes.data_as(_D_PTR)


def _check_c_int(value: int, name: str, *, low: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    ival = int(value)
    if ival < low or ival > _C_INT_MAX:
        raise ValueError(f"{name}={ival} is outside valid C int range [{low}, {_C_INT_MAX}]")
    return ival


class ExtFockNonFiniteError(RuntimeError, ValueError):
    """Native ext_fock kernel rejected non-finite inputs or outputs (status -4)."""


def _check_ext_fock_rc(rc: int, name: str) -> None:
    if rc == 0:
        return
    if rc == -4:
        raise ExtFockNonFiniteError(f"{name} rejected non-finite values (status {rc})")
    raise RuntimeError(f"{name} failed with status {rc}")


def _as_checked_f64_in(
    arr: np.ndarray,
    expected_shape: tuple[int, ...],
    name: str,
) -> np.ndarray:
    if not isinstance(arr, np.ndarray):
        raise ValueError(f"{name} must be a float64 numpy ndarray")
    if arr.dtype != np.float64:
        raise ValueError(f"{name} must have dtype float64, got {arr.dtype}")
    if arr.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}, got {arr.shape}")
    # Native entry points validate input finiteness in-place with O(1) memory.
    return np.ascontiguousarray(arr, dtype=np.float64)


def _check_f64_out(
    arr: np.ndarray,
    expected_shape: tuple[int, ...],
    name: str,
    *,
    check_finite: bool = True,
) -> np.ndarray:
    del check_finite
    if not isinstance(arr, np.ndarray):
        raise ValueError(f"{name} must be a float64 numpy ndarray")
    if arr.dtype != np.float64:
        raise ValueError(f"{name} must have dtype float64, got {arr.dtype}")
    if not arr.flags.c_contiguous:
        raise ValueError(f"{name} must be a C-contiguous float64 array")
    if not arr.flags.writeable:
        raise ValueError(f"{name} must be a writeable float64 array")
    if arr.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}, got {arr.shape}")
    return arr


def _load_cdll(library: Path | str | ct.CDLL) -> tuple[ct.CDLL, str | None]:
    if isinstance(library, ct.CDLL):
        return library, getattr(library, "_name", None)
    resolved = str(Path(library).resolve())
    cdll = _CDLL_CACHE.get(resolved)
    if cdll is None:
        cdll = ct.CDLL(resolved)
        _CDLL_CACHE[resolved] = cdll
    return cdll, resolved


@dataclass(frozen=True)
class ExtFockNative:
    """Bound native symbol bundle for extended spin Fock forward and pullback."""

    half_fwd_fn: ct._CFuncPtr
    fwd_fn: ct._CFuncPtr
    j_fwd_fn: ct._CFuncPtr
    congruence_rev_fn: ct._CFuncPtr
    j_rev_fn: ct._CFuncPtr
    rev_fn: ct._CFuncPtr
    half_rev_fn: ct._CFuncPtr
    host_reference: bool
    library_path: str | None = None

    def half_fwd(self, raw_tile: np.ndarray, occ: np.ndarray) -> np.ndarray:
        if not isinstance(raw_tile, np.ndarray) or raw_tile.ndim != 3:
            raise ValueError("raw_tile must be a 3D float64 ndarray of shape (qt, n, n)")
        qt, n, n2 = raw_tile.shape
        if n != n2:
            raise ValueError(f"raw_tile must be square on AO axes, got {raw_tile.shape}")
        qt = _check_c_int(qt, "qt", low=1)
        n = _check_c_int(n, "n", low=1)
        if not isinstance(occ, np.ndarray) or occ.ndim != 2:
            raise ValueError("occ must be a 2D float64 ndarray of shape (n, o)")
        o = _check_c_int(occ.shape[1], "o", low=1)
        raw_c = _as_checked_f64_in(raw_tile, (qt, n, n), "raw_tile")
        occ_c = _as_checked_f64_in(occ, (n, o), "occ")
        out = np.empty((qt, o, n), dtype=np.float64)
        rc = self.half_fwd_fn(qt, n, o, _dptr(raw_c), _dptr(occ_c), _dptr(out))
        _check_ext_fock_rc(rc, "gqc_f12_ext_fock_half_fwd")
        return out

    def fwd(
        self,
        whitener: np.ndarray,
        occ_a: np.ndarray | None,
        occ_b: np.ndarray | None,
        R_a: np.ndarray | None,
        R_b: np.ndarray | None,
        *,
        same_occ_frame: bool,
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray]:
        if not isinstance(whitener, np.ndarray) or whitener.ndim != 2 or whitener.shape[0] != whitener.shape[1]:
            raise ValueError("whitener must be a square 2D float64 ndarray")
        q = _check_c_int(whitener.shape[0], "q", low=1)
        w_c = _as_checked_f64_in(whitener, (q, q), "whitener")
        if occ_a is not None:
            if not isinstance(occ_a, np.ndarray) or occ_a.ndim != 2:
                raise ValueError("occ_a must be a 2D float64 ndarray")
            n = _check_c_int(occ_a.shape[0], "n", low=1)
            oa = _check_c_int(occ_a.shape[1], "oa", low=0)
        elif occ_b is not None:
            if not isinstance(occ_b, np.ndarray) or occ_b.ndim != 2:
                raise ValueError("occ_b must be a 2D float64 ndarray")
            n = _check_c_int(occ_b.shape[0], "n", low=1)
            oa = 0
        else:
            raise ValueError("fwd requires at least one spin frame to infer AO dimension")
        if occ_b is not None:
            if not isinstance(occ_b, np.ndarray) or occ_b.ndim != 2:
                raise ValueError("occ_b must be a 2D float64 ndarray")
            if occ_b.shape[0] != n:
                raise ValueError(f"occ_b row count {occ_b.shape[0]} disagrees with n={n}")
            ob = _check_c_int(occ_b.shape[1], "ob", low=0)
        else:
            ob = 0
        if same_occ_frame and oa != ob:
            raise ValueError(f"same_occ_frame=True requires oa == ob, got {oa} vs {ob}")

        oa_c = _as_checked_f64_in(occ_a, (n, oa), "occ_a") if oa > 0 else None
        ob_c = None if (ob == 0 or same_occ_frame) else _as_checked_f64_in(occ_b, (n, ob), "occ_b")
        if oa > 0:
            if R_a is None:
                raise ValueError("R_a is required when oa > 0")
            ra_c = _as_checked_f64_in(R_a, (q, oa, n), "R_a")
        else:
            ra_c = None
        if ob > 0 and not same_occ_frame:
            if R_b is None:
                raise ValueError("R_b is required when ob > 0 and not same_occ_frame")
            rb_c = _as_checked_f64_in(R_b, (q, ob, n), "R_b")
        else:
            rb_c = None

        D_a = np.empty((q, oa, n), dtype=np.float64) if oa > 0 else None
        if ob == 0:
            D_b = None
        elif same_occ_frame:
            D_b = D_a
        else:
            D_b = np.empty((q, ob, n), dtype=np.float64)

        K_a = np.empty((n, n), dtype=np.float64)
        K_b = np.empty((n, n), dtype=np.float64)
        rho = np.empty(q, dtype=np.float64)
        rc = self.fwd_fn(
            q,
            n,
            oa,
            ob,
            int(bool(same_occ_frame)),
            _dptr(w_c),
            _dptr(oa_c),
            _dptr(ob_c),
            _dptr(ra_c),
            _dptr(rb_c),
            _dptr(D_a),
            _dptr(None if same_occ_frame else D_b),
            _dptr(K_a),
            _dptr(K_b),
            _dptr(rho),
        )
        _check_ext_fock_rc(rc, "gqc_f12_ext_fock_fwd")
        return D_a, D_b, K_a, K_b, rho

    def j_fwd(
        self, raw_tile: np.ndarray, rho_tile: np.ndarray, j_acc: np.ndarray
    ) -> None:
        if not isinstance(raw_tile, np.ndarray) or raw_tile.ndim != 3:
            raise ValueError("raw_tile must be a 3D float64 ndarray of shape (qt, n, n)")
        qt, n, n2 = raw_tile.shape
        if n != n2:
            raise ValueError(f"raw_tile must be square on AO axes, got {raw_tile.shape}")
        qt = _check_c_int(qt, "qt", low=1)
        n = _check_c_int(n, "n", low=1)
        raw_c = _as_checked_f64_in(raw_tile, (qt, n, n), "raw_tile")
        rho_c = _as_checked_f64_in(rho_tile, (qt,), "rho_tile")
        _check_f64_out(j_acc, (n, n), "j_acc", check_finite=True)
        rc = self.j_fwd_fn(qt, n, _dptr(raw_c), _dptr(rho_c), _dptr(j_acc))
        _check_ext_fock_rc(rc, "gqc_f12_ext_fock_j_fwd")

    def congruence_rev(
        self,
        coeff: np.ndarray,
        f_primal: np.ndarray,
        bar_m: np.ndarray,
        bar_coeff_acc: np.ndarray,
    ) -> np.ndarray:
        if not isinstance(coeff, np.ndarray) or coeff.ndim != 2:
            raise ValueError("coeff must be a 2D float64 ndarray of shape (n, ext)")
        n = _check_c_int(coeff.shape[0], "n", low=1)
        ext = _check_c_int(coeff.shape[1], "ext", low=1)
        c_c = _as_checked_f64_in(coeff, (n, ext), "coeff")
        f_c = _as_checked_f64_in(f_primal, (n, n), "f_primal")
        bm_c = _as_checked_f64_in(bar_m, (ext, ext), "bar_m")
        _check_f64_out(bar_coeff_acc, (n, ext), "bar_coeff_acc", check_finite=True)
        bar_f = np.empty((n, n), dtype=np.float64)
        rc = self.congruence_rev_fn(
            n, ext, _dptr(c_c), _dptr(f_c), _dptr(bm_c), _dptr(bar_f), _dptr(bar_coeff_acc)
        )
        _check_ext_fock_rc(rc, "gqc_f12_ext_fock_congruence_rev")
        return bar_f

    def j_rev(
        self,
        raw_tile: np.ndarray,
        bar_g: np.ndarray,
        *,
        rho_tile: np.ndarray | None = None,
        bar_raw_tile: np.ndarray | None = None,
    ) -> np.ndarray:
        if not isinstance(raw_tile, np.ndarray) or raw_tile.ndim != 3:
            raise ValueError("raw_tile must be a 3D float64 ndarray of shape (qt, n, n)")
        qt, n, n2 = raw_tile.shape
        if n != n2:
            raise ValueError(f"raw_tile must be square on AO axes, got {raw_tile.shape}")
        qt = _check_c_int(qt, "qt", low=1)
        n = _check_c_int(n, "n", low=1)
        raw_c = _as_checked_f64_in(raw_tile, (qt, n, n), "raw_tile")
        bg_c = _as_checked_f64_in(bar_g, (n, n), "bar_g")
        rho_c = _as_checked_f64_in(rho_tile, (qt,), "rho_tile") if rho_tile is not None else None
        if bar_raw_tile is not None:
            _check_f64_out(bar_raw_tile, (qt, n, n), "bar_raw_tile", check_finite=False)
        bar_rho = np.empty(qt, dtype=np.float64)
        rc = self.j_rev_fn(
            qt,
            n,
            _dptr(raw_c),
            _dptr(rho_c),
            _dptr(bg_c),
            _dptr(bar_rho),
            _dptr(bar_raw_tile),
        )
        _check_ext_fock_rc(rc, "gqc_f12_ext_fock_j_rev")
        return bar_rho

    def rev(
        self,
        whitener: np.ndarray,
        n: int,
        occ_a: np.ndarray | None,
        occ_b: np.ndarray | None,
        R_a: np.ndarray | None,
        R_b: np.ndarray | None,
        D_a: np.ndarray | None,
        D_b: np.ndarray | None,
        bar_rho: np.ndarray,
        k_seed_a: np.ndarray | None,
        k_seed_b: np.ndarray | None,
        bar_occ_a_acc: np.ndarray | None,
        bar_occ_b_acc: np.ndarray | None,
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray]:
        if not isinstance(whitener, np.ndarray) or whitener.ndim != 2 or whitener.shape[0] != whitener.shape[1]:
            raise ValueError("whitener must be a square 2D float64 ndarray")
        q = _check_c_int(whitener.shape[0], "q", low=1)
        n = _check_c_int(n, "n", low=1)
        w_c = _as_checked_f64_in(whitener, (q, q), "whitener")
        br_c = _as_checked_f64_in(bar_rho, (q,), "bar_rho")

        if occ_a is not None:
            if not isinstance(occ_a, np.ndarray) or occ_a.ndim != 2:
                raise ValueError("occ_a must be a 2D float64 ndarray")
            oa = _check_c_int(occ_a.shape[1], "oa", low=0)
        else:
            oa = 0
        if occ_b is not None:
            if not isinstance(occ_b, np.ndarray) or occ_b.ndim != 2:
                raise ValueError("occ_b must be a 2D float64 ndarray")
            ob = _check_c_int(occ_b.shape[1], "ob", low=0)
        else:
            ob = 0

        oa_c = _as_checked_f64_in(occ_a, (n, oa), "occ_a") if oa > 0 else None
        ob_c = _as_checked_f64_in(occ_b, (n, ob), "occ_b") if ob > 0 else None
        if oa > 0:
            if R_a is None or D_a is None:
                raise ValueError("R_a and D_a are required when oa > 0")
            ra_c = _as_checked_f64_in(R_a, (q, oa, n), "R_a")
            da_c = _as_checked_f64_in(D_a, (q, oa, n), "D_a")
            ka_c = _as_checked_f64_in(k_seed_a, (n, n), "k_seed_a") if k_seed_a is not None else None
            if bar_occ_a_acc is not None:
                _check_f64_out(bar_occ_a_acc, (n, oa), "bar_occ_a_acc", check_finite=True)
        else:
            ra_c = da_c = ka_c = None
        if ob > 0:
            if R_b is None or D_b is None:
                raise ValueError("R_b and D_b are required when ob > 0")
            rb_c = _as_checked_f64_in(R_b, (q, ob, n), "R_b")
            db_c = _as_checked_f64_in(D_b, (q, ob, n), "D_b")
            kb_c = _as_checked_f64_in(k_seed_b, (n, n), "k_seed_b") if k_seed_b is not None else None
            if bar_occ_b_acc is not None:
                _check_f64_out(bar_occ_b_acc, (n, ob), "bar_occ_b_acc", check_finite=True)
        else:
            rb_c = db_c = kb_c = None

        bar_R_a = np.empty((q, oa, n), dtype=np.float64) if oa > 0 else None
        bar_R_b = np.empty((q, ob, n), dtype=np.float64) if ob > 0 else None
        metric_bar = np.empty((q, q), dtype=np.float64)
        rc = self.rev_fn(
            q,
            n,
            oa,
            ob,
            _dptr(w_c),
            _dptr(oa_c),
            _dptr(ob_c),
            _dptr(ra_c),
            _dptr(rb_c),
            _dptr(da_c),
            _dptr(db_c),
            _dptr(br_c),
            _dptr(ka_c),
            _dptr(kb_c),
            _dptr(bar_R_a),
            _dptr(bar_R_b),
            _dptr(bar_occ_a_acc if oa > 0 else None),
            _dptr(bar_occ_b_acc if ob > 0 else None),
            _dptr(metric_bar),
        )
        _check_ext_fock_rc(rc, "gqc_f12_ext_fock_rev")
        return bar_R_a, bar_R_b, metric_bar

    def half_rev(
        self,
        raw_tile: np.ndarray,
        occ_a: np.ndarray | None,
        occ_b: np.ndarray | None,
        bar_R_a: np.ndarray | None,
        bar_R_b: np.ndarray | None,
        bar_raw_tile: np.ndarray,
        bar_occ_a_acc: np.ndarray | None,
        bar_occ_b_acc: np.ndarray | None,
        *,
        rho_tile: np.ndarray | None = None,
        bar_g: np.ndarray | None = None,
        add_to_bar_raw: bool = False,
    ) -> None:
        if not isinstance(raw_tile, np.ndarray) or raw_tile.ndim != 3:
            raise ValueError("raw_tile must be a 3D float64 ndarray of shape (qt, n, n)")
        qt, n, n2 = raw_tile.shape
        if n != n2:
            raise ValueError(f"raw_tile must be square on AO axes, got {raw_tile.shape}")
        qt = _check_c_int(qt, "qt", low=1)
        n = _check_c_int(n, "n", low=1)
        raw_c = _as_checked_f64_in(raw_tile, (qt, n, n), "raw_tile")
        _check_f64_out(
            bar_raw_tile, (qt, n, n), "bar_raw_tile", check_finite=bool(add_to_bar_raw)
        )
        if occ_a is not None:
            if not isinstance(occ_a, np.ndarray) or occ_a.ndim != 2:
                raise ValueError("occ_a must be a 2D float64 ndarray")
            oa = _check_c_int(occ_a.shape[1], "oa", low=0)
        else:
            oa = 0
        if occ_b is not None:
            if not isinstance(occ_b, np.ndarray) or occ_b.ndim != 2:
                raise ValueError("occ_b must be a 2D float64 ndarray")
            ob = _check_c_int(occ_b.shape[1], "ob", low=0)
        else:
            ob = 0

        oa_c = _as_checked_f64_in(occ_a, (n, oa), "occ_a") if oa > 0 else None
        ob_c = _as_checked_f64_in(occ_b, (n, ob), "occ_b") if ob > 0 else None
        if oa > 0:
            if bar_R_a is None:
                raise ValueError("bar_R_a is required when oa > 0")
            bra_c = _as_checked_f64_in(bar_R_a, (qt, oa, n), "bar_R_a")
            if bar_occ_a_acc is not None:
                _check_f64_out(bar_occ_a_acc, (n, oa), "bar_occ_a_acc", check_finite=True)
        else:
            bra_c = None
        if ob > 0:
            if bar_R_b is None:
                raise ValueError("bar_R_b is required when ob > 0")
            brb_c = _as_checked_f64_in(bar_R_b, (qt, ob, n), "bar_R_b")
            if bar_occ_b_acc is not None:
                _check_f64_out(bar_occ_b_acc, (n, ob), "bar_occ_b_acc", check_finite=True)
        else:
            brb_c = None
        rho_c = _as_checked_f64_in(rho_tile, (qt,), "rho_tile") if rho_tile is not None else None
        bg_c = _as_checked_f64_in(bar_g, (n, n), "bar_g") if bar_g is not None else None
        rc = self.half_rev_fn(
            qt,
            n,
            oa,
            ob,
            _dptr(raw_c),
            _dptr(rho_c),
            _dptr(bg_c),
            _dptr(oa_c),
            _dptr(ob_c),
            _dptr(bra_c),
            _dptr(brb_c),
            _dptr(bar_raw_tile),
            int(bool(add_to_bar_raw)),
            _dptr(bar_occ_a_acc if oa > 0 else None),
            _dptr(bar_occ_b_acc if ob > 0 else None),
        )
        _check_ext_fock_rc(rc, "gqc_f12_ext_fock_half_rev")


@dataclass(frozen=True)
class ExtFockFactors:
    """Occupied half transforms R, fitted factors D, exchange K, fitted density rho and J."""

    R_a: np.ndarray | None
    R_b: np.ndarray | None
    D_a: np.ndarray | None
    D_b: np.ndarray | None
    K_a: np.ndarray
    K_b: np.ndarray
    rho: np.ndarray
    j: np.ndarray


def obs_fitted_density(
    native: ExtFockNative,
    whitener: np.ndarray,
    obs_block: np.ndarray,
    occ_a: np.ndarray | None,
    occ_b: np.ndarray | None,
    *,
    same_occ_frame: bool,
) -> np.ndarray:
    """Fitted density rho of the occupied frames from the OBS rows [Q, obs, obs] of a raw panel.

    The frames must vanish on every AO after the first obs, so these rows determine
    rho; fwd forms it from their half transforms exactly as from the whole panel's.
    With same_occ_frame, occ_a also serves beta and occ_b is ignored.
    """
    q = len(whitener)
    if not isinstance(obs_block, np.ndarray) or obs_block.ndim != 3:
        raise ValueError("obs_block must be a 3D float64 ndarray of shape (q, obs, obs)")
    obs = obs_block.shape[1]
    if obs_block.shape != (q, obs, obs):
        raise ValueError(f"obs_block must have shape {(q, obs, obs)}, got {obs_block.shape}")
    leading: list[np.ndarray | None] = []
    for occ in (occ_a, occ_a if same_occ_frame else occ_b):
        if occ is not None and (occ.ndim != 2 or len(occ) < obs or np.any(occ[obs:])):
            raise ValueError("occupied frames must vanish beyond the OBS AOs")
        leading.append(None if occ is None else np.ascontiguousarray(occ[:obs], dtype=np.float64))
    lead_a, lead_b = leading
    if lead_a is None and lead_b is None:
        return np.zeros(q, dtype=np.float64)
    R_a = None if lead_a is None else native.half_fwd(obs_block, lead_a)
    R_b = None if lead_b is None or same_occ_frame else native.half_fwd(obs_block, lead_b)
    empty = np.empty((obs, 0), dtype=np.float64)
    *_, rho = native.fwd(
        whitener,
        empty if lead_a is None else lead_a,
        empty if lead_b is None else lead_b,
        R_a,
        R_b,
        same_occ_frame=same_occ_frame,
    )
    return rho


def tiled_ext_fock_forward(
    native: ExtFockNative,
    tiles: Sequence[AuxiliaryTile],
    load: Callable[[AuxiliaryTile], np.ndarray],
    whitener: np.ndarray,
    n: int,
    occ_a: np.ndarray | None,
    occ_b: np.ndarray | None,
    *,
    same_occ_frame: bool,
    inspect: Callable[[AuxiliaryTile, np.ndarray], None] | None = None,
    obs_block: np.ndarray | None = None,
) -> ExtFockFactors:
    """Extended DF Fock factors from whole-shell auxiliary row tiles of a raw [Q, n, n] panel.

    load(tile) returns the raw rows of one tile; tiles cover the rows in order. Each
    pass hands every raw tile to inspect first. With obs_block, the raw [Q, obs, obs]
    OBS rows, the fitted density comes from it first, so one pass forms the occupied
    half transforms and J; the density of the whole panel must then agree with it.
    Otherwise J needs the fitted density of every row and a second pass reloads the
    tiles. With same_occ_frame, occ_a also serves beta and occ_b is ignored.
    """
    q = _check_c_int(len(whitener), "q", low=1)
    oa = 0 if occ_a is None else occ_a.shape[1]
    ob = 0 if occ_b is None else occ_b.shape[1]
    if same_occ_frame and (oa == 0 or occ_b is None or ob != oa):
        raise ValueError("same_occ_frame requires two equal nonempty occupied frames")
    R_a = np.empty((q, oa, n), dtype=np.float64) if oa else None
    R_b = np.empty((q, ob, n), dtype=np.float64) if ob and not same_occ_frame else None
    j = np.zeros((n, n), dtype=np.float64)
    rho = None
    if obs_block is not None and (oa or ob):
        rho = obs_fitted_density(
            native,
            whitener,
            obs_block,
            occ_a if oa else None,
            occ_b if ob else None,
            same_occ_frame=same_occ_frame,
        )
    for tile in tiles:
        raw = load(tile)
        if inspect is not None:
            inspect(tile, raw)
        if R_a is not None:
            R_a[tile.rows] = native.half_fwd(raw, occ_a)
        if R_b is not None:
            R_b[tile.rows] = native.half_fwd(raw, occ_b)
        if rho is not None:
            native.j_fwd(raw, rho[tile.rows], j)
        del raw
    if not oa and not ob:
        zeros = np.zeros((n, n), dtype=np.float64)
        return ExtFockFactors(None, None, None, None, zeros, zeros.copy(), np.zeros(q), j)
    if same_occ_frame:
        R_b = R_a
    empty = np.empty((n, 0), dtype=np.float64)
    D_a, D_b, K_a, K_b, panel_rho = native.fwd(
        whitener,
        occ_a if oa else empty,
        occ_b if ob else empty,
        R_a,
        R_b,
        same_occ_frame=same_occ_frame,
    )
    if rho is None:
        rho = panel_rho
        for tile in tiles:
            raw = load(tile)
            native.j_fwd(raw, rho[tile.rows], j)
            del raw
    elif not np.allclose(
        panel_rho, rho, rtol=0, atol=1e-12 * max(1.0, float(np.max(np.abs(rho))))
    ):
        raise ArithmeticError("obs_block does not give the fitted density of the raw panel")
    return ExtFockFactors(R_a, R_b, D_a, D_b, K_a, K_b, rho, j)


def tiled_ext_fock_reverse(
    native: ExtFockNative,
    tiles: Sequence[AuxiliaryTile],
    load: Callable[[AuxiliaryTile], np.ndarray],
    whitener: np.ndarray,
    occ_a: np.ndarray | None,
    occ_b: np.ndarray | None,
    R_a: np.ndarray | None,
    R_b: np.ndarray | None,
    D_a: np.ndarray | None,
    D_b: np.ndarray | None,
    bar_g: np.ndarray,
    k_seed_a: np.ndarray | None,
    k_seed_b: np.ndarray | None,
    bar_occ_a: np.ndarray | None,
    bar_occ_b: np.ndarray | None,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray]:
    """Pull J and K cotangents back with one pass over fresh, writable raw row tiles.

    Matches rev followed by half_rev over the whole panel: returns rev's bar_R and
    metric cotangent and adds both occupied cotangents to bar_occ_a and bar_occ_b.
    A spin without an occupied frame is skipped.
    """
    q = len(whitener)
    n = bar_g.shape[0]
    frames = (occ_a, occ_b)
    accs = (bar_occ_a, bar_occ_b)
    for occ, seed, acc in zip(frames, (k_seed_a, k_seed_b), accs, strict=True):
        if occ is not None and (seed is None or acc is None):
            raise ValueError("every occupied frame needs its K seed and occupied cotangent")
    factor_args = (R_a, R_b, D_a, D_b)

    def scratch() -> list[np.ndarray | None]:
        return [None if occ is None else np.zeros(occ.shape) for occ in frames]

    # rev is linear in (k_seed, bar_rho), and its bar_rho share of bar_R is
    # (M bar_rho) x occ^T with M = W^T W. Raw rows are symmetric and D = M R, so
    # half_rev of that share equals the explicit occupied term rev adds for
    # bar_rho. The raw pass therefore needs only the K share of bar_R, known
    # before bar_rho, and the explicit term counts twice.
    k_bar_a, k_bar_b, _ = native.rev(
        whitener, n, occ_a, occ_b, *factor_args, np.zeros(q), k_seed_a, k_seed_b, *scratch()
    )
    bar_rho = np.empty(q, dtype=np.float64)
    for tile in tiles:
        raw = load(tile)
        bar_rho[tile.rows] = native.j_rev(raw, bar_g)
        native.half_rev(
            raw,
            occ_a,
            occ_b,
            None if k_bar_a is None else k_bar_a[tile.rows],
            None if k_bar_b is None else k_bar_b[tile.rows],
            raw,
            bar_occ_a,
            bar_occ_b,
        )
        del raw
    del k_bar_a, k_bar_b
    explicit = scratch()
    bar_R_a, bar_R_b, metric_bar = native.rev(
        whitener, n, occ_a, occ_b, *factor_args, bar_rho, k_seed_a, k_seed_b, *explicit
    )
    for acc, term in zip(accs, explicit, strict=True):
        if term is not None:
            assert acc is not None
            acc[...] += 2.0 * term
    return bar_R_a, bar_R_b, metric_bar


def ext_fock_raw_bar_rows(
    native: ExtFockNative,
    rows: slice,
    n: int,
    occ_a: np.ndarray | None,
    occ_b: np.ndarray | None,
    bar_R_a: np.ndarray | None,
    bar_R_b: np.ndarray | None,
    rho: np.ndarray,
    bar_g: np.ndarray,
) -> np.ndarray:
    """Rows of the raw-panel cotangent rho bar_g + sum_s bar_R_s^T occ_s^T, without raw rows."""
    out = np.zeros((rows.stop - rows.start, n, n), dtype=np.float64)
    native.half_rev(
        out,
        occ_a,
        occ_b,
        None if bar_R_a is None else bar_R_a[rows],
        None if bar_R_b is None else bar_R_b[rows],
        out,
        None if occ_a is None else np.zeros(occ_a.shape),
        None if occ_b is None else np.zeros(occ_b.shape),
        rho_tile=rho[rows],
        bar_g=bar_g,
    )
    return out


def bind_ext_fock_native(
    library: Path | str | ct.CDLL | None,
    *,
    host_reference: bool,
) -> ExtFockNative | None:
    """Bind paired native ext-fock symbols from a shared library, or return None if absent."""
    if library is None:
        return None
    cdll, path_str = _load_cdll(library)
    suffix = "_host_reference" if host_reference else "_cuda"
    names = (
        "gqc_f12_ext_fock_half_fwd",
        "gqc_f12_ext_fock_fwd",
        "gqc_f12_ext_fock_j_fwd",
        "gqc_f12_ext_fock_congruence_rev",
        "gqc_f12_ext_fock_j_rev",
        "gqc_f12_ext_fock_rev",
        "gqc_f12_ext_fock_half_rev",
    )
    funcs = [getattr(cdll, name + suffix, None) for name in names]
    if any(fn is None for fn in funcs):
        return None

    half_fwd_fn, fwd_fn, j_fwd_fn, cong_rev_fn, j_rev_fn, rev_fn, half_rev_fn = funcs
    half_fwd_fn.argtypes = [ct.c_int] * 3 + [_D_PTR] * 3
    fwd_fn.argtypes = [ct.c_int] * 5 + [_D_PTR] * 10
    j_fwd_fn.argtypes = [ct.c_int] * 2 + [_D_PTR] * 3
    cong_rev_fn.argtypes = [ct.c_int] * 2 + [_D_PTR] * 5
    j_rev_fn.argtypes = [ct.c_int] * 2 + [_D_PTR] * 5
    rev_fn.argtypes = [ct.c_int] * 4 + [_D_PTR] * 15
    half_rev_fn.argtypes = [ct.c_int] * 4 + [_D_PTR] * 8 + [ct.c_int] + [_D_PTR] * 2
    for fn in funcs:
        fn.restype = ct.c_int

    return ExtFockNative(
        half_fwd_fn=half_fwd_fn,
        fwd_fn=fwd_fn,
        j_fwd_fn=j_fwd_fn,
        congruence_rev_fn=cong_rev_fn,
        j_rev_fn=j_rev_fn,
        rev_fn=rev_fn,
        half_rev_fn=half_rev_fn,
        host_reference=host_reference,
        library_path=path_str,
    )


def resolve_ext_fock_native(
    *,
    cuda: bool,
    library: Path | str | ct.CDLL | None = None,
    native_library: Path | str | ct.CDLL | None = None,
    host_reference: bool | None = None,
) -> ExtFockNative | None:
    """Resolve the native extended-Fock symbol bundle, honoring strict AOT env enforcement."""
    require = _env_truthy("GENERATIVEQC_F12_REQUIRE_AOT_EXTFOCK")
    disable = _env_truthy("GENERATIVEQC_F12_DISABLE_AOT_EXTFOCK")
    if require and disable:
        raise ValueError(
            "Conflicting environment flags: GENERATIVEQC_F12_REQUIRE_AOT_EXTFOCK and "
            "GENERATIVEQC_F12_DISABLE_AOT_EXTFOCK cannot both be enabled"
        )
    if disable:
        return None

    use_host = (host_reference is True) or (host_reference is None and not cuda)
    if native_library is not None:
        bound = bind_ext_fock_native(native_library, host_reference=use_host)
    else:
        # The separate CABS response DSO may also contain the fused Fock ABI.
        if library is not None:
            try:
                bound = bind_ext_fock_native(library, host_reference=use_host)
            except OSError:
                bound = None
            if bound is not None:
                return bound
        env_keys = (
            ("GENERATIVEQC_F12_EXT_FOCK_LIBRARY", "GENERATIVEQC_F12_HOST_SINK")
            if use_host
            else (
                "GENERATIVEQC_F12_EXT_FOCK_LIBRARY",
                "GENERATIVEQC_F12_FOCAL_CUDA_LIBRARY",
                "GENERATIVEQC_F12_SHELL_LIBRARY",
            )
        )
        bound = resolve_shell_binding(
            None, lambda lib: bind_ext_fock_native(lib, host_reference=use_host),
            host_reference=use_host, env_keys=env_keys, mapped_paths=tuple,
        )

    if bound is None and require:
        mode = "host_reference" if use_host else "cuda"
        raise RuntimeError(
            f"GENERATIVEQC_F12_REQUIRE_AOT_EXTFOCK=1 requires native ext-fock {mode} "
            "symbols, but no compatible shared library was found"
        )
    return bound
