"""Auxiliary row tiles of streamed F12 and JKFit panels reproduce the untiled forward, sink and pair increment."""

from __future__ import annotations

import itertools
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest
from conftest import f12_host_shell
from generativeqc import _f12_ext_fock_native, _f12_focal_molecular
from generativeqc._f12_focal_integral_kernel import DEFAULT_SLATER_FIT_NORMALIZATION
from generativeqc._f12_focal_integrals import (
    auxiliary_tiles,
    contract_single_channel,
    focal_shell_layout,
    forward_single_ao_operator,
    leading_orbital_tile,
)
from generativeqc._f12_ram_hygiene import AuxiliaryRowStream, streamed_panel_rows
from generativeqc._f12_spin_ao import clear_projected_source_cache
from generativeqc.basis import BasisProvenance, BasisSet, BasisShell, ElementBasis
from generativeqc.experimental.f12_focal import (
    FocalBasis,
    FocalSeries,
    MolecularFocalProvider,
    plan_singlepoint,
)
from generativeqc.profiles import canonical_hash

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from generativeqc._f12_focal_integral_sink import AuxiliaryTile
    from generativeqc.experimental.f12_focal import FocalRequest

_OPERATORS = ("coulomb", "f12", "f12_squared", "f12_over_coulomb", "double_commutator")


def _basis(
    name: str, hydrogen: tuple[tuple[int, float], ...], oxygen: tuple[tuple[int, float], ...]
) -> BasisSet:
    return BasisSet(
        name,
        (
            ElementBasis(1, tuple(BasisShell(l, (e,), ((1.0,),)) for l, e in hydrogen)),
            ElementBasis(8, tuple(BasisShell(l, (e,), ((1.0,),)) for l, e in oxygen)),
        ),
        BasisProvenance("test", name, "uncontracted test basis", canonical_hash((hydrogen, oxygen))),
        representation="spherical",
    )


_OBS = _basis("obs", ((0, 1.5), (0, 0.32)), ((0, 18.0), (0, 2.8), (1, 1.1), (0, 0.55)))
_CABS = _basis("cabs", ((0, 0.11),), ((0, 0.15), (1, 0.35)))
_JK = _basis("jk", ((0, 4.0), (0, 0.9), (0, 0.2)), ((0, 24.0), (0, 5.0), (1, 1.8), (0, 1.2), (0, 0.3)))
_F12 = _basis(
    "f12", ((0, 5.0), (1, 1.1), (0, 0.25)), ((0, 30.0), (1, 6.0), (2, 1.5), (0, 0.35), (1, 0.4))
)
_MP2 = _basis("mp2", ((0, 4.5), (1, 1.0), (0, 0.22)), ((0, 27.0), (1, 5.5), (2, 1.3), (0, 0.32)))
_ATOMS = [("O", (0.0, 0.0, 0.0)), ("H", (0.0, 1.43, 1.10)), ("H", (0.15, -1.43, 1.10))]


def _request(
    *,
    root_id: str = "rhf",
    charge: int = 0,
    mult: int = 1,
    mp2: str = "f12",
    space: str = "all-active",
) -> FocalRequest:
    fits = {"f12": _F12, "jk": _JK, "separate": _MP2}
    card = FocalBasis(2, "m", _OBS, jk_fit=_JK, mp2_fit=fits[mp2], f12_fit=_F12, cabs=_CABS, beta=0.9)
    steps = plan_singlepoint(
        _ATOMS,
        FocalSeries(card),
        FocalSeries(card),
        card,
        charge=charge,
        multiplicity=mult,
        root_id=root_id,
        correlation_space_id=space,
        backend="cpu_reference",
    ).steps
    return next(r for r, _ in steps if r.role == "mp2_f12_correlation")


def _layout(shell: Path) -> dict[str, np.ndarray]:
    return focal_shell_layout(_request(), shell, host_reference=True, budget_mib=512)


def _rows_bytes(layout: Mapping[str, np.ndarray], rows: int) -> int:
    norb = int(layout["ao_sizes"][0])
    return rows * norb * norb * 8


def test_auxiliary_tiles_cover_whole_fitting_shells() -> None:
    shell = f12_host_shell()
    layout = _layout(shell)
    naux = int(layout["ao_sizes"][1])
    one = auxiliary_tiles(layout, 1 << 40, shell, host_reference=True)
    assert len(one) == 1 and (one[0].row_start, one[0].row_stop) == (0, naux)
    for rows in (1, 3, 7):
        tiles = auxiliary_tiles(layout, _rows_bytes(layout, rows), shell, host_reference=True)
        assert len(tiles) > 1
        assert tiles[0].row_start == 0 and tiles[-1].row_stop == naux
        widths = 2 * np.asarray(layout["angular"]) + 1
        for left, right in itertools.pairwise(tiles):
            assert left.row_stop == right.row_start and left.shell_stop == right.shell_start
        for tile in tiles:
            count = tile.row_stop - tile.row_start
            assert count == int(widths[tile.shell_start : tile.shell_stop].sum())
            assert count <= rows or tile.shell_stop - tile.shell_start == 1
    with pytest.raises(ValueError, match="positive"):
        auxiliary_tiles(layout, 0, shell, host_reference=True)


@pytest.mark.parametrize("op", _OPERATORS)
def test_tile_forward_rows_are_the_full_panel_rows(op: str) -> None:
    shell = f12_host_shell()
    layout = _layout(shell)
    full = forward_single_ao_operator(layout, shell, op, host_reference=True)
    tiles = auxiliary_tiles(layout, _rows_bytes(layout, 4), shell, host_reference=True)
    assert len(tiles) > 2
    for tile in tiles:
        rows = forward_single_ao_operator(layout, shell, op, host_reference=True, tile=tile)
        assert rows.shape == (tile.row_stop - tile.row_start, *full.shape[1:])
        np.testing.assert_array_equal(rows, full[tile.rows])


def _orbital_shell_ends(layout: Mapping[str, np.ndarray]) -> tuple[list[int], list[int]]:
    """AO counts that end an orbital shell before the last, and counts inside a shell."""
    widths = 2 * np.asarray(layout["angular"])[: int(layout["orbital_shell_count"])] + 1
    starts = np.concatenate(([0], np.cumsum(widths)))
    inside = [int(s) + 1 for s, w in zip(starts, widths, strict=False) if w > 1]
    return [int(n) for n in starts[1:-1]], inside


@pytest.mark.parametrize("op", _OPERATORS)
def test_leading_orbital_tile_evaluates_the_leading_panel_block(op: str) -> None:
    shell = f12_host_shell()
    layout = _layout(shell)
    full = forward_single_ao_operator(layout, shell, op, host_reference=True)
    ends, inside = _orbital_shell_ends(layout)
    assert len(ends) > 3 and inside
    for n in ends:
        tile = leading_orbital_tile(layout, n, shell, host_reference=True)
        assert tile is not None and tile.rows == slice(0, len(full))
        block = forward_single_ao_operator(layout, shell, op, host_reference=True, tile=tile)
        np.testing.assert_array_equal(block, full[:, :n, :n])
    for n in (0, inside[0], full.shape[1], full.shape[1] + 1):
        assert leading_orbital_tile(layout, n, shell, host_reference=True) is None


@pytest.mark.parametrize("op", _OPERATORS)
def test_leading_orbital_tile_contracts_the_leading_block_adjoint(op: str) -> None:
    shell = f12_host_shell()
    layout = _layout(shell)
    norb, naux = map(int, layout["ao_sizes"])
    n = _orbital_shell_ends(layout)[0][-2]
    weight = np.random.default_rng(20261127).standard_normal((naux, n, n))
    padded = np.zeros((naux, norb, norb))
    padded[:, :n, :n] = weight
    full = contract_single_channel(layout, "ao", op, padded, shell, host_reference=True)
    tile = leading_orbital_tile(layout, n, shell, host_reference=True)
    got = contract_single_channel(layout, "ao", op, weight, shell, host_reference=True, tile=tile)
    assert float(np.max(np.abs(full))) > 1e-3
    np.testing.assert_allclose(got, full, rtol=0, atol=1e-13 * float(np.max(np.abs(full))))


@pytest.mark.parametrize("op", _OPERATORS)
def test_tile_sink_gradients_sum_to_the_full_gradient(op: str) -> None:
    shell = f12_host_shell()
    layout = _layout(shell)
    norb, naux = map(int, layout["ao_sizes"])
    weight = np.random.default_rng(20261126).standard_normal((naux, norb, norb))
    full = contract_single_channel(layout, "ao", op, weight, shell, host_reference=True)
    tiles = auxiliary_tiles(layout, _rows_bytes(layout, 4), shell, host_reference=True)
    tiled = sum(
        contract_single_channel(
            layout,
            "ao",
            op,
            np.ascontiguousarray(weight[tile.rows]),
            shell,
            host_reference=True,
            tile=tile,
        )
        for tile in tiles
    )
    assert float(np.max(np.abs(full))) > 1e-3
    np.testing.assert_allclose(tiled, full, rtol=0, atol=1e-13 * float(np.max(np.abs(full))))
    with pytest.raises(ValueError, match="AO adjoints"):
        contract_single_channel(
            layout, "metric", op, weight[:2, :2], shell, host_reference=True, tile=tiles[0]
        )


class _RebuiltRows:
    """Row tiles of one streamed panel whose sink hands each reassembled AO adjoint to deliver."""

    def __init__(
        self, panel: _f12_focal_molecular._Panel, rows: int, deliver: Callable[[str, np.ndarray], None]
    ) -> None:
        self.pending: dict[str, np.ndarray] = {}
        self.deliver = deliver
        stream = streamed_panel_rows(
            panel.layout,
            panel.library,
            host_reference=panel.host_reference,
            coulomb_only=panel.coulomb_only,
            budget_mib=panel.budget_mib,
            slater_normalization=panel.slater_normalization,
            sink=self.sink,
            max_bytes=_rows_bytes(panel.layout, rows),
        )
        assert stream is not None and len(stream.tiles) > 2
        self.stream = stream

    def sink(self, ao_name: str, tile: AuxiliaryTile, bar_rows: np.ndarray) -> None:
        full = self.pending.setdefault(
            ao_name, np.zeros((self.stream.tiles[-1].row_stop, *bar_rows.shape[1:]))
        )
        full[tile.rows] = bar_rows
        if tile is self.stream.tiles[-1]:
            self.deliver(ao_name, self.pending.pop(ao_name))


def _tiled_increment(
    rows: int, used: list[str], *, f12: bool = True, jk: bool = False, drop_obs: bool = False
) -> Callable[..., object]:
    """Wrap the streamed increment with row tiles that rebuild the provider's full AO adjoints."""
    original = _f12_focal_molecular.streamed_f12_increment

    def increment(
        *args: object, ao_bar_sink: Callable[[str, np.ndarray], None], **kwargs: object
    ) -> object:
        for key in ("f12_rows", "jk_rows"):
            assert kwargs.pop(key, None) is None, f"the provider already row-tiles {key}"
        streams: list[_RebuiltRows] = []
        extra: dict[str, object] = {"ao_bar_sink": ao_bar_sink}
        if f12:
            streams.append(_RebuiltRows(args[4].ao_loader.__self__, rows, ao_bar_sink))
            extra = {"ao_bar_sink": None, "f12_rows": streams[-1].stream}
            used.append("f12")
        jk_weight: dict[str, np.ndarray] = {}
        if jk:
            streams.append(_RebuiltRows(args[3].ao_loader.__self__, rows, jk_weight.__setitem__))
            extra["jk_rows"] = streams[-1].stream
            used.append("jk")
            if drop_obs:
                args = (*args[:3], replace(args[3], obs_coulomb=None), *args[4:])
        result = original(*args, **extra, **kwargs)
        assert all(not s.pending for s in streams)
        if jk:
            assert "ao_coulomb" not in result.jkfit_weights
            result.jkfit_weights["ao_coulomb"] = jk_weight.pop("ao_coulomb")
        return result

    return increment


_PAIR_CASES = [
    ("rhf", 0, 1, "f12", "all-active"),
    ("rhf", 0, 1, "jk", "frozen-core"),
    ("uhf", 1, 2, "separate", "all-active"),
    ("uhf", 1, 2, "f12", "frozen-core"),
]


@pytest.mark.parametrize(
    ("root_id", "charge", "mult", "mp2", "space", "streams"),
    [
        *((*case, "f12") for case in _PAIR_CASES),
        *((*case, "f12+jk") for case in _PAIR_CASES),
        ("rhf", 0, 1, "f12", "all-active", "jk-without-obs"),
        ("uhf", 1, 2, "separate", "frozen-core", "jk-without-obs"),
    ],
)
def test_tiled_pair_increment_matches_the_untiled_stream(
    monkeypatch: pytest.MonkeyPatch,
    root_id: str,
    charge: int,
    mult: int,
    mp2: str,
    space: str,
    streams: str,
) -> None:
    shell = f12_host_shell()
    req = _request(root_id=root_id, charge=charge, mult=mult, mp2=mp2, space=space)
    monkeypatch.setenv("GENERATIVEQC_F12_STREAM_PANELS", "1")
    clear_projected_source_cache()
    ref = MolecularFocalProvider(shell_library=shell).low_order_energy_and_forces(
        req, include_hf_cabs=False
    )
    clear_projected_source_cache()
    used: list[str] = []
    wrapped = _tiled_increment(
        3, used, f12="f12" in streams, jk="jk" in streams, drop_obs=streams == "jk-without-obs"
    )
    reverses: list[int] = []
    tiled_reverse = _f12_ext_fock_native.tiled_ext_fock_reverse

    def counted_reverse(*args: object, **kwargs: object) -> object:
        reverses.append(1)
        return tiled_reverse(*args, **kwargs)

    jk_loads: list[str] = []
    load_ao = _f12_focal_molecular._Panel.load_ao

    def counted_load(panel: _f12_focal_molecular._Panel, ao_name: str) -> np.ndarray:
        if panel.streaming and panel.coulomb_only and inside:
            jk_loads.append(ao_name)
        return load_ao(panel, ao_name)

    def increment(*args: object, **kwargs: object) -> object:
        nonlocal inside
        inside = True
        try:
            return wrapped(*args, **kwargs)
        finally:
            inside = False

    inside = False
    monkeypatch.setattr(_f12_focal_molecular, "streamed_f12_increment", increment)
    monkeypatch.setattr(_f12_ext_fock_native, "tiled_ext_fock_reverse", counted_reverse)
    monkeypatch.setattr(_f12_focal_molecular._Panel, "load_ao", counted_load)
    tiled = MolecularFocalProvider(shell_library=shell).low_order_energy_and_forces(
        req, include_hf_cabs=False
    )
    clear_projected_source_cache()
    assert used
    if "jk" in streams:
        assert reverses and not jk_loads
    assert tiled.energies.mp2_f12_correlation_energy == pytest.approx(
        ref.energies.mp2_f12_correlation_energy, abs=1e-13, rel=0
    )
    np.testing.assert_allclose(
        tiled.mp2_f12_correlation_forces, ref.mp2_f12_correlation_forces, rtol=0, atol=1e-12
    )


def test_row_stream_requires_a_streamed_panel_and_ordered_tiles() -> None:
    shell = f12_host_shell()
    layout = _layout(shell)
    tiles = auxiliary_tiles(layout, _rows_bytes(layout, 4), shell, host_reference=True)
    naux = tiles[-1].row_stop
    stream = AuxiliaryRowStream(tiles, lambda *_: None, lambda *_: None)
    stream.check(naux)
    with pytest.raises(ValueError, match="cover"):
        stream.check(naux + 1)
    with pytest.raises(ValueError, match="cover"):
        AuxiliaryRowStream(tiles[::-1], stream.load, stream.sink).check(naux)


def test_streamed_panel_rows_load_the_full_panel_rows() -> None:
    shell = f12_host_shell()
    layout = _layout(shell)
    options = {
        "host_reference": True,
        "coulomb_only": False,
        "budget_mib": 512,
        "slater_normalization": DEFAULT_SLATER_FIT_NORMALIZATION,
    }
    assert streamed_panel_rows(layout, shell, **options, max_bytes=1 << 40) is None
    stream = streamed_panel_rows(layout, shell, **options, max_bytes=_rows_bytes(layout, 5))
    assert stream is not None and stream.sink is None and len(stream.tiles) > 2
    stream.check(int(layout["ao_sizes"][1]))
    full = forward_single_ao_operator(layout, shell, "coulomb", host_reference=True)
    for tile in stream.tiles:
        np.testing.assert_array_equal(stream.load("ao_coulomb", tile), full[tile.rows])
