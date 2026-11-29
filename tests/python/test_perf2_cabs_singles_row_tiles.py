"""Row-tiled CABS singles reproduce the whole-panel native singles energies and provider forces."""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING

import numpy as np
import pytest
from conftest import f12_host_shell
from generativeqc import _f12_focal_molecular, _f12_focal_singles
from generativeqc._f12_focal_integral_sink import AuxiliaryTile
from generativeqc._f12_ram_hygiene import AuxiliaryRowStream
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
    from collections.abc import Callable

    from generativeqc.experimental.f12_focal import FocalRequest

_ROWS_PER_TILE = 7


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


def _request(root_id: str, charge: int, mult: int) -> FocalRequest:
    obs = _basis("obs", ((0, 1.5), (0, 0.32)), ((0, 18.0), (0, 2.8), (1, 1.1), (0, 0.55)))
    cabs = _basis("cabs", ((0, 0.11),), ((0, 0.15), (1, 0.35)))
    jk = _basis("jk", ((0, 4.0), (1, 0.9), (0, 0.2)), ((0, 24.0), (1, 5.0), (2, 1.8), (0, 0.3)))
    f12 = _basis("f12", ((0, 5.0), (1, 1.1), (0, 0.25)), ((0, 30.0), (1, 6.0), (2, 1.5), (0, 0.35)))
    card = FocalBasis(2, "m", obs, jk_fit=jk, mp2_fit=f12, f12_fit=f12, cabs=cabs, beta=0.9)
    atoms = [("O", (0.0, 0.0, 0.0)), ("H", (0.0, 1.43, 1.10)), ("H", (0.15, -1.43, 1.10))]
    steps = plan_singlepoint(
        atoms,
        FocalSeries(card),
        FocalSeries(card),
        card,
        charge=charge,
        multiplicity=mult,
        root_id=root_id,
        correlation_space_id="all-active",
        backend="cpu_reference",
    ).steps
    return next(r for r, _ in steps if r.role == "mp2_f12_correlation")


def _row_tiled_singles(record: dict[str, int], *, with_obs: bool) -> Callable[..., object]:
    """Run the provider's whole-panel singles through row tiles and rebuild its three_center weight."""
    original = _f12_focal_molecular.reference_cabs_singles

    def singles(*args: object, three_center: np.ndarray, **kwargs: object) -> object:
        q, n = len(three_center), args[2].obs_ao_count
        bounds = [*range(0, q, _ROWS_PER_TILE), q]
        empty = np.empty(0, dtype=np.int64)
        tiles = tuple(
            AuxiliaryTile(0, 0, start, stop, empty, empty, empty, {})
            for start, stop in itertools.pairwise(bounds)
        )
        weight = np.full_like(three_center, np.nan)

        def load(ao_name: str, tile: AuxiliaryTile) -> np.ndarray:
            assert ao_name == "ao_coulomb"
            record["tile_loads"] += 1
            return three_center[tile.rows].copy()

        def sink(ao_name: str, tile: AuxiliaryTile, bar_rows: np.ndarray) -> None:
            assert ao_name == "ao_coulomb" and np.isnan(weight[tile.rows]).all()
            weight[tile.rows] = bar_rows

        def whole() -> np.ndarray:
            record["whole_loads"] += 1
            return three_center.copy()

        rows = AuxiliaryRowStream(tiles, load, sink)
        with pytest.raises(ValueError, match="three_center_rows"):
            original(*args, three_center=three_center, three_center_rows=rows, **kwargs)
        with pytest.raises(ValueError, match="three_center_rows"):
            original(
                *args,
                three_center=None,
                three_center_loader=whole,
                three_center_rows=AuxiliaryRowStream(tiles, load),
                **kwargs,
            )
        result = original(
            *args,
            three_center=None,
            three_center_loader=whole,
            obs_three_center=three_center[:, :n, :n].copy() if with_obs else None,
            three_center_rows=rows,
            **kwargs,
        )
        record["tiles"] = len(tiles)
        assert result.weights is not None and "three_center" not in result.weights
        assert not np.isnan(weight).any()
        result.weights["three_center"] = weight
        return result

    return singles


@pytest.mark.parametrize(
    ("root_id", "charge", "mult", "with_obs"),
    [("rhf", 0, 1, False), ("rhf", 0, 1, True), ("uhf", 1, 2, False), ("uhf", 1, 2, True), ("uhf", 0, 1, False)],
)
def test_row_tiled_singles_match_the_whole_panel(
    monkeypatch: pytest.MonkeyPatch, root_id: str, charge: int, mult: int, with_obs: bool
) -> None:
    shell = f12_host_shell()
    req = _request(root_id, charge, mult)
    clear_projected_source_cache()
    ref = MolecularFocalProvider(shell_library=shell).low_order_energy_and_forces(req)
    clear_projected_source_cache()
    record = {"tile_loads": 0, "whole_loads": 0, "tiles": 0}
    tiled_calls: list[int] = []
    tiled = _f12_focal_singles._row_tiled_cabs_singles

    def counted(*args: object, **kwargs: object) -> object:
        tiled_calls.append(1)
        return tiled(*args, **kwargs)

    monkeypatch.setattr(_f12_focal_singles, "_row_tiled_cabs_singles", counted)
    monkeypatch.setattr(
        _f12_focal_molecular, "reference_cabs_singles", _row_tiled_singles(record, with_obs=with_obs)
    )
    got = MolecularFocalProvider(shell_library=shell).low_order_energy_and_forces(req)
    clear_projected_source_cache()
    assert tiled_calls and record["tiles"] > 2
    passes = 2 if with_obs else 3
    assert record["whole_loads"] == 0 and record["tile_loads"] == passes * record["tiles"]
    assert got.energies.cabs_spin_energies == pytest.approx(
        ref.energies.cabs_spin_energies, abs=1e-12, rel=0
    )
    np.testing.assert_allclose(got.hf_cabs_forces, ref.hf_cabs_forces, rtol=0, atol=1e-11)
    np.testing.assert_allclose(
        got.mp2_f12_correlation_forces, ref.mp2_f12_correlation_forces, rtol=0, atol=1e-13
    )
