"""The molecular provider tiles streamed panels only when the host budget requires it."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

import numpy as np
import pytest
from conftest import f12_host_shell
from generativeqc import (
    _f12_ext_fock_native,
    _f12_focal_integrals,
    _f12_focal_molecular,
    _f12_focal_reference,
    _f12_focal_singles,
    _f12_ram_hygiene,
)
from generativeqc._f12_ram_hygiene import (
    PANEL_TILES_ENV,
    HostMemoryCapacityError,
    PanelPhaseFootprint,
    capture_panel_plans,
    capture_ram_trace,
)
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
_JK = _basis("jk", ((0, 4.0), (1, 0.9), (0, 0.2)), ((0, 24.0), (1, 5.0), (2, 1.8), (0, 0.3)))
_F12 = _basis(
    "f12", ((0, 5.0), (1, 1.1), (0, 0.25)), ((0, 30.0), (1, 6.0), (2, 1.5), (0, 0.35), (1, 0.4))
)
_MP2 = _basis("mp2", ((0, 4.5), (1, 1.0), (0, 0.22)), ((0, 27.0), (1, 5.5), (2, 1.3), (0, 0.32)))


def _request(root_id: str, charge: int, mult: int, mp2: str):  # noqa: ANN202
    fits = {"f12": _F12, "jk": _JK, "separate": _MP2}
    card = FocalBasis(2, "m", _OBS, jk_fit=_JK, mp2_fit=fits[mp2], f12_fit=_F12, cabs=_CABS, beta=0.9)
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


class _PanelWork:
    """[Q, ext, ext] panel evaluations per (Coulomb-only fit, operator) in units of whole panels."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.whole: Counter[tuple[bool, str]] = Counter()
        self.tiled: Counter[tuple[bool, str]] = Counter()
        self.leading: Counter[tuple[bool, str]] = Counter()
        provider = _f12_focal_molecular.forward_single_ao_operator
        rows = _f12_focal_integrals.forward_single_ao_operator

        def provider_forward(*args: object, tile: object = None, **kwargs: object) -> np.ndarray:
            key = (bool(kwargs.get("coulomb_only")), str(args[2]))
            (self.whole if tile is None else self.leading)[key] += 1
            return provider(*args, tile=tile, **kwargs)

        def row_forward(*args: object, tile: object = None, **kwargs: object) -> np.ndarray:
            key = (bool(kwargs.get("coulomb_only")), str(args[2]))
            naux = int(args[0]["ao_sizes"][1])
            self.tiled[key] += 1 if tile is None else (tile.row_stop - tile.row_start) / naux
            return rows(*args, tile=tile, **kwargs)

        monkeypatch.setattr(_f12_focal_molecular, "forward_single_ao_operator", provider_forward)
        monkeypatch.setattr(_f12_focal_integrals, "forward_single_ao_operator", row_forward)

    def clear(self) -> None:
        self.whole.clear()
        self.tiled.clear()
        self.leading.clear()


def _run(provider: MolecularFocalProvider, req: object) -> tuple[object, list[str]]:
    clear_projected_source_cache()
    with capture_ram_trace() as trace:
        result = provider.low_order_energy_and_forces(req)
    clear_projected_source_cache()
    suffixes = ("_panels_whole", "_panels_tiled")
    return result, [str(entry["phase"]) for entry in trace if str(entry["phase"]).endswith(suffixes)]


def _assert_same_endpoint(tiled: object, whole: object) -> None:
    assert tiled.energies.mp2_f12_correlation_energy == pytest.approx(
        whole.energies.mp2_f12_correlation_energy, abs=1e-13, rel=0
    )
    assert tiled.energies.cabs_spin_energies == pytest.approx(
        whole.energies.cabs_spin_energies, abs=1e-13, rel=0
    )
    np.testing.assert_allclose(
        tiled.mp2_f12_correlation_forces, whole.mp2_f12_correlation_forces, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(tiled.hf_cabs_forces, whole.hf_cabs_forces, rtol=0, atol=1e-12)


def _scaled(whole: int, fixed: int) -> Callable[..., PanelPhaseFootprint]:
    """A phase that adds whole bytes with whole panels, or fixed beside its real row tiles."""

    def footprint(**dims: object) -> PanelPhaseFootprint:
        min_tile = 8 * int(dims["widest_rows"]) * int(dims["ext"]) ** 2
        return PanelPhaseFootprint(whole=whole, fixed=fixed, min_tile=min_tile)

    return footprint


def _tight(ceiling: int) -> Callable[..., PanelPhaseFootprint]:
    """A phase that fits ceiling only with tiles one row wider than its widest fitting shell."""

    def footprint(**dims: object) -> PanelPhaseFootprint:
        row = 8 * int(dims["ext"]) ** 2
        min_tile = int(dims["widest_rows"]) * row
        fixed = 4 * ceiling // 5 - 2 * (min_tile + row)
        return PanelPhaseFootprint(whole=ceiling, fixed=fixed, min_tile=min_tile)

    return footprint


def _no_call(what: str) -> Callable[..., None]:
    def refuse(*_: object, **__: object) -> None:
        raise AssertionError(f"{what} ran above the host ceiling")

    return refuse


_JK_COULOMB = (True, "coulomb")


@pytest.mark.parametrize(
    ("root_id", "charge", "mult", "mp2"),
    [
        ("rhf", 0, 1, "f12"),
        ("uhf", 1, 2, "f12"),
        ("rhf", 0, 1, "jk"),
        ("rhf", 0, 1, "separate"),
        ("uhf", 1, 2, "separate"),
    ],
)
def test_row_tiled_provider_matches_whole_panel_streaming(
    monkeypatch: pytest.MonkeyPatch, root_id: str, charge: int, mult: int, mp2: str
) -> None:
    shell = f12_host_shell()
    req = _request(root_id, charge, mult, mp2)
    monkeypatch.setenv("GENERATIVEQC_F12_STREAM_PANELS", "1")
    monkeypatch.setattr(_f12_ram_hygiene, "host_memory_headroom_bytes", lambda *_: 1 << 50)
    monkeypatch.setattr(_f12_ram_hygiene, "PANEL_ROW_TILE_BYTES", 4096)
    work = _PanelWork(monkeypatch)
    whole, decisions = _run(MolecularFocalProvider(shell_library=shell), req)
    assert decisions == ["pair_panels_whole", "singles_panels_whole"]
    assert not work.tiled
    # Pair J/K forward and reverse and one CABS singles pass; the OBS block is a leading tile.
    assert work.whole[_JK_COULOMB] <= 3 and work.leading[_JK_COULOMB] <= 1
    f12_loads = {key: count for key, count in work.whole.items() if not key[0]}
    assert f12_loads and max(f12_loads.values()) <= 2
    work.clear()

    tiled_singles: list[int] = []
    singles = _f12_focal_singles._row_tiled_cabs_singles

    def counted_singles(*args: object, **kwargs: object) -> object:
        tiled_singles.append(1)
        return singles(*args, **kwargs)

    tiled_reverses: list[int] = []
    reverse = _f12_ext_fock_native.tiled_ext_fock_reverse

    def counted_reverse(*args: object, **kwargs: object) -> object:
        tiled_reverses.append(1)
        return reverse(*args, **kwargs)

    tile_adjoints: list[str] = []
    contract = _f12_focal_molecular.contract_single_channel

    def counted_contract(*args: object, tile: object = None, **kwargs: object) -> np.ndarray:
        if tile is not None:
            tile_adjoints.append(str(args[2]))
        return contract(*args, tile=tile, **kwargs)

    monkeypatch.setattr(_f12_focal_molecular, "contract_single_channel", counted_contract)
    monkeypatch.setattr(_f12_focal_singles, "_row_tiled_cabs_singles", counted_singles)
    monkeypatch.setattr(_f12_ext_fock_native, "tiled_ext_fock_reverse", counted_reverse)
    monkeypatch.setenv(PANEL_TILES_ENV, "1")
    tiled, decisions = _run(MolecularFocalProvider(shell_library=shell), req)
    assert decisions == ["pair_panels_tiled", "singles_panels_tiled"]
    assert tiled_singles and tiled_reverses
    assert len(tile_adjoints) > 5 and "coulomb" in tile_adjoints
    assert not work.whole
    # The fitted density comes from the OBS block, so each J/K forward is one pass.
    assert work.tiled[_JK_COULOMB] <= 4 + 1e-12 and work.leading[_JK_COULOMB] <= 1
    assert all(work.tiled[key] <= count + 1e-12 for key, count in f12_loads.items())
    _assert_same_endpoint(tiled, whole)


def test_pair_panels_tile_while_cabs_singles_stay_whole(monkeypatch: pytest.MonkeyPatch) -> None:
    shell = f12_host_shell()
    req = _request("uhf", 1, 2, "separate")
    monkeypatch.setenv("GENERATIVEQC_F12_STREAM_PANELS", "1")
    monkeypatch.setattr(_f12_ram_hygiene, "PANEL_ROW_TILE_BYTES", 4096)
    monkeypatch.setattr(_f12_ram_hygiene, "host_memory_headroom_bytes", lambda *_: 1 << 50)
    whole, _ = _run(MolecularFocalProvider(shell_library=shell), req)

    monkeypatch.setattr(_f12_ram_hygiene, "host_memory_headroom_bytes", lambda *_: 4 << 30)
    monkeypatch.setattr(_f12_focal_molecular, "streamed_pair_footprint", _scaled(5 << 30, 0))
    monkeypatch.setattr(_f12_focal_molecular, "streamed_singles_footprint", _scaled(3 << 30, 0))
    work = _PanelWork(monkeypatch)
    mixed, decisions = _run(MolecularFocalProvider(shell_library=shell), req)
    assert decisions == ["pair_panels_tiled", "singles_panels_whole"]
    assert work.whole[_JK_COULOMB] == 1 and work.tiled[_JK_COULOMB] > 0
    assert not {key for key in work.whole if not key[0]}
    _assert_same_endpoint(mixed, whole)


@pytest.mark.parametrize(("root_id", "charge", "mult"), [("rhf", 0, 1), ("uhf", 1, 2)])
def test_a_tight_host_ceiling_plans_row_tiles_with_the_same_endpoint(
    monkeypatch: pytest.MonkeyPatch, root_id: str, charge: int, mult: int
) -> None:
    shell = f12_host_shell()
    req = _request(root_id, charge, mult, "separate")
    monkeypatch.setenv("GENERATIVEQC_F12_STREAM_PANELS", "1")
    monkeypatch.setattr(_f12_ram_hygiene, "host_memory_headroom_bytes", lambda *_: 1 << 50)
    whole, decisions = _run(MolecularFocalProvider(shell_library=shell), req)
    assert decisions == ["pair_panels_whole", "singles_panels_whole"]

    # 2 GiB above a 1 GiB resident set holds each phase only with tiles of 6 rows,
    # one more than the widest fitting shell (d).
    monkeypatch.setattr(_f12_ram_hygiene, "_resident_bytes", lambda *_: 1 << 30)
    monkeypatch.setattr(_f12_focal_molecular, "streamed_pair_footprint", _tight(2 << 30))
    monkeypatch.setattr(_f12_focal_molecular, "streamed_singles_footprint", _tight(2 << 30))
    work = _PanelWork(monkeypatch)
    with capture_panel_plans() as plans:
        tiled, decisions = _run(
            MolecularFocalProvider(shell_library=shell, host_budget_mib=3 << 10), req
        )
    assert decisions == ["pair_panels_tiled", "singles_panels_tiled"]
    for plan in plans:
        row = plan["tile_bytes"] - plan["min_tile_bytes"]
        assert plan["min_tile_bytes"] == 5 * row
        assert 5 * plan["need_bytes"] <= 4 * (2 << 30)
    assert not work.whole and work.tiled[_JK_COULOMB] > 0
    _assert_same_endpoint(tiled, whole)


@pytest.mark.parametrize("host_budget_mib", [(3 << 10) - 1, 1 << 10, 1])
def test_a_ceiling_below_the_narrowest_tiles_is_rejected_before_the_reference(
    monkeypatch: pytest.MonkeyPatch, host_budget_mib: int
) -> None:
    req = _request("uhf", 1, 2, "separate")
    monkeypatch.setenv("GENERATIVEQC_F12_STREAM_PANELS", "1")
    monkeypatch.setattr(_f12_ram_hygiene, "_resident_bytes", lambda *_: 1 << 30)
    monkeypatch.setattr(_f12_focal_molecular, "streamed_pair_footprint", _tight(2 << 30))
    monkeypatch.setattr(_f12_focal_molecular, "streamed_singles_footprint", _tight(2 << 30))
    monkeypatch.setattr(_f12_focal_reference, "df_reference", _no_call("the reference"))
    provider = MolecularFocalProvider(
        shell_library=f12_host_shell(), host_budget_mib=host_budget_mib
    )
    with pytest.raises(HostMemoryCapacityError) as rejected:
        provider.low_order_energy_and_forces(req)
    assert (rejected.value.phase, rejected.value.resident_bytes) == ("pair", 1 << 30)


def test_a_phase_rejects_a_ceiling_its_resident_set_outgrew_and_releases_the_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    req = _request("rhf", 0, 1, "separate")
    monkeypatch.setenv("GENERATIVEQC_F12_STREAM_PANELS", "1")
    resident = {"bytes": 1 << 30}
    monkeypatch.setattr(_f12_ram_hygiene, "_resident_bytes", lambda *_: resident["bytes"])
    monkeypatch.setattr(_f12_focal_molecular, "streamed_pair_footprint", _tight(2 << 30))
    monkeypatch.setattr(_f12_focal_molecular, "streamed_singles_footprint", _tight(2 << 30))
    ordinary = _f12_focal_molecular.ordinary_df_ump2_unrelaxed

    def grown(*args: object, **kwargs: object) -> object:
        resident["bytes"] = 2 << 30
        return ordinary(*args, **kwargs)

    monkeypatch.setattr(_f12_focal_molecular, "ordinary_df_ump2_unrelaxed", grown)
    monkeypatch.setattr(
        _f12_focal_molecular, "streamed_f12_increment", _no_call("the F12 increment")
    )
    provider = MolecularFocalProvider(shell_library=f12_host_shell(), host_budget_mib=3 << 10)
    with pytest.raises(HostMemoryCapacityError) as rejected:
        provider.low_order_energy_and_forces(req)
    assert (rejected.value.phase, rejected.value.resident_bytes) == ("pair", 2 << 30)
    assert provider._pair_source_cache == {}


def test_streamed_panels_without_row_tiles_must_fit_the_ceiling_whole(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    req = _request("rhf", 0, 1, "separate")
    monkeypatch.setenv("GENERATIVEQC_F12_STREAM_PANELS", "1")
    monkeypatch.setattr(_f12_ram_hygiene, "_resident_bytes", lambda *_: 1 << 30)
    monkeypatch.setattr(_f12_focal_molecular, "streamed_pair_footprint", _tight(2 << 30))
    monkeypatch.setattr(_f12_focal_molecular, "streamed_singles_footprint", _tight(2 << 30))
    monkeypatch.setattr(_f12_focal_molecular, "streamed_panel_rows", lambda *_, **__: None)
    monkeypatch.setattr(
        _f12_focal_molecular, "streamed_f12_increment", _no_call("the F12 increment")
    )
    provider = MolecularFocalProvider(shell_library=f12_host_shell(), host_budget_mib=3 << 10)
    with capture_panel_plans() as plans, pytest.raises(HostMemoryCapacityError) as rejected:
        provider.low_order_energy_and_forces(req)
    assert (rejected.value.phase, rejected.value.need_bytes) == ("pair", 2 << 30)
    assert [plan["schedule"] for plan in plans] == ["tiled"]


def test_memory_errors_release_the_cached_sources_and_the_provider_recovers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shell = f12_host_shell()
    req = _request("rhf", 0, 1, "separate")
    monkeypatch.setenv("GENERATIVEQC_F12_STREAM_PANELS", "1")
    monkeypatch.setattr(_f12_ram_hygiene, "host_memory_headroom_bytes", lambda *_: 1 << 50)
    fresh, _ = _run(MolecularFocalProvider(shell_library=shell), req)
    provider = MolecularFocalProvider(shell_library=shell)
    singles = _f12_focal_molecular.reference_cabs_singles

    def exhausted(*_: object, **__: object) -> None:
        raise MemoryError("simulated host allocation failure")

    monkeypatch.setattr(_f12_focal_molecular, "reference_cabs_singles", exhausted)
    with pytest.raises(MemoryError, match="simulated"):
        provider.low_order_energy_and_forces(req)
    assert provider._pair_source_cache == {}
    monkeypatch.setattr(_f12_focal_molecular, "reference_cabs_singles", singles)
    again, _ = _run(provider, req)
    _assert_same_endpoint(again, fresh)


@pytest.mark.parametrize(("root_id", "charge", "mult"), [("rhf", 0, 1), ("uhf", 1, 2)])
def test_the_admission_check_predicts_the_dimensions_of_each_phase(
    monkeypatch: pytest.MonkeyPatch, root_id: str, charge: int, mult: int
) -> None:
    req = _request(root_id, charge, mult, "separate")
    monkeypatch.setenv("GENERATIVEQC_F12_STREAM_PANELS", "1")
    calls: dict[str, list[dict[str, object]]] = {}
    for name in ("streamed_pair_footprint", "streamed_singles_footprint"):
        original, seen = getattr(_f12_focal_molecular, name), calls.setdefault(name, [])

        def recorded(
            *, _original: Callable[..., PanelPhaseFootprint] = original,
            _seen: list[dict[str, object]] = seen, **dims: object,
        ) -> PanelPhaseFootprint:
            _seen.append(dims)
            return _original(**dims)

        monkeypatch.setattr(_f12_focal_molecular, name, recorded)
    _run(MolecularFocalProvider(shell_library=f12_host_shell(), host_budget_mib=1 << 20), req)
    for seen in calls.values():
        *predicted, planned = seen
        assert predicted and all(dims == planned for dims in predicted)
