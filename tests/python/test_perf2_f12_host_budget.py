"""Streamed F12 panels stay whole when memory allows, tile to fit, and keep a ceiling."""

from __future__ import annotations

import pickle
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from generativeqc._f12_ram_hygiene import (
    PANEL_ROW_TILE_BYTES,
    PANEL_TILES_ENV,
    HostMemoryCapacityError,
    PanelPhaseFootprint,
    admit_panel_phases,
    capture_panel_plans,
    capture_ram_trace,
    host_memory_headroom_bytes,
    plan_panel_rows,
    streamed_pair_footprint,
    streamed_singles_footprint,
)

if TYPE_CHECKING:
    from conftest import NativeCxx

ROOT = Path(__file__).resolve().parents[2]
_MIB = 1 << 20
_GIB = 1 << 30

# Machine MemAvailable is 256 GiB; job and ancestor cgroups leave less.
_HEADROOM_GIB = {
    "unlimited": 256,
    "job": 32,
    "ancestor": 8,
    "exhausted": 0,
    "malformed": None,
    "missing-usage": None,
    "missing-group": None,
    "missing-memory": None,
    "v1": 16,
    "hybrid-without-unified": None,
    "escaping-path": None,
}


def _machine(
    tmp_path: Path, mode: str, resident_kib: int | None = None
) -> tuple[Path, Path]:
    proc, groups = tmp_path / "proc", tmp_path / "cgroups"
    (proc / "self").mkdir(parents=True)
    (proc / "meminfo").write_text(
        "MemTotal: 536870912 kB\nMemAvailable: 268435456 kB\n"
    )
    if resident_kib is not None:
        (proc / "self/status").write_text(
            f"Name:\tpython\nVmHWM:\t{2 * resident_kib} kB\nVmRSS:\t{resident_kib} kB\n"
        )
    (proc / "self/cgroup").write_text("0::/job/step\n")
    step = groups / "job/step"
    step.mkdir(parents=True)
    (step / "memory.max").write_text("max\n")
    if mode in {"job", "ancestor", "exhausted", "malformed", "missing-usage"}:
        (step.parent / "memory.max").write_text(str(64 << 30))
        (step.parent / "memory.current").write_text(str(32 << 30))
    if mode == "ancestor":
        (groups / "memory.max").write_text(str(80 << 30))
        (groups / "memory.current").write_text(str(72 << 30))
    if mode == "exhausted":
        (step.parent / "memory.current").write_text(str(65 << 30))
    if mode == "malformed":
        (step.parent / "memory.max").write_text("123garbage")
    if mode == "missing-usage":
        (step.parent / "memory.current").unlink()
    if mode == "missing-group":
        (proc / "self/cgroup").write_text("0::/unavailable\n")
    if mode == "missing-memory":
        (proc / "meminfo").unlink()
    if mode in {"v1", "hybrid-without-unified"}:
        lines = "8:cpu,cpuacct:/job\n7:memory:/job\n"
        if mode == "hybrid-without-unified":
            lines += "0::/elsewhere\n"
        (proc / "self/cgroup").write_text(lines)
        job = groups / "memory/job"
        job.mkdir(parents=True)
        (job / "memory.limit_in_bytes").write_text(str(32 << 30))
        (job / "memory.usage_in_bytes").write_text(str(16 << 30))
    if mode == "escaping-path":
        (proc / "self/cgroup").write_text("0::/job/../job/step\n")
    return proc, groups


def _gib(value: int | None) -> int | None:
    return None if value is None else value * _GIB


@pytest.mark.parametrize(("mode", "expected_gib"), _HEADROOM_GIB.items())
def test_headroom_obeys_every_memory_cgroup_ancestor(
    tmp_path: Path, mode: str, expected_gib: int | None
) -> None:
    proc, groups = _machine(tmp_path, mode)
    assert host_memory_headroom_bytes(proc, groups) == _gib(expected_gib)


# Containers mount their memory hierarchy at its own cgroup, which
# /proc/self/cgroup names by its path in the host hierarchy.
_CONTAINER_HEADROOM_GIB = {
    "v1": 28,
    "v2": 36,
    "v2-nested": 16,
    "outside-mount-root": None,
    "undecodable-mountinfo": 32,
}


def _container(tmp_path: Path, mode: str) -> tuple[Path, Path]:
    if mode == "undecodable-mountinfo":
        proc, groups = _machine(tmp_path, "job")
        (proc / "self/mountinfo").write_bytes(
            b"30 1 0:20 / /sys/fs/cgroup\xff - cgroup2 x rw\n"
        )
        return proc, groups
    proc, groups = _machine(tmp_path, "unlimited")
    mounts = [f"30 1 0:20 / {groups} rw - tmpfs tmpfs rw\n"]
    mounts.append(
        f"31 30 0:21 /kubepods/pod/ctr {groups / 'cpu'} ro - cgroup cgroup rw,cpu\n"
    )
    if mode in {"v1", "outside-mount-root"}:
        path = "/kubepods/pod/ctr" if mode == "v1" else "/elsewhere/ctr"
        (proc / "self/cgroup").write_text(
            f"8:cpu:/kubepods/pod/ctr\n7:memory:{path}\n0::/\n"
        )
        mounts.append(
            f"32 30 0:22 /kubepods/pod/ctr {groups / 'memory'} ro - cgroup cgroup rw,memory\n"
        )
        (groups / "memory").mkdir()
        (groups / "memory/memory.limit_in_bytes").write_text(str(48 << 30))
        (groups / "memory/memory.usage_in_bytes").write_text(str(20 << 30))
    else:
        nested = mode == "v2-nested"
        (proc / "self/cgroup").write_text("0::/pod/ctr\n" if nested else "0::/\n")
        unified = tmp_path / "unified mount"
        point = str(unified).replace(" ", "\\040")
        mounts.append(
            f"33 1 0:23 {'/pod' if nested else '/'} {point} rw - cgroup2 cgroup2 rw\n"
        )
        (unified / "ctr").mkdir(parents=True)
        (unified / "memory.max").write_text(str((24 if nested else 40) << 30))
        (unified / "memory.current").write_text(str((8 if nested else 4) << 30))
        (tmp_path / "memory.max").write_text(str(1 << 30))
        (tmp_path / "memory.current").write_text(str(1 << 30))
    (proc / "self/mountinfo").write_text("".join(mounts))
    return proc, groups


@pytest.mark.parametrize(("mode", "expected_gib"), _CONTAINER_HEADROOM_GIB.items())
def test_headroom_locates_container_cgroups_through_their_mounts(
    tmp_path: Path, mode: str, expected_gib: int | None
) -> None:
    proc, groups = _container(tmp_path, mode)
    assert host_memory_headroom_bytes(proc, groups) == _gib(expected_gib)


@pytest.fixture(scope="module")
def budget_probe(
    tmp_path_factory: pytest.TempPathFactory, native_cxx: NativeCxx
) -> Path:
    directory = tmp_path_factory.mktemp("f12-host-budget")
    source = directory / "probe.cpp"
    source.write_text(
        '#include <iostream>\n#include "runtime/host_cache_budget.hpp"\n'
        "int main(int argc, char** argv) { if(argc != 3) return 1; "
        "std::cout << generativeqc::runtime::automatic_host_cache_bytes(argv[1],argv[2]); }\n"
    )
    executable = directory / "probe"
    native_cxx.build_executable(
        [source], executable, compile_args=("-std=c++20", f"-I{ROOT / 'src'}")
    )
    return executable


@pytest.mark.parametrize("mode", _HEADROOM_GIB)
def test_headroom_is_the_observation_behind_the_native_cache_allowance(
    tmp_path: Path, budget_probe: Path, mode: str
) -> None:
    proc, groups = _machine(tmp_path, mode)
    native = subprocess.run(
        [str(budget_probe), str(proc), str(groups)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert int(native.stdout) == min(
        32 * _GIB, (host_memory_headroom_bytes(proc, groups) or 0) // 4
    )


# A phase that adds 20 GiB with whole panels, or 4 GiB beside two row tiles of at
# least 64 MiB each.
_PHASE = PanelPhaseFootprint(whole=20 * _GIB, fixed=4 * _GIB, min_tile=64 * _MIB)


def test_whole_panels_need_a_quarter_more_than_their_estimate(tmp_path: Path) -> None:
    proc, groups = _machine(tmp_path, "job")
    paths = {"proc": proc, "cgroups": groups}
    fits = PanelPhaseFootprint(
        whole=32 * _GIB * 4 // 5, fixed=4 * _GIB, min_tile=64 * _MIB
    )
    over = PanelPhaseFootprint(whole=fits.whole + 1, fixed=4 * _GIB, min_tile=64 * _MIB)
    with capture_ram_trace() as trace, capture_panel_plans() as plans:
        assert plan_panel_rows("pair", fits, **paths) is None
        assert plan_panel_rows("pair", over, **paths) == PANEL_ROW_TILE_BYTES
    assert [entry["phase"] for entry in trace] == [
        "pair_panels_whole",
        "pair_panels_tiled",
    ]
    assert [(p["schedule"], p["need_bytes"], p["headroom_bytes"]) for p in plans] == [
        ("whole", fits.whole, 32 * _GIB),
        ("tiled", 4 * _GIB + 2 * PANEL_ROW_TILE_BYTES, 32 * _GIB),
    ]


def test_a_host_ceiling_plans_the_tiles_that_fit_below_it(tmp_path: Path) -> None:
    proc, groups = _machine(tmp_path, "unlimited", resident_kib=3 << 20)
    paths = {"proc": proc, "cgroups": groups}
    resident_mib = 3 << 10

    def plan(above_resident_mib: int) -> int | None:
        budget = resident_mib + above_resident_mib
        return plan_panel_rows("pair", _PHASE, host_budget_mib=budget, **paths)

    assert plan(25 << 10) is None
    assert plan((25 << 10) - 1) == PANEL_ROW_TILE_BYTES
    # 4/5 of 5870 MiB holds 4 GiB beside two 300 MiB tiles.
    assert plan(5870) == 300 * _MIB
    # The narrowest tiles need 5/4 of 4 GiB + 2 * 64 MiB.
    assert plan(5280) == 64 * _MIB
    with pytest.raises(HostMemoryCapacityError) as rejected:
        plan(5279)
    error = rejected.value
    assert (error.phase, error.need_bytes, error.resident_bytes) == (
        "pair",
        4 * _GIB + 128 * _MIB,
        3 * _GIB,
    )


def test_a_host_ceiling_rejects_an_exceeded_or_unreadable_resident_set(
    tmp_path: Path,
) -> None:
    proc, groups = _machine(tmp_path, "unlimited", resident_kib=3 << 20)
    paths = {"proc": proc, "cgroups": groups}
    with pytest.raises(HostMemoryCapacityError) as over:
        plan_panel_rows("singles", _PHASE, host_budget_mib=3 << 10, **paths)
    assert over.value.resident_bytes == 3 * _GIB
    (proc / "self/status").unlink()
    with pytest.raises(HostMemoryCapacityError) as blind:
        plan_panel_rows("singles", _PHASE, host_budget_mib=64 << 10, **paths)
    assert blind.value.resident_bytes is None
    assert plan_panel_rows("singles", _PHASE, **paths) is None


def test_the_headroom_alone_shapes_tiles_but_never_rejects(tmp_path: Path) -> None:
    proc, groups = _machine(tmp_path, "ancestor")
    paths = {"proc": proc, "cgroups": groups}
    phase = PanelPhaseFootprint(whole=20 * _GIB, fixed=5 * _GIB, min_tile=64 * _MIB)
    assert (
        plan_panel_rows("pair", phase, **paths) == (4 * 8 * _GIB // 5 - 5 * _GIB) // 2
    )
    heavy = PanelPhaseFootprint(whole=20 * _GIB, fixed=10 * _GIB, min_tile=64 * _MIB)
    assert plan_panel_rows("pair", heavy, **paths) == 1
    blind = _machine(tmp_path / "blind", "missing-group")
    assert (
        plan_panel_rows("pair", phase, proc=blind[0], cgroups=blind[1])
        == PANEL_ROW_TILE_BYTES
    )
    ceiling_only = _machine(tmp_path / "ceiling", "missing-group", resident_kib=1 << 20)
    paths = {"proc": ceiling_only[0], "cgroups": ceiling_only[1]}
    assert plan_panel_rows("pair", phase, host_budget_mib=26 << 10, **paths) is None


def test_panels_without_row_tiles_stay_whole_unless_the_ceiling_forbids_it(
    tmp_path: Path,
) -> None:
    proc, groups = _machine(tmp_path, "ancestor", resident_kib=1 << 20)
    paths = {"proc": proc, "cgroups": groups}
    untileable = PanelPhaseFootprint(whole=20 * _GIB, fixed=4 * _GIB, min_tile=None)
    assert untileable.narrowest == 20 * _GIB
    assert plan_panel_rows("pair", untileable, **paths) is None
    assert (
        plan_panel_rows("pair", untileable, host_budget_mib=26 << 10, **paths) is None
    )
    with pytest.raises(HostMemoryCapacityError):
        plan_panel_rows("pair", untileable, host_budget_mib=25 << 10, **paths)


def test_forced_row_tiles_apply_where_whole_panels_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proc, groups = _machine(tmp_path, "unlimited")
    paths = {"proc": proc, "cgroups": groups}
    monkeypatch.setenv(PANEL_TILES_ENV, "1")
    untileable = PanelPhaseFootprint(whole=_GIB, fixed=0, min_tile=None)
    with capture_panel_plans() as plans:
        assert plan_panel_rows("singles", _PHASE, **paths) == PANEL_ROW_TILE_BYTES
        assert plan_panel_rows("singles", untileable, **paths) is None
    assert [(p["schedule"], p["forced_tiles"]) for p in plans] == [
        ("tiled", True),
        ("whole", True),
    ]


def test_admission_rejects_only_what_the_narrowest_tiles_exceed(tmp_path: Path) -> None:
    proc, _ = _machine(tmp_path, "unlimited", resident_kib=3 << 20)
    singles = PanelPhaseFootprint(whole=8 * _GIB, fixed=_GIB, min_tile=64 * _MIB)
    phases = {"singles": singles, "pair": _PHASE}
    admit_panel_phases(phases, (3 << 10) + 5280, proc=proc)
    with pytest.raises(HostMemoryCapacityError) as rejected:
        admit_panel_phases(phases, (3 << 10) + 5279, proc=proc)
    assert rejected.value.phase == "pair"
    admit_panel_phases({}, 1, proc=proc)
    (proc / "self/status").unlink()
    with pytest.raises(HostMemoryCapacityError):
        admit_panel_phases(phases, 1 << 20, proc=proc)


def test_capacity_errors_are_memory_errors_that_survive_pickling() -> None:
    error = HostMemoryCapacityError("singles", 5 * _GIB, 8 << 10, 6 * _GIB)
    copy = pickle.loads(pickle.dumps(error))  # noqa: S301
    assert isinstance(copy, MemoryError)
    assert (copy.phase, copy.need_bytes, copy.host_budget_mib, copy.resident_bytes) == (
        "singles",
        5 * _GIB,
        8 << 10,
        6 * _GIB,
    )
    assert (
        str(copy)
        == str(error)
        == (
            "the streamed singles phase needs 6400 MiB of host memory with its narrowest "
            "schedule, but host_budget_mib is 8192 and 6144 MiB is already resident"
        )
    )


# (ext, Q_f12, Q_jk, obs) of C4H6Br2O and C4H6OI2 (44 doubly occupied) at ha-D and ha-T, the
# host growth in GiB of the baseline's pair phase and CABS singles measured on L20, and the
# growth of both phases with 1 GiB row tiles measured on A100 (None: not measured).
_MEASURED = {
    "C4H6Br2O ha-D": ((1237, 1162, 1017, 335), (26.52, 24.27), (13.31, 3.53)),
    "C4H6OI2 ha-D": ((1187, 1158, 921, 335), (24.80, 20.18), (12.69, 3.29)),
    "C4H6Br2O ha-T": ((1698, 1462, 1017, 599), (56.89, 45.08), (22.58, None)),
    "C4H6OI2 ha-T": ((1722, 1436, 921, 605), (56.87, 41.99), (22.23, None)),
}


@pytest.mark.parametrize("case", _MEASURED)
def test_phase_estimates_bound_the_measured_host_growth(case: str) -> None:
    dims, (pair_whole, singles_whole), (pair_tiled, singles_tiled) = _MEASURED[case]
    ext, q_f12, q_jk, obs = dims
    # 1 GiB row tiles exceed every fitting shell.
    shape = {"ext": ext, "obs": obs, "occupied": (44,), "widest_rows": 1}
    pair = streamed_pair_footprint(q_f12=q_f12, q_jk=q_jk, **shape)
    singles = streamed_singles_footprint(q_jk=q_jk, **shape)
    assert pair_whole * _GIB < pair.whole < 1.15 * pair_whole * _GIB
    assert singles_whole * _GIB < singles.whole < 1.25 * singles_whole * _GIB
    assert pair_tiled * _GIB < pair.tiled(_GIB) < 1.4 * pair_tiled * _GIB
    if singles_tiled is not None:
        assert singles_tiled * _GIB < singles.tiled(_GIB) < 1.6 * singles_tiled * _GIB
