"""Host-RAM hygiene, streaming thresholds, phase diagnostics, and streamed JK-Fock F12 pullback."""

from __future__ import annotations

import ctypes
import gc
import math
import os
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from generativeqc_compiler.tensor import Execution, Program

    from ._f12_focal_increment import FocalF12Increment, FocalF12Sources
    from ._f12_focal_integral_sink import AuxiliaryTile
    from ._f12_focal_one_electron import FocalOneElectron
    from ._f12_focal_reference import FocalReference
    from ._f12_focal_tplus_sources import SpinOccupied
    from .experimental.f12_focal import FocalRequest

# Stream dense [Q, ext, ext] AO panels whenever a single panel reaches 512 MiB
# or the 5-operator F12 panel set reaches 1.5 GiB (or Cartesian count > 128M).
SINGLE_PANEL_STREAM_BYTES = 512 << 20
F12_TOTAL_PANEL_STREAM_BYTES = 1536 << 20
AO_CART_STREAM_THRESHOLD = 128_000_000
# Largest auxiliary row tile of a streamed panel whose phase cannot hold whole
# panels: about 15 tiles per [Q, ext, ext] operator at ha-D and 30 at ha-T on
# the Br/I molecules. A host memory ceiling may plan smaller tiles.
PANEL_ROW_TILE_BYTES = 1 << 30
# Validation only: =1 reads every streamed panel that the direct kernels can
# tile in row tiles, even where whole panels fit.
PANEL_TILES_ENV = "GENERATIVEQC_F12_PANEL_TILES"

STRICT_GPU_ONLY_ENV = "GENERATIVEQC_F12_STRICT_GPU_ONLY"

_LIBC_MALLOC_TRIM: Callable[[int], int] | None | bool = False
_ACTIVE_RAM_TRACES: ContextVar[tuple[list[dict[str, float | str]], ...]] = ContextVar(
    "_ACTIVE_RAM_TRACES", default=()
)
_ACTIVE_HYBRID_TRACES: ContextVar[tuple[list[dict[str, object]], ...]] = ContextVar(
    "_ACTIVE_HYBRID_TRACES", default=()
)
_ACTIVE_PANEL_PLANS: ContextVar[tuple[list[dict[str, object]], ...]] = ContextVar(
    "_ACTIVE_PANEL_PLANS", default=()
)


def _resolve_malloc_trim() -> Callable[[int], int] | None:
    global _LIBC_MALLOC_TRIM
    if _LIBC_MALLOC_TRIM is not False:
        return _LIBC_MALLOC_TRIM  # type: ignore[return-value]
    fn: Callable[[int], int] | None = None
    try:
        libc = ctypes.CDLL("libc.so.6")
        raw = getattr(libc, "malloc_trim", None)
        if raw is not None:
            raw.argtypes = [ctypes.c_size_t]
            raw.restype = ctypes.c_int
            fn = raw
    except OSError:
        fn = None
    _LIBC_MALLOC_TRIM = fn
    return fn


def host_memory_mib() -> dict[str, float]:
    """Read Linux process VmRSS and VmHWM in MiB from /proc/self/status."""
    rss_mib = 0.0
    hwm_mib = 0.0
    try:
        text = Path("/proc/self/status").read_text(encoding="utf-8")
        for line in text.splitlines():
            if line.startswith("VmRSS:"):
                rss_mib = float(line.split()[1]) / 1024.0
            elif line.startswith("VmHWM:"):
                hwm_mib = float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return {"vm_rss_mib": rss_mib, "vm_hwm_mib": hwm_mib}


def release_host_memory() -> bool:
    """Collect Python cycles and trim retained glibc heap arenas back to the OS."""
    gc.collect()
    trim = _resolve_malloc_trim()
    if trim is None:
        return False
    try:
        return bool(trim(0))
    except Exception:
        return False


def should_stream_panel(
    *,
    allow_streaming: bool,
    ordinary: bool,
    coulomb_only: bool,
    n_ext: int,
    n_aux: int,
    ao_cart_total: int,
    env_stream: str | None = None,
) -> bool:
    """Decide whether a 3-center F12/JK fitting panel must stream on demand."""
    if not allow_streaming or ordinary:
        return False
    flag = os.environ.get("GENERATIVEQC_F12_STREAM_PANELS") if env_stream is None else env_stream
    if flag == "1":
        return True
    if flag == "0":
        return False
    single_panel_bytes = int(n_aux) * int(n_ext) * int(n_ext) * 8
    est_panel_bytes = (1 if coulomb_only else 5) * single_panel_bytes
    return (
        int(ao_cart_total) > AO_CART_STREAM_THRESHOLD
        or single_panel_bytes >= SINGLE_PANEL_STREAM_BYTES
        or est_panel_bytes >= F12_TOTAL_PANEL_STREAM_BYTES
    )


@dataclass(frozen=True)
class AuxiliaryRowStream:
    """Whole-shell auxiliary row tiles of a streamed AO panel and their adjoints.

    load(ao_name, tile) returns new writable AO operator rows [tile.rows, ext, ext]
    on every call, which consumers may overwrite; sink(ao_name, tile, bar_rows)
    consumes the same rows of that operator's AO adjoint. Tiles must cover the
    fitting rows in order. Consumers then never hold a full [Q, ext, ext] panel or
    adjoint; tile sizes bound their host transients.
    """

    tiles: tuple[AuxiliaryTile, ...]
    load: Callable[[str, AuxiliaryTile], np.ndarray]
    sink: Callable[[str, AuxiliaryTile, np.ndarray], None] | None = None

    def check(self, rows: int) -> None:
        stop = 0
        for tile in self.tiles:
            if tile.row_start != stop or tile.row_stop <= tile.row_start:
                raise ValueError("auxiliary row tiles must cover the fitting rows in order")
            stop = tile.row_stop
        if stop != rows:
            raise ValueError("auxiliary row tiles must cover the fitting rows in order")


def streamed_panel_rows(
    layout: Mapping[str, np.ndarray],
    library: Path,
    *,
    host_reference: bool,
    coulomb_only: bool,
    budget_mib: int,
    slater_normalization: str,
    sink: Callable[[str, AuxiliaryTile, np.ndarray], None] | None = None,
    max_bytes: int | None = None,
) -> AuxiliaryRowStream | None:
    """Row tiles of one streamed shell panel, or None when one tile or no direct kernel covers it.

    Tiles hold at most max_bytes, by default PANEL_ROW_TILE_BYTES.
    """
    from ._f12_focal_integrals import auxiliary_tiles, forward_single_ao_operator

    limit = PANEL_ROW_TILE_BYTES if max_bytes is None else max_bytes
    tiles = auxiliary_tiles(layout, limit, library, host_reference=host_reference)
    if len(tiles) < 2:
        return None

    def load(ao_name: str, tile: AuxiliaryTile) -> np.ndarray:
        return forward_single_ao_operator(
            layout,
            library,
            ao_name.removeprefix("ao_"),
            host_reference=host_reference,
            coulomb_only=coulomb_only,
            budget_mib=budget_mib,
            slater_normalization=slater_normalization,
            tile=tile,
        )

    return AuxiliaryRowStream(tiles, load, sink)


def _decimal(text: str) -> int | None:
    """A size_t decimal as std::from_chars reads it: ASCII digits only, below 2**64."""
    if not text.isascii() or not text.isdigit():
        return None
    value = int(text)
    return value if value < 1 << 64 else None


def _cgroup_mounts(proc: Path) -> dict[str, tuple[PurePosixPath, Path]]:
    """Mount root and mount point of the unified and the v1 memory cgroup hierarchies."""
    mounts: dict[str, tuple[PurePosixPath, Path]] = {}
    try:
        text = (proc / "self/mountinfo").read_text(encoding="utf-8")
    except (OSError, ValueError):
        return mounts
    for line in text.splitlines():
        left, separator, right = line.partition(" - ")
        fields, source = left.split(), right.split()
        if not separator or len(fields) < 5 or len(source) < 3:
            continue
        root, point = (
            re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), field)
            for field in fields[3:5]
        )
        if source[0] == "cgroup2":
            mounts.setdefault("unified", (PurePosixPath(root), Path(point)))
        elif source[0] == "cgroup" and "memory" in source[2].split(","):
            mounts.setdefault("memory", (PurePosixPath(root), Path(point)))
    return mounts


def host_memory_headroom_bytes(
    proc: Path = Path("/proc"), cgroups: Path = Path("/sys/fs/cgroup")
) -> int | None:
    """Host RAM this process can still allocate, or None when it cannot be observed.

    MemAvailable within the remaining limit of every visible memory cgroup
    ancestor, so a job or container limit also binds its child processes. This is
    the observation of runtime/host_cache_budget.hpp before that header takes its
    cache share, which it reads as 0 when unobservable, except that
    /proc/self/mountinfo locates each hierarchy: a container whose cgroup mount
    root is its own cgroup observes that cgroup.
    """
    mounts = _cgroup_mounts(proc)
    try:
        available = None
        for line in (proc / "meminfo").read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if fields[:1] == ["MemAvailable:"]:
                kib = _decimal(fields[1]) if len(fields) == 3 and fields[2] == "kB" else None
                if kib is None or kib >= 1 << 54:
                    return None
                available = kib << 10
                break
        if available is None:
            return None
        found = False
        for line in (proc / "self/cgroup").read_text(encoding="utf-8").splitlines():
            first = line.find(":")
            last = line.find(":", first + 1)
            if first < 0 or last < 0:
                return None
            controllers = line[first + 1 : last]
            unified = line[:first] == "0" and not controllers
            if not unified and "memory" not in controllers.split(","):
                continue
            found = True
            relative = PurePosixPath(line[last + 1 :])
            if not relative.is_absolute() or ".." in relative.parts:
                return None
            mount = mounts.get("unified" if unified else "memory")
            if mount is None:
                root = Path(os.path.normpath(cgroups if unified else cgroups / "memory"))
                inner = relative.parts[1:]
            else:
                if not relative.is_relative_to(mount[0]):
                    return None
                root = Path(os.path.normpath(mount[1]))
                inner = relative.relative_to(mount[0]).parts
            directory = Path(os.path.normpath(root.joinpath(*inner)))
            if not directory.is_dir():
                return None
            limit_name, usage_name = (
                ("memory.max", "memory.current")
                if unified
                else ("memory.limit_in_bytes", "memory.usage_in_bytes")
            )
            while True:
                if (directory / limit_name).exists():
                    limit_text = (directory / limit_name).read_text(encoding="utf-8").split()
                    if not limit_text:
                        return None
                    if limit_text[0] != "max":
                        usage_text = (directory / usage_name).read_text(encoding="utf-8").split()
                        limit = _decimal(limit_text[0])
                        used = _decimal(usage_text[0]) if usage_text else None
                        if limit is None or used is None:
                            return None
                        available = min(available, max(0, limit - used))
                if directory == root or directory == directory.parent:
                    break
                directory = directory.parent
        return available if found else None
    except (OSError, ValueError):
        return None


def _resident_bytes(proc: Path = Path("/proc")) -> int | None:
    """VmRSS of this process, or None when it cannot be read."""
    try:
        for line in (proc / "self/status").read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if fields[:1] == ["VmRSS:"] and len(fields) == 3 and fields[2] == "kB":
                kib = _decimal(fields[1])
                return None if kib is None else kib << 10
    except (OSError, ValueError):
        pass
    return None


class HostMemoryCapacityError(MemoryError):
    """A streamed F12 phase cannot keep its host memory growth below host_budget_mib.

    need_bytes is the estimated growth of the phase with its narrowest schedule:
    the widest fitting shell per row tile, or whole panels when the direct kernels
    cannot read them in row tiles. Phases use at most 4/5 of the ceiling above the
    resident set; resident_bytes is None when that set cannot be read.
    """

    def __init__(
        self, phase: str, need_bytes: int, host_budget_mib: int, resident_bytes: int | None
    ) -> None:
        super().__init__(phase, need_bytes, host_budget_mib, resident_bytes)
        self.phase = phase
        self.need_bytes = need_bytes
        self.host_budget_mib = host_budget_mib
        self.resident_bytes = resident_bytes

    def __str__(self) -> str:
        need = -(-5 * self.need_bytes // 4) >> 20
        if self.resident_bytes is None:
            state = "the resident set of this process cannot be read"
        else:
            state = f"{self.resident_bytes >> 20} MiB is already resident"
        return (
            f"the streamed {self.phase} phase needs {need} MiB of host memory with its "
            f"narrowest schedule, but host_budget_mib is {self.host_budget_mib} and {state}"
        )


@dataclass(frozen=True)
class PanelPhaseFootprint:
    """Upper estimates of the host bytes one streamed phase adds, by panel schedule.

    whole has one whole [Q, ext, ext] panel live at a time. Row tiles of at most
    t bytes add fixed + tile_copies * max(t, min_tile), where min_tile holds the
    rows of the widest fitting shell; min_tile is None when the direct kernels
    cannot read the panels in row tiles.
    """

    whole: int
    fixed: int
    min_tile: int | None
    tile_copies: int = 2

    def tiled(self, tile_bytes: int) -> int:
        if self.min_tile is None:
            raise ValueError("these panels cannot be read in row tiles")
        return self.fixed + self.tile_copies * max(tile_bytes, self.min_tile)

    @property
    def narrowest(self) -> int:
        """Growth with the narrowest schedule the panels allow."""
        return self.whole if self.min_tile is None else min(self.whole, self.tiled(self.min_tile))


def _occupied_rows(occupied: Sequence[int]) -> tuple[int, int]:
    """Occupied rows of the pair data and of their cotangents: n and 2n for RHF, na + nb for UHF."""
    if len(occupied) == 1:
        return int(occupied[0]), 2 * int(occupied[0])
    total = sum(int(n) for n in occupied)
    return total, total


def streamed_pair_footprint(
    *, ext: int, q_f12: int, q_jk: int, obs: int, occupied: Sequence[int], widest_rows: int
) -> PanelPhaseFootprint:
    """Host growth of the streamed pair phase, whose widest fitting shell has widest_rows rows.

    Beside one whole [Q, ext, ext] panel or two row tiles, the phase holds the
    [Q_f12, occ, ext] half transforms and cotangents of the F12 operators, the
    [Q_jk, occ, ext] JK factors and the [Q, obs, obs] blocks. On the closed-shell
    Br/I molecules at ha-D and ha-T the whole estimate exceeds the measured growth
    by 4-6%, and the estimate with 1 GiB tiles by 23-36%.
    """
    data, bar = _occupied_rows(occupied)
    fixed = 8 * ext * (q_f12 * (7 * data + 8 * bar) + 3 * q_jk * data)
    fixed += 10 * (q_f12 + q_jk) * obs * obs
    return PanelPhaseFootprint(
        whole=8 * max(q_f12, q_jk) * ext * ext + fixed,
        fixed=fixed,
        min_tile=8 * widest_rows * ext * ext,
    )


def streamed_singles_footprint(
    *, ext: int, q_jk: int, obs: int, occupied: Sequence[int], widest_rows: int
) -> PanelPhaseFootprint:
    """Host growth of CABS singles with the streamed JK panel.

    With the whole panel the native pullback returns the panel's weight beside the
    panel, with the [Q_jk, occ, ext] half transforms, their cotangents and two
    [Q_jk, obs, obs] blocks. Row tiles keep each spin's half transforms, fitted
    factors and two cotangents beside the blocks. On the closed-shell Br/I
    molecules the whole estimate exceeds the measured growth by 16-19%, and the
    estimate with 1 GiB tiles by 51-52% at ha-D.
    """
    data, bar = _occupied_rows(occupied)
    blocks = 16 * q_jk * obs * obs
    return PanelPhaseFootprint(
        whole=16 * q_jk * ext * ext + 32 * ext * q_jk * bar + blocks,
        fixed=32 * ext * q_jk * data + blocks,
        min_tile=8 * widest_rows * ext * ext,
    )


def plan_panel_rows(
    phase: str,
    footprint: PanelPhaseFootprint,
    *,
    host_budget_mib: int | None = None,
    proc: Path = Path("/proc"),
    cgroups: Path = Path("/sys/fs/cgroup"),
) -> int | None:
    """Row tile limit in bytes for the streamed panels of one phase, or None to keep them whole.

    A phase may grow by 4/5 of the live host headroom and, with host_budget_mib,
    of that ceiling above the resident set of this process. It keeps whole panels
    when they fit; otherwise its tiles hold at most PANEL_ROW_TILE_BYTES and no
    more than the tiled footprint allows. HostMemoryCapacityError rejects the
    phase before its work when the narrowest schedule exceeds the ceiling or the
    resident set cannot be read. The headroom only shapes the schedule: a phase
    it cannot hold runs its narrowest tiles. Without either observation tiles
    hold PANEL_ROW_TILE_BYTES. GENERATIVEQC_F12_PANEL_TILES=1 tiles every phase
    whose panels allow it.
    """
    headroom = host_memory_headroom_bytes(proc, cgroups)
    resident = _resident_bytes(proc)
    ceiling = None
    if host_budget_mib is not None:
        if resident is None:
            raise HostMemoryCapacityError(phase, footprint.narrowest, host_budget_mib, None)
        ceiling = (host_budget_mib << 20) - resident
    bounds = [bound for bound in (headroom, ceiling) if bound is not None]
    allowed = min(bounds) if bounds else None
    forced = os.environ.get(PANEL_TILES_ENV) == "1"
    tile = None
    need = footprint.whole
    if footprint.min_tile is not None and (
        forced or allowed is None or 5 * footprint.whole > 4 * allowed
    ):
        tile = PANEL_ROW_TILE_BYTES
        if allowed is not None:
            spare = 4 * allowed // 5 - footprint.fixed
            tile = max(1, min(tile, spare // footprint.tile_copies))
        need = footprint.tiled(tile)
    if ceiling is not None and 5 * need > 4 * ceiling:
        raise HostMemoryCapacityError(phase, need, host_budget_mib, resident)
    plan: dict[str, object] = {
        "phase": phase,
        "schedule": "whole" if tile is None else "tiled",
        "tile_bytes": tile,
        "need_bytes": need,
        "whole_bytes": footprint.whole,
        "fixed_bytes": footprint.fixed,
        "min_tile_bytes": footprint.min_tile,
        "headroom_bytes": headroom,
        "resident_bytes": resident,
        "host_budget_mib": host_budget_mib,
        "forced_tiles": forced,
    }
    for bucket in _ACTIVE_PANEL_PLANS.get():
        bucket.append(plan)
    record_ram_phase(f"{phase}_panels_{plan['schedule']}")
    return tile


def admit_panel_phases(
    footprints: Mapping[str, PanelPhaseFootprint],
    host_budget_mib: int,
    *,
    proc: Path = Path("/proc"),
) -> None:
    """Reject a host ceiling that the narrowest schedule of a streamed phase already exceeds.

    Callers check before the work that precedes these phases, against the resident
    set at the call; each phase plans its schedule again when it starts.
    """
    if not footprints:
        return
    release_host_memory()
    resident = _resident_bytes(proc)
    for phase, footprint in footprints.items():
        need = footprint.narrowest
        if resident is None or 5 * need > 4 * ((host_budget_mib << 20) - resident):
            raise HostMemoryCapacityError(phase, need, host_budget_mib, resident)


@contextmanager
def capture_panel_plans() -> Iterator[list[dict[str, object]]]:
    """Capture the schedule each streamed phase plans, with its estimates and observations."""
    records: list[dict[str, object]] = []
    _ACTIVE_PANEL_PLANS.set((*_ACTIVE_PANEL_PLANS.get(), records))
    try:
        yield records
    finally:
        cur = _ACTIVE_PANEL_PLANS.get()
        _ACTIVE_PANEL_PLANS.set(tuple(bucket for bucket in cur if bucket is not records))


def strict_gpu_only_enabled() -> bool:
    """Return True when GENERATIVEQC_F12_STRICT_GPU_ONLY=1 forbids host-assisted GPU stages."""
    return os.environ.get(STRICT_GPU_ONLY_ENV, "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


@contextmanager
def capture_ram_trace() -> Iterator[list[dict[str, float | str]]]:
    """Capture per-phase host VmRSS/VmHWM checkpoints emitted by F12 routines.

    Uses a ContextVar so concurrent threads/tasks and interleaved exits never
    corrupt another trace's bucket.
    """
    records: list[dict[str, float | str]] = []
    _ACTIVE_RAM_TRACES.set((*_ACTIVE_RAM_TRACES.get(), records))
    try:
        yield records
    finally:
        cur = _ACTIVE_RAM_TRACES.get()
        _ACTIVE_RAM_TRACES.set(tuple(bucket for bucket in cur if bucket is not records))


@contextmanager
def capture_hybrid_phases() -> Iterator[list[dict[str, object]]]:
    """Capture structured hybrid/host-assisted phase disclosures emitted by F12 routines."""
    records: list[dict[str, object]] = []
    _ACTIVE_HYBRID_TRACES.set((*_ACTIVE_HYBRID_TRACES.get(), records))
    try:
        yield records
    finally:
        cur = _ACTIVE_HYBRID_TRACES.get()
        _ACTIVE_HYBRID_TRACES.set(tuple(bucket for bucket in cur if bucket is not records))


def disclose_host_assisted_stage(
    stage: str,
    *,
    requested_backend: str,
    detail: str,
    scientific_contraction: bool = True,
) -> None:
    """Record a host-assisted scientific stage and enforce GENERATIVEQC_F12_STRICT_GPU_ONLY=1."""
    entry: dict[str, object] = {
        "stage": stage,
        "requested_backend": requested_backend,
        "execution_mode": "hybrid_host_assisted"
        if requested_backend == "cuda"
        else "host",
        "scientific_contraction": bool(scientific_contraction),
        "detail": detail,
    }
    for bucket in _ACTIVE_HYBRID_TRACES.get():
        bucket.append(entry)
    if (
        requested_backend == "cuda"
        and scientific_contraction
        and strict_gpu_only_enabled()
    ):
        raise NotImplementedError(
            f"{STRICT_GPU_ONLY_ENV}=1 forbids host-contracted scientific stage "
            f"{stage!r} on backend='cuda': {detail}"
        )


def record_ram_phase(phase: str) -> None:
    """Record a host VmRSS/VmHWM checkpoint when tracing is enabled."""
    active = _ACTIVE_RAM_TRACES.get()
    print_trace = os.environ.get("GENERATIVEQC_F12_RAM_TRACE") == "1"
    if not active and not print_trace:
        return
    mem = host_memory_mib()
    entry: dict[str, float | str] = {
        "phase": phase,
        "vm_rss_mib": mem["vm_rss_mib"],
        "vm_hwm_mib": mem["vm_hwm_mib"],
    }
    for bucket in active:
        bucket.append(entry)
    if print_trace:
        print(
            f"[f12-ram] {phase}: VmRSS={mem['vm_rss_mib']:.1f} MiB "
            f"({mem['vm_rss_mib'] / 1024.0:.2f} GiB), "
            f"VmHWM={mem['vm_hwm_mib']:.1f} MiB ({mem['vm_hwm_mib'] / 1024.0:.2f} GiB)",
            flush=True,
        )


def _congruence_program(nao: int, ext: int) -> Program:
    from generativeqc_compiler.tensor import Index, IndexSpace, Program, TensorSpec, einsum, input_tensor

    ao_sp = IndexSpace("ao", "orbital", nao)
    mo_sp = IndexSpace("mo", "orbital", ext)
    m, n = Index("m", ao_sp), Index("n", ao_sp)
    p, q = Index("p", mo_sp), Index("q", mo_sp)
    mat = input_tensor("mat", TensorSpec((m, n), role="input", differentiable=True))
    coeff = input_tensor("coefficients", TensorSpec((m, p), role="input", differentiable=True))
    half = einsum("mn,nq->mq", mat, coeff)
    out = einsum("mp,mq->pq", coeff, half)
    return Program({"out": out})


def _j_ao_program(tile_len: int, nao: int) -> Program:
    from generativeqc_compiler.tensor import Index, IndexSpace, Program, TensorSpec, einsum, input_tensor

    a_sp = IndexSpace("aux", "auxiliary", tile_len)
    ao_sp = IndexSpace("ao", "orbital", nao)
    a = Index("a", a_sp)
    m, n = Index("m", ao_sp), Index("n", ao_sp)
    charge = input_tensor("charge", TensorSpec((a,), role="input"))
    ao = input_tensor("ao", TensorSpec((a, m, n), role="input"))
    return Program({"j_ao": einsum("a,amn->mn", charge, ao)})


def _bar_charge_program(tile_len: int, nao: int) -> Program:
    from generativeqc_compiler.tensor import Index, IndexSpace, Program, TensorSpec, einsum, input_tensor

    a_sp = IndexSpace("aux", "auxiliary", tile_len)
    ao_sp = IndexSpace("ao", "orbital", nao)
    a = Index("a", a_sp)
    m, n = Index("m", ao_sp), Index("n", ao_sp)
    ao = input_tensor("ao", TensorSpec((a, m, n), role="input"))
    m_j = input_tensor("m_j", TensorSpec((m, n), role="input"))
    return Program({"bar_charge": einsum("amn,mn->a", ao, m_j)})


def _exchange_forward_program(tile_len: int, occ: int, ext: int) -> Program:
    from generativeqc_compiler.tensor import Index, IndexSpace, Program, TensorSpec, einsum, input_tensor

    a_sp = IndexSpace("aux", "auxiliary", tile_len)
    o_sp = IndexSpace("occ", "occupied", occ)
    e_sp = IndexSpace("ext", "orbital", ext)
    a = Index("a", a_sp)
    i = Index("i", o_sp)
    p, q = Index("p", e_sp), Index("q", e_sp)
    fit = input_tensor("fit", TensorSpec((a, i, p), role="input"))
    raw = input_tensor("raw", TensorSpec((a, i, q), role="input"))
    return Program({"exchange": einsum("aip,aiq->pq", fit, raw)})


def _exchange_pullback_program(tile_len: int, occ: int, ext: int) -> Program:
    from generativeqc_compiler.tensor import Index, IndexSpace, Program, TensorSpec, einsum, input_tensor

    a_sp = IndexSpace("aux", "auxiliary", tile_len)
    o_sp = IndexSpace("occ", "occupied", occ)
    e_sp = IndexSpace("ext", "orbital", ext)
    a = Index("a", a_sp)
    i = Index("i", o_sp)
    p, q = Index("p", e_sp), Index("q", e_sp)
    fit = input_tensor("fit", TensorSpec((a, i, p), role="input"))
    raw = input_tensor("raw", TensorSpec((a, i, q), role="input"))
    b_k = input_tensor("b_k", TensorSpec((p, q), role="input"))
    return Program(
        {
            "bar_fit": einsum("aiq,pq->aip", raw, b_k),
            "bar_raw": einsum("aip,pq->aiq", fit, b_k),
        }
    )


def streamed_f12_increment(
    request: FocalRequest,
    reference: FocalReference,
    one: FocalOneElectron,
    jk: FocalF12Sources,
    f12: FocalF12Sources,
    *,
    expected_cabs_rank: int | None = None,
    relative_cutoff: float = 1e-9,
    budget_mib: int = 1536,
    run: Callable | None = None,
    library: ctypes.CDLL | None = None,
    canonical_library: ctypes.CDLL | None = None,
    occupied_weights: SpinOccupied | None = None,
    ao_bar_sink: Callable[[str, np.ndarray], None] | None = None,
    extra_obs_fock_seeds: Mapping[str, np.ndarray] | None = None,
    extra_obs_cbar: np.ndarray | None = None,
    shell_library: Path | str | ctypes.CDLL | None = None,
    f12_rows: AuxiliaryRowStream | None = None,
    jk_rows: AuxiliaryRowStream | None = None,
) -> FocalF12Increment:
    """Memory-bounded F12 increment with factorized JK-Fock forward/reverse.

    Avoids materializing full [q_jk, ext, ext] MO Coulomb projections and full
    [q_jk, ext, ext] Fock-pullback cotangents by keeping only occupied-row
    [q_jk, occ, ext] factors plus 2D [nao, nao] Coulomb matrices between phases,
    and capturing the [q_jk, obs, obs] slice during JK forward so CPHF relaxation
    never reloads the full [q_jk, ext, ext] AO panel. With f12_rows, streamed F12
    operators are projected and pulled back one auxiliary tile at a time and their
    AO adjoints go to f12_rows.sink in place of ao_bar_sink. With jk_rows, the JK
    Fock phases read the streamed JK panel one auxiliary tile at a time, and the
    JK AO weight goes to jk_rows.sink tile by tile instead of jkfit_weights. A
    supplied [q_jk, obs, obs] slice gives the fitted density before the tiled JK
    forward, which then reads each tile once.
    """
    from functools import partial

    from generativeqc_compiler.mp2.f12_density_fitting import coulomb_fit_response
    from generativeqc_compiler.tensor import Program, execute, transpose_program

    from ._f12_ao_mo_native import (
        resolve_ao_mo_ops,
        run_ao_mo_bilin_fwd,
        run_ao_mo_bilin_rev,
        run_coulomb_fit_fwd,
        run_coulomb_fit_rev,
    )
    from ._f12_ext_fock_native import (
        ext_fock_raw_bar_rows,
        resolve_ext_fock_native,
        tiled_ext_fock_forward,
        tiled_ext_fock_reverse,
    )
    from ._f12_focal_frame import canonical_pair_frame
    from ._f12_focal_increment import FocalF12Increment, relaxed_f12_source_weights
    from ._f12_focal_tplus_sources import checked_occupied_weights
    from ._f12_focal_reference import partition_focal_reference
    from ._f12_frozen_core import resolve_frozen_occupied
    from ._f12_mp2_pair_native import (
        bind_mp2_f12_pair_response,
        run_mp2_f12_pair_response_native,
    )
    from ._f12_spin_ao import (
        _orbital_sources,
        project_ao_operator_pullback_tiled,
        project_ao_operator_tiled,
    )
    from ._f12_spin_fock import _tile_groups, default_auxiliary_batch_size
    from ._f12_spin_pairs import (
        _F12_METRIC_OPS,
        _is_rhf_spatial_identity_pair_data,
        _shared_contiguous_operands,
        batch_execute,
        is_spin_symmetric_pair_data,
        occupied_pair_blocks,
        pair_operands,
        pullback_operator_residuals,
    )
    from .elements import checked_integer

    cuda = request.backend == "cuda"
    if (
        request.role != "mp2_f12_correlation"
        or request.root_id not in ("rhf", "uhf")
        or request.backend not in ("cuda", "cpu_reference")
        or (cuda and run is None)
    ):
        raise ValueError(
            "selected F12 requires a canonical RHF or UHF pair request with its backend runner"
        )
    budget = checked_integer(
        budget_mib, "F12 increment budget in MiB", low=1, high=(2**63 - 1) >> 20
    )
    executor = run if run is not None else partial(execute, max_bytes=budget << 20)

    def checked(g: Program, inputs: Mapping[str, np.ndarray]) -> Execution:
        out = executor(g, inputs)
        if out.backend != (
            "cuda-fp64-ordinary-stream" if cuda else "numpy-cpu-interpreter"
        ):
            raise RuntimeError(
                "F12 electronic graph differs from its requested backend"
            )
        return out

    if hasattr(executor, "batch"):

        @contextmanager
        def checked_batch(g: Program):
            with executor.batch(g) as exec_one:

                def wrapped(inputs: Mapping[str, np.ndarray]) -> Execution:
                    out = exec_one(inputs)
                    if out.backend != (
                        "cuda-fp64-ordinary-stream" if cuda else "numpy-cpu-interpreter"
                    ):
                        raise RuntimeError(
                            "F12 electronic graph differs from its requested backend"
                        )
                    return out

                yield wrapped

        checked.batch = checked_batch  # type: ignore[attr-defined]

    reference = partition_focal_reference(request, reference, budget_mib)
    space, ao, panel, proj = canonical_pair_frame(
        request,
        reference,
        one,
        jk,
        f12,
        expected_cabs_rank=expected_cabs_rank,
        relative_cutoff=relative_cutoff,
        library=library,
    )
    oa, ob, obs, ext, _ = space
    nao = len(one.overlap)
    qjk = len(jk.whitener)
    if f12_rows is not None:
        if f12_rows.sink is None or ao_bar_sink is not None or "__ao_loader__" not in ao:
            raise ValueError("F12 row tiles replace ao_bar_sink for a streamed F12 panel")
        f12_rows.check(len(f12.whitener))
    if jk_rows is not None:
        if jk_rows.sink is None or "__ao_loader__" not in panel:
            raise ValueError("JK row tiles stream a streamed JK panel into their sink")
        jk_rows.check(qjk)
    frozen = resolve_frozen_occupied(request, (oa, ob))
    fa, fb = frozen
    f12_weights_full = None
    active_weights: tuple[np.ndarray, np.ndarray] | None = None
    if occupied_weights is not None:
        wa_in, wb_in = occupied_weights
        wa_arr = np.asarray(wa_in, dtype=np.float64)
        wb_arr = np.asarray(wb_in, dtype=np.float64)
        if fa or fb:
            if len(wa_arr) == oa - fa and len(wb_arr) == ob - fb:
                f12_weights_full = (
                    np.concatenate((np.zeros(fa), wa_arr)),
                    np.concatenate((np.zeros(fb), wb_arr)),
                )
            else:
                f12_weights_full = (wa_arr, wb_arr)
        else:
            f12_weights_full = (wa_arr, wb_arr)
        checked_occupied_weights(f12_weights_full, (oa, ob))
        active_weights = (
            np.ascontiguousarray(f12_weights_full[0][fa:], dtype=np.float64),
            np.ascontiguousarray(f12_weights_full[1][fb:], dtype=np.float64),
        )

    resolved_shell_lib = shell_library
    if resolved_shell_lib is None:
        for container in (ao, panel):
            loader = container.get("__ao_loader__") if isinstance(container, Mapping) else None
            owner_lib = getattr(getattr(loader, "__self__", None), "library", None)
            if owner_lib is not None:
                resolved_shell_lib = owner_lib
                break
    aomo_ops = resolve_ao_mo_ops(
        checked, ao, shell_library=resolved_shell_lib, host_reference=not cuda
    )
    ext_fock_ops = resolve_ext_fock_native(
        cuda=cuda,
        library=library,
        native_library=resolved_shell_lib,
        host_reference=not cuda,
    )
    pair_resp_fn = bind_mp2_f12_pair_response(
        host_reference=not cuda,
        shell_library=resolved_shell_lib,
    )

    # --- Phase 1: Factorized JKFit extended-DF-Fock forward ---
    # Retains only occupied-row [qjk, occ, ext/nao] factors + 2D [nao, nao] matrices,
    # never storing [qjk, ext, ext] MO tensors.
    c_alpha = np.ascontiguousarray(ao["coefficients_alpha"])
    c_beta = np.ascontiguousarray(ao["coefficients_beta"])
    same_spin = oa == ob and np.array_equal(c_alpha, c_beta)
    occupied = {"alpha": oa, "beta": ob}
    coeffs_by_spin = {"alpha": c_alpha, "beta": c_beta}
    jk_whitener = np.ascontiguousarray(panel["metric_whitener"])
    jk_streaming = "__ao_loader__" in panel

    hcore_ao = np.ascontiguousarray(ao["hcore_ao"])
    fock: dict[str, np.ndarray] = {}
    used_ext_fock_aot = ext_fock_ops is not None and aomo_ops is not None
    jk_tiled = jk_rows is not None and used_ext_fock_aot
    ao_coul_jk = None
    if not jk_tiled:
        ao_coul_jk = (
            panel["__ao_loader__"]("ao_coulomb") if jk_streaming else panel["ao_coulomb"]
        )
        if jk_streaming and "__obs_coulomb__" not in panel:
            panel["__obs_coulomb__"] = ao_coul_jk[:, :obs, :obs].copy()
    ext_tile_q = max(1, min(qjk, (32 << 20) // max(1, nao * nao * 8)))

    # Variables populated by either the AOT ext-fock branch or the TensorIR fallback.
    occ_a = occ_b = None
    R_a = R_b = D_a = D_b = None
    rho_val: np.ndarray | None = None
    primal_fock_a = primal_fock_b = primal_exch_a = primal_exch_b = None
    jk_occ_raw: dict[str, np.ndarray] = {}
    jk_fit: dict[str, np.ndarray] = {}
    charge = np.zeros(qjk, dtype=np.float64)
    j_ao = np.zeros((nao, nao), dtype=np.float64)
    ao_width = default_auxiliary_batch_size(qjk, nao)
    cong_fwd = None

    if used_ext_fock_aot:
        assert ext_fock_ops is not None and aomo_ops is not None
        same_occ_frame = (
            oa == ob and oa > 0 and np.array_equal(c_alpha[:, :oa], c_beta[:, :ob])
        )
        occ_a = np.ascontiguousarray(c_alpha[:, :oa], dtype=np.float64) if oa > 0 else None
        occ_b = (
            occ_a
            if same_occ_frame
            else (np.ascontiguousarray(c_beta[:, :ob], dtype=np.float64) if ob > 0 else None)
        )
        if jk_tiled:
            assert jk_rows is not None
            obs_block = panel.get("__obs_coulomb__")
            obs_rows = None if obs_block is not None else np.empty((qjk, obs, obs))

            def _keep_obs_rows(tile: AuxiliaryTile, raw: np.ndarray) -> None:
                assert obs_rows is not None
                obs_rows[tile.rows] = raw[:, :obs, :obs]

            jk_factors = tiled_ext_fock_forward(
                ext_fock_ops,
                jk_rows.tiles,
                partial(jk_rows.load, "ao_coulomb"),
                jk_whitener,
                nao,
                occ_a if oa > 0 else None,
                occ_b if ob > 0 else None,
                same_occ_frame=same_occ_frame,
                inspect=None if obs_rows is None else _keep_obs_rows,
                obs_block=obs_block,
            )
            del obs_block
            if obs_rows is not None:
                panel["__obs_coulomb__"] = obs_rows
            del obs_rows
            R_a, R_b, D_a, D_b = jk_factors.R_a, jk_factors.R_b, jk_factors.D_a, jk_factors.D_b
            K_a, K_b, rho_val, j_ao = jk_factors.K_a, jk_factors.K_b, jk_factors.rho, jk_factors.j
            del jk_factors
        else:
            assert ao_coul_jk is not None
            jk_contig_f64 = ao_coul_jk.flags.c_contiguous and ao_coul_jk.dtype == np.float64

            def _ext_half_fwd(occ_mat: np.ndarray) -> np.ndarray:
                assert ext_fock_ops is not None and ao_coul_jk is not None
                if jk_contig_f64:
                    return ext_fock_ops.half_fwd(ao_coul_jk, occ_mat)
                out = np.empty((qjk, occ_mat.shape[1], nao), dtype=np.float64)
                for q0 in range(0, qjk, ext_tile_q):
                    q1 = min(qjk, q0 + ext_tile_q)
                    out[q0:q1] = ext_fock_ops.half_fwd(ao_coul_jk[q0:q1], occ_mat)
                return out

            R_a = _ext_half_fwd(occ_a) if oa > 0 and occ_a is not None else None
            if ob == 0 or occ_b is None:
                R_b = None
            elif same_occ_frame:
                R_b = R_a
            else:
                R_b = _ext_half_fwd(occ_b)

            if oa == 0 and ob == 0:
                D_a = D_b = None
                K_a = np.zeros((nao, nao), dtype=np.float64)
                K_b = np.zeros((nao, nao), dtype=np.float64)
                rho_val = np.zeros(qjk, dtype=np.float64)
            else:
                D_a, D_b, K_a, K_b, rho_val = ext_fock_ops.fwd(
                    jk_whitener,
                    occ_a if oa > 0 else np.empty((nao, 0), dtype=np.float64),
                    occ_b if ob > 0 else np.empty((nao, 0), dtype=np.float64),
                    R_a,
                    R_b,
                    same_occ_frame=same_occ_frame,
                )
                if jk_contig_f64:
                    ext_fock_ops.j_fwd(ao_coul_jk, rho_val, j_ao)
                else:
                    for q0 in range(0, qjk, ext_tile_q):
                        q1 = min(qjk, q0 + ext_tile_q)
                        ext_fock_ops.j_fwd(ao_coul_jk[q0:q1], rho_val[q0:q1], j_ao)

        if jk_streaming:
            del ao_coul_jk
            release_host_memory()
        else:
            del ao_coul_jk

        g_ao = hcore_ao + j_ao
        primal_fock_a = np.ascontiguousarray(
            0.5 * ((g_ao - K_a) + (g_ao - K_a).T)
            if oa > 0
            else 0.5 * (g_ao + g_ao.T)
        )
        primal_exch_a = np.ascontiguousarray(
            0.5 * (K_a + K_a.T) if oa > 0 else np.zeros((nao, nao), dtype=np.float64)
        )
        if same_spin:
            primal_fock_b = primal_fock_a
            primal_exch_b = primal_exch_a
        else:
            primal_fock_b = np.ascontiguousarray(
                0.5 * ((g_ao - K_b) + (g_ao - K_b).T)
                if ob > 0
                else 0.5 * (g_ao + g_ao.T)
            )
            primal_exch_b = np.ascontiguousarray(
                0.5 * (K_b + K_b.T) if ob > 0 else np.zeros((nao, nao), dtype=np.float64)
            )
        fock["fock_alpha"] = run_ao_mo_bilin_fwd(aomo_ops, primal_fock_a, c_alpha, c_alpha)
        fock["exchange_alpha"] = run_ao_mo_bilin_fwd(aomo_ops, primal_exch_a, c_alpha, c_alpha)
        if same_spin:
            fock["fock_beta"] = fock["fock_alpha"]
            fock["exchange_beta"] = fock["exchange_alpha"]
        else:
            fock["fock_beta"] = run_ao_mo_bilin_fwd(aomo_ops, primal_fock_b, c_beta, c_beta)
            fock["exchange_beta"] = run_ao_mo_bilin_fwd(aomo_ops, primal_exch_b, c_beta, c_beta)
        del K_a, K_b, g_ao
    else:
        for spin, occ in occupied.items():
            if same_spin and spin == "beta":
                jk_occ_raw["beta"] = jk_occ_raw["alpha"]
                jk_fit["beta"] = jk_fit["alpha"]
                if occ:
                    charge *= 2.0
                continue
            if occ == 0:
                jk_occ_raw[spin] = np.empty((qjk, 0, ext), dtype=np.float64)
                jk_fit[spin] = np.empty((qjk, 0, ext), dtype=np.float64)
                continue
            occ_raw = project_ao_operator_tiled(
                nao, ext, occ, qjk, "raw_f12", "ao_f12", coeffs_by_spin[spin], ao_coul_jk, checked
            )
            jk_occ_raw[spin] = occ_raw
            if aomo_ops is not None:
                fit = run_coulomb_fit_fwd(
                    aomo_ops,
                    jk_whitener,
                    np.ascontiguousarray(occ_raw).reshape(qjk, occ * ext),
                ).reshape(qjk, occ, ext)
            else:
                solve = coulomb_fit_response(qjk, occ * ext)
                fit = checked(
                    Program({"fit": solve.outputs["fit"]}),
                    {
                        "metric_whitener": jk_whitener,
                        "three_center": np.ascontiguousarray(occ_raw).reshape(qjk, occ * ext),
                    },
                ).outputs["fit"].reshape(qjk, occ, ext)
            jk_fit[spin] = fit
            charge += np.einsum("aii->a", fit[:, :occ, :occ])

        for tile_len, slices in _tile_groups(qjk, ao_width):
            j_prog = _j_ao_program(tile_len, nao)
            with batch_execute(checked, j_prog) as exec_j:
                for rows in slices:
                    j_ao += exec_j(
                        {
                            "charge": np.ascontiguousarray(charge[rows]),
                            "ao": np.ascontiguousarray(ao_coul_jk[rows]),
                        }
                    ).outputs["j_ao"]

        if jk_streaming:
            del ao_coul_jk
            release_host_memory()
        else:
            del ao_coul_jk

        cong_fwd = _congruence_program(nao, ext) if aomo_ops is None else None
        for spin, occ in occupied.items():
            if same_spin and spin == "beta":
                fock["fock_beta"] = fock["fock_alpha"]
                fock["exchange_beta"] = fock["exchange_alpha"]
                continue
            c_s = coeffs_by_spin[spin]
            if aomo_ops is not None:
                h_s = run_ao_mo_bilin_fwd(aomo_ops, hcore_ao, c_s, c_s)
                j_s = run_ao_mo_bilin_fwd(aomo_ops, j_ao, c_s, c_s)
            else:
                assert cong_fwd is not None
                h_s = checked(cong_fwd, {"mat": hcore_ao, "coefficients": c_s}).outputs["out"]
                j_s = checked(cong_fwd, {"mat": j_ao, "coefficients": c_s}).outputs["out"]
            ex_s = np.zeros((ext, ext), dtype=np.float64)
            if occ:
                ex_width = default_auxiliary_batch_size(qjk, occ, ext)
                for tile_len, slices in _tile_groups(qjk, ex_width):
                    ex_prog = _exchange_forward_program(tile_len, occ, ext)
                    with batch_execute(checked, ex_prog) as exec_ex:
                        for rows in slices:
                            ex_s += exec_ex(
                                {
                                    "fit": np.ascontiguousarray(jk_fit[spin][rows]),
                                    "raw": np.ascontiguousarray(jk_occ_raw[spin][rows]),
                                }
                            ).outputs["exchange"]
            fock["exchange_" + spin] = ex_s
            fock["fock_" + spin] = h_s + j_s - ex_s
    record_ram_phase("after_jk_forward")

    # --- Phase 2: Streamed F12 pair projection ---
    data, _ = _orbital_sources(
        space,
        ao,
        checked,
        None,
        projected=None,
        role="pairs",
        occupied_coulomb=True,
        row_stream=f12_rows,
    )
    release_host_memory()
    record_ram_phase("after_f12_forward")

    # --- Phase 3: Pair energy + pullback without allocating [qjk, ext, ext] ---
    sources = {
        key.removeprefix("source/"): v
        for key, v in data.items()
        if key.startswith("source/")
    }
    spin_sym = is_spin_symmetric_pair_data(
        space, data, sources, fock, frozen, f12_weights_full
    )
    if pair_resp_fn is not None:
        use_rhf = _is_rhf_spatial_identity_pair_data(
            space, data, sources, fock, frozen, active_weights
        )
        f12_spin, _ord_spin, count, source_bars, raw_bars, fock_bars, _, _ = (
            run_mp2_f12_pair_response_native(
                pair_resp_fn,
                space=space,
                frozen_occupied=frozen,
                rhf_spatial=use_rhf,
                include_f12=True,
                include_ordinary=False,
                budget_bytes=budget << 20,
                data=data,
                sources=sources,
                fock=fock,
                occ_w_a=None if active_weights is None else active_weights[0],
                occ_w_b=None if active_weights is None else active_weights[1],
            )
        )
        f12_energy = math.fsum(f12_spin)
        if not math.isfinite(f12_energy):
            raise ValueError("Nonfinite unrestricted MP2-F12 energy")
        raw_bars.update({"source/" + k: v for k, v in source_bars.items()})
        del source_bars, sources
    else:
        disclose_host_assisted_stage(
            "streamed_f12_pair_residuals",
            requested_backend=request.backend,
            detail="NumPy host matrix-multiply pair residuals and pullback in streamed_f12_increment fallback",
        )
        source_bars = {k: np.zeros_like(v) for k, v in sources.items()}
        raw_bars = {
            k: np.zeros_like(v)
            for k, v in data.items()
            if k == "cross_overlap" or k.startswith(("raw/", "metric/"))
        }
        fock_bars = {k: np.zeros_like(v) for k, v in fock.items()}
        blocks = occupied_pair_blocks(
            space, frozen_occupied=frozen, prefactored_metric=True
        )
        residuals: dict[str, np.ndarray] = {}
        for op, _ in _F12_METRIC_OPS:
            metric = data["metric/" + op]
            qf_m = metric.shape[0]
            for spin in ("alpha", "beta"):
                raw_key = "raw/" + op + "/" + spin
                fit_key = "fit_" + spin
                if raw_key in data and fit_key in sources:
                    if spin_sym and spin == "beta" and ("res/" + op + "/alpha") in residuals:
                        residuals["res/" + op + "/beta"] = residuals["res/" + op + "/alpha"]
                        continue
                    raw = data[raw_key]
                    fit = sources[fit_key]
                    residuals["res/" + op + "/" + spin] = raw - (
                        metric @ fit.reshape(qf_m, -1)
                    ).reshape(fit.shape)
        res_bars = {k: np.zeros_like(v) for k, v in residuals.items()}

        f12_terms: list[float] = []
        count = 0
        selected = ("pair_energy",)
        for sl, sr, nl, nr, graph, pairs in blocks:
            if spin_sym and sl == "beta" and sr == "beta":
                continue
            primal_graph = Program({name: graph.outputs[name] for name in selected})
            rev = transpose_program(
                primal_graph, selected, max_elements=max(1_000_000, ext * ext)
            ).program
            kernel = Program({**rev.outputs, **primal_graph.outputs})
            shared = _shared_contiguous_operands(data, fock, sl, sr, include_metrics=False)
            mirror_bb = spin_sym and sl == "alpha" and sr == "alpha"
            mirror_ab_block = spin_sym and sl == "alpha" and sr == "beta"
            with batch_execute(checked, kernel) as exec_one:
                for i, j in pairs:
                    if mirror_ab_block and i > j:
                        continue
                    mirror_ab = mirror_ab_block and i < j
                    primal = pair_operands(
                        data, sources, fock, sl, sr, nl, nr, ext, i, j, residuals=residuals
                    )
                    feeds = dict(shared)
                    for k, v in primal.items():
                        if k not in shared:
                            feeds[k] = np.ascontiguousarray(v)
                    weight = (
                        1.0
                        if f12_weights_full is None
                        else (
                            f12_weights_full[sl == "beta"][i]
                            + f12_weights_full[sr == "beta"][j]
                        )
                        * 0.5
                    )
                    feeds["bar_pair_energy"] = np.array(weight)
                    result = exec_one(feeds).outputs
                    doubled = mirror_bb or mirror_ab
                    count += 2 if doubled else 1
                    val = float(result["pair_energy"]) * weight
                    f12_terms.append(val)
                    if doubled:
                        f12_terms.append(val)

                    buffers = pair_operands(
                        raw_bars, source_bars, fock_bars, sl, sr, nl, nr, ext, i, j,
                        residuals=res_bars,
                    )
                    for key in rev.outputs:
                        buffers[key.removeprefix("bar_")] += result[key]
                    if mirror_bb:
                        bb_buffers = pair_operands(
                            raw_bars, source_bars, fock_bars, "beta", "beta", nl, nr, ext, i, j,
                            residuals=res_bars,
                        )
                        for key in rev.outputs:
                            bb_buffers[key.removeprefix("bar_")] += result[key]
                    elif mirror_ab:
                        if "bar_fock_alpha" in result:
                            fock_bars["fock_beta"] += result["bar_fock_alpha"]
                        if "bar_fock_beta" in result:
                            fock_bars["fock_alpha"] += result["bar_fock_beta"]
                        if "bar_exchange_alpha" in result:
                            fock_bars["exchange_beta"] += result["bar_exchange_alpha"]
                        if "bar_exchange_beta" in result:
                            fock_bars["exchange_alpha"] += result["bar_exchange_beta"]
                        if "bar_cross_overlap" in result:
                            raw_bars["cross_overlap"] += result["bar_cross_overlap"].T
                        if "bar_fit_i_alpha" in result:
                            source_bars["fit_beta"][:, i] += result["bar_fit_i_alpha"]
                        if "bar_fit_j_beta" in result:
                            source_bars["fit_alpha"][:, j] += result["bar_fit_j_beta"]
                        if "bar_raw_coulomb_j_beta" in result:
                            source_bars["raw_coulomb_alpha"][:, j] += result["bar_raw_coulomb_j_beta"]
                        for op, _ in _F12_METRIC_OPS:
                            rk = "bar_raw_" + op + "_i_alpha"
                            if rk in result:
                                raw_bars["raw/" + op + "/beta"][:, i] += result[rk]
                            sk = "bar_res_" + op + "_j_beta"
                            if sk in result:
                                res_bars["res/" + op + "/alpha"][:, j] += result[sk]

        f12_energy = math.fsum(f12_terms)
        if not math.isfinite(f12_energy):
            raise ValueError("Nonfinite unrestricted MP2-F12 energy")
        pullback_operator_residuals(data, sources, res_bars, raw_bars, source_bars)
        del residuals, res_bars
        raw_bars.update({"source/" + k: v for k, v in source_bars.items()})
        del source_bars, sources

    # On exact spin-symmetric RHF, remove sub-1e-13 rounding asymmetry between alpha
    # and beta cotangents so _orbital_sources reverse shares alpha/beta cleanly.
    if spin_sym:
        for base in ("source/raw_coulomb_", "source/fit_"):
            ka, kb = base + "alpha", base + "beta"
            if ka in raw_bars and kb in raw_bars and np.allclose(raw_bars[ka], raw_bars[kb], rtol=1e-12, atol=1e-13):
                avg = 0.5 * (raw_bars[ka] + raw_bars[kb])
                raw_bars[ka] = avg
                raw_bars[kb] = avg
        for op, _ in _F12_METRIC_OPS:
            ka, kb = f"raw/{op}/alpha", f"raw/{op}/beta"
            if ka in raw_bars and kb in raw_bars and np.allclose(raw_bars[ka], raw_bars[kb], rtol=1e-12, atol=1e-13):
                avg = 0.5 * (raw_bars[ka] + raw_bars[kb])
                raw_bars[ka] = avg
                raw_bars[kb] = avg

    release_host_memory()
    record_ram_phase("after_pair_loop")

    # --- Phase 4: Streamed F12 reverse directly into ao_bar_sink ---
    # Run the operator loop explicitly so each operator's ao_mat is freed and trimmed
    # before allocating bar_ao_mat, and bar_ao_mat is freed with zero residual alias
    # before loading the next operator (eliminating 2x [Q, ext, ext] coexistence).
    from generativeqc_compiler.mp2.f12_unrestricted import unrestricted_cross_frame_overlap

    from ._f12_spin_ao import _OPERATORS

    qf = len(f12.whitener)
    f12_whitener = np.ascontiguousarray(ao["metric_whitener"])
    f12_loader = ao.get("__ao_loader__")
    bars: dict[str, np.ndarray] = {
        "overlap_ao": np.zeros_like(ao["overlap_ao"]),
        "hcore_ao": np.zeros_like(ao["hcore_ao"]),
        "coefficients_alpha": np.zeros_like(c_alpha),
        "coefficients_beta": np.zeros_like(c_beta),
        "metric/coulomb": np.zeros_like(ao["metric/coulomb"]),
    }
    for op in ("geminal", "squared_geminal", "geminal_coulomb", "double_commutator"):
        mkey = "metric/" + op
        bars[mkey] = np.array(raw_bars[mkey], dtype=np.float64, copy=True)

    bar_cross_val = raw_bars.pop("cross_overlap")
    if aomo_ops is not None:
        run_ao_mo_bilin_rev(
            aomo_ops,
            ao["overlap_ao"],
            c_alpha,
            c_beta,
            bar_cross_val,
            bar_a=bars["overlap_ao"],
            bar_c_left=bars["coefficients_alpha"],
            bar_c_right=bars["coefficients_beta"],
        )
    else:
        cross_prog = unrestricted_cross_frame_overlap(nao, ext)
        cross_rev = transpose_program(cross_prog, ("cross_overlap",)).program
        cross_out = checked(
            cross_rev,
            {
                "overlap_ao": ao["overlap_ao"],
                "coefficients_alpha": c_alpha,
                "coefficients_beta": c_beta,
                "bar_cross_overlap": bar_cross_val,
            },
        ).outputs
        for name, value in cross_out.items():
            bars[name.removeprefix("bar_")] += value
        del cross_out
    del bar_cross_val

    for op in ("coulomb", "geminal", "squared_geminal", "geminal_coulomb", "double_commutator"):
        field = _OPERATORS[op]
        ao_name = "ao_" + field.removeprefix("raw_")
        use_occ_coul = op == "coulomb"
        graph_field = "raw_f12" if use_occ_coul else field
        graph_ao_name = "ao_f12" if use_occ_coul else ao_name

        def _f12_op_key(spin_name: str, _op: str = op, _field: str = field) -> str:
            return (
                "source/" + _field + "_" + spin_name
                if _op == "coulomb"
                else "raw/" + _op + "/" + spin_name
            )

        ka, kb = _f12_op_key("alpha"), _f12_op_key("beta")
        can_share_op = (
            same_spin
            and (raw_bars[ka] is raw_bars[kb] or np.array_equal(raw_bars[ka], raw_bars[kb]))
            and (
                op != "coulomb"
                or oa == 0
                or (
                    raw_bars["source/fit_alpha"] is raw_bars["source/fit_beta"]
                    or np.array_equal(raw_bars["source/fit_alpha"], raw_bars["source/fit_beta"])
                )
            )
        )
        op_rev_spins = (("alpha", oa),) if can_share_op else (("alpha", oa), ("beta", ob))
        op_seed_scale = 2.0 if can_share_op else 1.0

        tc_bars: dict[str, np.ndarray | None] = {}
        for spin, occ in op_rev_spins:
            if op == "coulomb" and occ:
                if aomo_ops is not None:
                    tc_bars[spin] = run_coulomb_fit_rev(
                        aomo_ops,
                        f12_whitener,
                        np.ascontiguousarray(data[_f12_op_key(spin)][:, :occ]).reshape(qf, -1),
                        np.ascontiguousarray(raw_bars["source/fit_" + spin]).reshape(qf, -1),
                        bars["metric/coulomb"],
                        metric_scale=op_seed_scale,
                    ).reshape(qf, occ, ext)
                else:
                    solve = coulomb_fit_response(qf, occ * ext)
                    solve_rev = Program(
                        {k: solve.outputs[k] for k in ("three_center_bar", "metric_bar")}
                    )
                    solved = checked(
                        solve_rev,
                        {
                            "metric_whitener": f12_whitener,
                            "three_center": np.ascontiguousarray(data[_f12_op_key(spin)][:, :occ]).reshape(qf, -1),
                            "fit_bar": np.ascontiguousarray(raw_bars["source/fit_" + spin]).reshape(qf, -1),
                        },
                    ).outputs
                    tc_bars[spin] = solved["three_center_bar"].reshape(qf, occ, ext)
                    bars["metric/coulomb"] += op_seed_scale * solved["metric_bar"]
                    del solved
            else:
                tc_bars[spin] = None

        stream_this = f12_loader is not None and ao_name not in ao
        if f12_rows is not None and stream_this:
            # Phase 4a/4b per auxiliary tile: no full [Q, ext, ext] panel or adjoint exists.
            c_targets = {
                spin: (occ, np.zeros_like(c_alpha) if can_share_op else bars["coefficients_" + spin])
                for spin, occ in op_rev_spins
                if occ
            }
            for tile in f12_rows.tiles:
                ao_rows = f12_rows.load(ao_name, tile)
                for spin, (occ, c_target) in c_targets.items():
                    seed_tc = tc_bars[spin]
                    project_ao_operator_pullback_tiled(
                        nao,
                        ext,
                        occ,
                        tile.row_stop - tile.row_start,
                        graph_field,
                        graph_ao_name,
                        coeffs_by_spin[spin],
                        ao_rows,
                        raw_bars[_f12_op_key(spin)][tile.rows],
                        checked,
                        bar_coefficients=c_target,
                        bar_ao=None,
                        seed_scale=op_seed_scale,
                        three_center_bar=None if seed_tc is None else seed_tc[tile.rows],
                        inputs_mode="coefficients",
                    )
                del ao_rows
            if can_share_op and c_targets:
                shared = c_targets["alpha"][1]
                bars["coefficients_alpha"] += 0.5 * shared
                bars["coefficients_beta"] += 0.5 * shared
                del shared
            del c_targets
            release_host_memory()
            for tile in f12_rows.tiles:
                bar_rows = np.zeros((tile.row_stop - tile.row_start, nao, nao), dtype=np.float64)
                for spin, occ in op_rev_spins:
                    if occ == 0:
                        continue
                    seed_tc = tc_bars[spin]
                    project_ao_operator_pullback_tiled(
                        nao,
                        ext,
                        occ,
                        tile.row_stop - tile.row_start,
                        graph_field,
                        graph_ao_name,
                        coeffs_by_spin[spin],
                        None,
                        raw_bars[_f12_op_key(spin)][tile.rows],
                        checked,
                        bar_coefficients=None,
                        bar_ao=bar_rows,
                        seed_scale=op_seed_scale,
                        three_center_bar=None if seed_tc is None else seed_tc[tile.rows],
                        inputs_mode="ao",
                    )
                f12_rows.sink(ao_name, tile, bar_rows)
                del bar_rows
            del tc_bars
            data.pop(ka, None)
            data.pop(kb, None)
            raw_bars.pop(ka, None)
            raw_bars.pop(kb, None)
            if op == "coulomb":
                data.pop("source/fit_alpha", None)
                data.pop("source/fit_beta", None)
                raw_bars.pop("source/fit_alpha", None)
                raw_bars.pop("source/fit_beta", None)
            release_host_memory()
            continue
        ao_mat = f12_loader(ao_name) if stream_this else ao[ao_name]

        # Phase 4a: compute bar_coefficients using ao_mat, then free ao_mat before bar_ao_mat
        for spin, occ in op_rev_spins:
            if occ == 0:
                continue
            key = _f12_op_key(spin)
            bar_c_target = np.zeros_like(c_alpha) if can_share_op else bars["coefficients_" + spin]
            project_ao_operator_pullback_tiled(
                nao,
                ext,
                occ,
                qf,
                graph_field,
                graph_ao_name,
                coeffs_by_spin[spin],
                ao_mat,
                raw_bars[key],
                checked,
                bar_coefficients=bar_c_target,
                bar_ao=None,
                seed_scale=op_seed_scale,
                three_center_bar=tc_bars[spin],
                inputs_mode="coefficients",
            )
            if can_share_op:
                bars["coefficients_alpha"] += 0.5 * bar_c_target
                bars["coefficients_beta"] += 0.5 * bar_c_target
        del ao_mat
        if stream_this:
            release_host_memory()

        # Phase 4b: allocate bar_ao_mat cleanly (ao_mat already freed), contract via sink, then free
        bar_ao_mat = np.zeros((qf, nao, nao), dtype=np.float64)
        for spin, occ in op_rev_spins:
            if occ == 0:
                continue
            key = _f12_op_key(spin)
            project_ao_operator_pullback_tiled(
                nao,
                ext,
                occ,
                qf,
                graph_field,
                graph_ao_name,
                coeffs_by_spin[spin],
                None,
                raw_bars[key],
                checked,
                bar_coefficients=None,
                bar_ao=bar_ao_mat,
                seed_scale=op_seed_scale,
                three_center_bar=tc_bars[spin],
                inputs_mode="ao",
            )
        del tc_bars
        # Drop finished operator's MO tensors immediately to lower peak during remaining ops
        data.pop(ka, None)
        data.pop(kb, None)
        raw_bars.pop(ka, None)
        raw_bars.pop(kb, None)
        if op == "coulomb":
            data.pop("source/fit_alpha", None)
            data.pop("source/fit_beta", None)
            raw_bars.pop("source/fit_alpha", None)
            raw_bars.pop("source/fit_beta", None)

        if ao_bar_sink is not None:
            ao_bar_sink(ao_name, bar_ao_mat)
            del bar_ao_mat
            release_host_memory()
        else:
            bars[ao_name] = bar_ao_mat
            del bar_ao_mat

    del data, raw_bars
    release_host_memory()
    record_ram_phase("after_f12_reverse")

    # --- Phase 5a: Factorized JKFit reverse (coefficients + metric + occ seeds; defer [qjk, nao, nao]) ---
    bar_R_a = bar_R_b = None
    bar_g: np.ndarray | None = None
    m_j_c: np.ndarray | None = None
    rev_spins: tuple[tuple[str, int], ...] = ()
    spin_mult = 1.0
    total_bar_occ_raw: dict[str, np.ndarray] = {}

    if used_ext_fock_aot:
        assert ext_fock_ops is not None
        assert (
            primal_fock_a is not None
            and primal_fock_b is not None
            and primal_exch_a is not None
            and primal_exch_b is not None
            and rho_val is not None
        )
        jk_bar_c = {
            "alpha": np.zeros_like(c_alpha),
            "beta": np.zeros_like(c_beta),
        }
        ao_fock_a = ext_fock_ops.congruence_rev(
            c_alpha, primal_fock_a, fock_bars["fock_alpha"], jk_bar_c["alpha"]
        )
        ao_exch_a = ext_fock_ops.congruence_rev(
            c_alpha, primal_exch_a, fock_bars["exchange_alpha"], jk_bar_c["alpha"]
        )
        ao_fock_b = ext_fock_ops.congruence_rev(
            c_beta, primal_fock_b, fock_bars["fock_beta"], jk_bar_c["beta"]
        )
        ao_exch_b = ext_fock_ops.congruence_rev(
            c_beta, primal_exch_b, fock_bars["exchange_beta"], jk_bar_c["beta"]
        )
        bar_g = np.ascontiguousarray(ao_fock_a + ao_fock_b, dtype=np.float64)
        jk_bar_hcore = bar_g.copy()
        k_seed_a = (-ao_fock_a + ao_exch_a) if oa > 0 else None
        k_seed_b = (-ao_fock_b + ao_exch_b) if ob > 0 else None

        ao_coul_jk = None
        if not jk_tiled:
            ao_coul_jk = (
                panel["__ao_loader__"]("ao_coulomb") if jk_streaming else panel["ao_coulomb"]
            )
            jk_pb_contig = ao_coul_jk.flags.c_contiguous and ao_coul_jk.dtype == np.float64
            if jk_pb_contig:
                bar_rho = ext_fock_ops.j_rev(ao_coul_jk, bar_g)
            else:
                bar_rho = np.empty(qjk, dtype=np.float64)
                for q0 in range(0, qjk, ext_tile_q):
                    q1 = min(qjk, q0 + ext_tile_q)
                    bar_rho[q0:q1] = ext_fock_ops.j_rev(ao_coul_jk[q0:q1], bar_g)

        if oa == 0 and ob == 0:
            bar_R_a = bar_R_b = None
            jk_bar_metric = np.zeros((qjk, qjk), dtype=np.float64)
        elif jk_tiled:
            assert jk_rows is not None
            bar_occ_a = np.zeros((nao, oa), dtype=np.float64) if oa > 0 else None
            bar_occ_b = np.zeros((nao, ob), dtype=np.float64) if ob > 0 else None
            bar_R_a, bar_R_b, jk_bar_metric = tiled_ext_fock_reverse(
                ext_fock_ops,
                jk_rows.tiles,
                partial(jk_rows.load, "ao_coulomb"),
                jk_whitener,
                occ_a if oa > 0 else None,
                occ_b if ob > 0 else None,
                R_a,
                R_b,
                D_a,
                D_b,
                bar_g,
                k_seed_a,
                k_seed_b,
                bar_occ_a,
                bar_occ_b,
            )
            if bar_occ_a is not None:
                jk_bar_c["alpha"][:, :oa] += bar_occ_a
            if bar_occ_b is not None:
                jk_bar_c["beta"][:, :ob] += bar_occ_b
            del bar_occ_a, bar_occ_b
        else:
            assert ao_coul_jk is not None
            bar_occ_a = np.zeros((nao, oa), dtype=np.float64) if oa > 0 else None
            bar_occ_b = np.zeros((nao, ob), dtype=np.float64) if ob > 0 else None
            bar_R_a, bar_R_b, jk_bar_metric = ext_fock_ops.rev(
                jk_whitener,
                nao,
                occ_a,
                occ_b,
                R_a,
                R_b,
                D_a,
                D_b,
                bar_rho,
                k_seed_a,
                k_seed_b,
                bar_occ_a,
                bar_occ_b,
            )
            tmp_bar_raw = np.empty((min(ext_tile_q, qjk), nao, nao), dtype=np.float64)
            for q0 in range(0, qjk, ext_tile_q):
                q1 = min(qjk, q0 + ext_tile_q)
                sub = q1 - q0
                ext_fock_ops.half_rev(
                    ao_coul_jk[q0:q1],
                    occ_a,
                    occ_b,
                    bar_R_a[q0:q1] if bar_R_a is not None else None,
                    bar_R_b[q0:q1] if bar_R_b is not None else None,
                    tmp_bar_raw[:sub],
                    bar_occ_a,
                    bar_occ_b,
                )
            del tmp_bar_raw
            if bar_occ_a is not None:
                jk_bar_c["alpha"][:, :oa] += bar_occ_a
            if bar_occ_b is not None:
                jk_bar_c["beta"][:, :ob] += bar_occ_b
            del bar_occ_a, bar_occ_b
        del ao_coul_jk, R_a, R_b, D_a, D_b, fock_bars, fock
    else:
        b_h = {"alpha": fock_bars["fock_alpha"], "beta": fock_bars["fock_beta"]}
        b_j = {"alpha": fock_bars["fock_alpha"], "beta": fock_bars["fock_beta"]}
        b_k = {
            "alpha": fock_bars["exchange_alpha"] - fock_bars["fock_alpha"],
            "beta": fock_bars["exchange_beta"] - fock_bars["fock_beta"],
        }
        same_spin_jk_rev = (
            same_spin
            and np.allclose(b_h["alpha"], b_h["beta"], rtol=1e-12, atol=1e-13)
            and np.allclose(b_k["alpha"], b_k["beta"], rtol=1e-12, atol=1e-13)
        )
        if same_spin_jk_rev:
            avg_h = 0.5 * (b_h["alpha"] + b_h["beta"])
            avg_k = 0.5 * (b_k["alpha"] + b_k["beta"])
            b_h["alpha"] = b_h["beta"] = avg_h
            b_j["alpha"] = b_j["beta"] = avg_h
            b_k["alpha"] = b_k["beta"] = avg_k

        cong_rev = (
            transpose_program(cong_fwd, ("out",)).program if aomo_ops is None else None
        )
        m_j = np.zeros((nao, nao), dtype=np.float64)
        jk_bar_hcore = np.zeros((nao, nao), dtype=np.float64)
        jk_bar_c = {
            "alpha": np.zeros_like(c_alpha),
            "beta": np.zeros_like(c_beta),
        }
        rev_spins = (("alpha", oa),) if same_spin_jk_rev else (("alpha", oa), ("beta", ob))
        spin_mult = 2.0 if same_spin_jk_rev else 1.0
        for spin, _ in rev_spins:
            c_s = coeffs_by_spin[spin]
            if aomo_ops is not None:
                bar_h_s = np.zeros((nao, nao), dtype=np.float64)
                bar_j_s = np.zeros((nao, nao), dtype=np.float64)
                c_delta = np.zeros_like(c_s)
                run_ao_mo_bilin_rev(
                    aomo_ops,
                    hcore_ao,
                    c_s,
                    c_s,
                    np.ascontiguousarray(b_h[spin]),
                    bar_a=bar_h_s,
                    bar_c_left=c_delta,
                    bar_c_right=c_delta,
                )
                run_ao_mo_bilin_rev(
                    aomo_ops,
                    j_ao,
                    c_s,
                    c_s,
                    np.ascontiguousarray(b_j[spin]),
                    bar_a=bar_j_s,
                    bar_c_left=c_delta,
                    bar_c_right=c_delta,
                )
                jk_bar_hcore += spin_mult * bar_h_s
                m_j += spin_mult * bar_j_s
            else:
                assert cong_rev is not None
                h_rev = checked(
                    cong_rev,
                    {
                        "mat": hcore_ao,
                        "coefficients": c_s,
                        "bar_out": np.ascontiguousarray(b_h[spin]),
                    },
                ).outputs
                jk_bar_hcore += spin_mult * h_rev["bar_mat"]
                j_rev = checked(
                    cong_rev,
                    {
                        "mat": j_ao,
                        "coefficients": c_s,
                        "bar_out": np.ascontiguousarray(b_j[spin]),
                    },
                ).outputs
                m_j += spin_mult * j_rev["bar_mat"]
                c_delta = h_rev["bar_coefficients"] + j_rev["bar_coefficients"]
            if same_spin_jk_rev:
                jk_bar_c["alpha"] += c_delta
                jk_bar_c["beta"] += c_delta
            else:
                jk_bar_c[spin] += c_delta

        ao_coul_jk = (
            panel["__ao_loader__"]("ao_coulomb") if jk_streaming else panel["ao_coulomb"]
        )
        bar_charge = np.zeros(qjk, dtype=np.float64)
        m_j_c = np.ascontiguousarray(m_j)
        for tile_len, slices in _tile_groups(qjk, ao_width):
            bc_prog = _bar_charge_program(tile_len, nao)
            with batch_execute(checked, bc_prog) as exec_bc:
                for rows in slices:
                    bar_charge[rows] = exec_bc(
                        {
                            "ao": np.ascontiguousarray(ao_coul_jk[rows]),
                            "m_j": m_j_c,
                        }
                    ).outputs["bar_charge"]

        jk_bar_metric = np.zeros((qjk, qjk), dtype=np.float64)
        for spin, occ in rev_spins:
            if occ == 0:
                continue
            bar_fit_s = np.zeros((qjk, occ, ext), dtype=np.float64)
            bar_occ_s = np.zeros((qjk, occ, ext), dtype=np.float64)
            ex_width = default_auxiliary_batch_size(qjk, occ, ext)
            bk_c = np.ascontiguousarray(b_k[spin])
            for tile_len, slices in _tile_groups(qjk, ex_width):
                exp_prog = _exchange_pullback_program(tile_len, occ, ext)
                with batch_execute(checked, exp_prog) as exec_exp:
                    for rows in slices:
                        part = exec_exp(
                            {
                                "fit": np.ascontiguousarray(jk_fit[spin][rows]),
                                "raw": np.ascontiguousarray(jk_occ_raw[spin][rows]),
                                "b_k": bk_c,
                            }
                        ).outputs
                        bar_fit_s[rows] += part["bar_fit"]
                        bar_occ_s[rows] += part["bar_raw"]
            idx = np.arange(occ)
            bar_fit_s[:, idx, idx] += bar_charge[:, None]

            if aomo_ops is not None:
                bar_occ_s += run_coulomb_fit_rev(
                    aomo_ops,
                    jk_whitener,
                    np.ascontiguousarray(jk_occ_raw[spin]).reshape(qjk, occ * ext),
                    np.ascontiguousarray(bar_fit_s).reshape(qjk, occ * ext),
                    jk_bar_metric,
                    metric_scale=spin_mult,
                ).reshape(qjk, occ, ext)
                del bar_fit_s
            else:
                solve = coulomb_fit_response(qjk, occ * ext)
                solve_rev = Program(
                    {k: solve.outputs[k] for k in ("three_center_bar", "metric_bar")}
                )
                solved = checked(
                    solve_rev,
                    {
                        "metric_whitener": jk_whitener,
                        "three_center": np.ascontiguousarray(jk_occ_raw[spin]).reshape(qjk, occ * ext),
                        "fit_bar": np.ascontiguousarray(bar_fit_s).reshape(qjk, occ * ext),
                    },
                ).outputs
                bar_occ_s += solved["three_center_bar"].reshape(qjk, occ, ext)
                jk_bar_metric += spin_mult * solved["metric_bar"]
                del bar_fit_s, solved
            total_bar_occ_raw[spin] = bar_occ_s

            bar_c_occ = np.zeros_like(coeffs_by_spin[spin])
            project_ao_operator_pullback_tiled(
                nao,
                ext,
                occ,
                qjk,
                "raw_f12",
                "ao_f12",
                coeffs_by_spin[spin],
                ao_coul_jk,
                bar_occ_s,
                checked,
                bar_coefficients=bar_c_occ,
                bar_ao=None,
                seed_scale=1.0,
                inputs_mode="coefficients",
            )
            if same_spin_jk_rev:
                jk_bar_c["alpha"] += bar_c_occ
                jk_bar_c["beta"] += bar_c_occ
            else:
                jk_bar_c[spin] += bar_c_occ

        del ao_coul_jk, jk_occ_raw, jk_fit, fock_bars, fock

    bars["hcore_ao"] += jk_bar_hcore
    bars["coefficients_alpha"] += jk_bar_c["alpha"]
    bars["coefficients_beta"] += jk_bar_c["beta"]
    # relaxed_f12_source_weights only updates the leading [qjk, obs, obs] OBS block;
    # deferring the full [qjk, nao, nao] JK AO allocation until after CPHF cuts peak by ~12 GiB.
    bars["jkfit/ao_coulomb"] = np.zeros((qjk, obs, obs), dtype=np.float64)
    bars["jkfit/metric/coulomb"] = jk_bar_metric
    release_host_memory()
    record_ram_phase("after_jk_reverse")

    # --- Phase 6: Relax OBS and CABS frame weights through canonical DF-HF ---
    if proj.rank == nao - obs:
        disclose_host_assisted_stage(
            "full_rank_cabs_overlap_bar",
            requested_backend=request.backend,
            detail="Ozaki-4 compensated host SciPy/NumPy full-rank CABS overlap cotangent",
        )
    one_e_w, jk_w, f12_w = relaxed_f12_source_weights(
        request,
        reference,
        one,
        jk,
        panel,
        proj,
        bars,
        checked,
        budget=budget,
        relative_cutoff=relative_cutoff,
        library=library,
        canonical_library=canonical_library,
        extra_obs_fock_seeds=extra_obs_fock_seeds,
        extra_obs_cbar=extra_obs_cbar,
    )
    del bars, panel
    release_host_memory()
    record_ram_phase("after_cphf_relax")

    # --- Phase 5b: Materialize full [qjk, nao, nao] JK AO weight after CPHF buffers are freed ---
    obs_jk_ao = jk_w.pop("ao_coulomb")
    if jk_tiled:
        assert jk_rows is not None and jk_rows.sink is not None and ext_fock_ops is not None
        assert rho_val is not None and bar_g is not None
        for tile in jk_rows.tiles:
            if oa == 0 and ob == 0:
                bar_rows = np.zeros((tile.row_stop - tile.row_start, nao, nao), dtype=np.float64)
            else:
                bar_rows = ext_fock_raw_bar_rows(
                    ext_fock_ops,
                    tile.rows,
                    nao,
                    occ_a if oa > 0 else None,
                    occ_b if ob > 0 else None,
                    bar_R_a,
                    bar_R_b,
                    rho_val,
                    bar_g,
                )
            bar_rows[:, :obs, :obs] += obs_jk_ao[tile.rows]
            jk_rows.sink("ao_coulomb", tile, bar_rows)
            del bar_rows
        del obs_jk_ao, bar_R_a, bar_R_b
        release_host_memory()
        return FocalF12Increment(f12_energy, count, proj.rank, one_e_w, jk_w, f12_w)
    if used_ext_fock_aot:
        assert ext_fock_ops is not None and rho_val is not None and bar_g is not None
        bar_ao_coul_jk = np.empty((qjk, nao, nao), dtype=np.float64)
        if oa == 0 and ob == 0:
            bar_ao_coul_jk.fill(0.0)
        else:
            zero_tile = np.zeros((min(ext_tile_q, qjk), nao, nao), dtype=np.float64)
            discard_occ_a = np.zeros((nao, oa), dtype=np.float64) if oa > 0 else None
            discard_occ_b = np.zeros((nao, ob), dtype=np.float64) if ob > 0 else None
            for q0 in range(0, qjk, ext_tile_q):
                q1 = min(qjk, q0 + ext_tile_q)
                sub = q1 - q0
                ext_fock_ops.half_rev(
                    zero_tile[:sub],
                    occ_a,
                    occ_b,
                    bar_R_a[q0:q1] if bar_R_a is not None else None,
                    bar_R_b[q0:q1] if bar_R_b is not None else None,
                    bar_ao_coul_jk[q0:q1],
                    discard_occ_a,
                    discard_occ_b,
                    rho_tile=rho_val[q0:q1],
                    bar_g=bar_g,
                    add_to_bar_raw=False,
                )
            del zero_tile, discard_occ_a, discard_occ_b
        del bar_R_a, bar_R_b
    else:
        assert m_j_c is not None
        bar_ao_coul_jk = np.empty((qjk, nao, nao), dtype=np.float64)
        for _, slices in _tile_groups(qjk, ao_width):
            for rows in slices:
                bar_ao_coul_jk[rows] = charge[rows, None, None] * m_j_c[None, :, :]
        for spin, occ in rev_spins:
            if occ == 0:
                continue
            project_ao_operator_pullback_tiled(
                nao,
                ext,
                occ,
                qjk,
                "raw_f12",
                "ao_f12",
                coeffs_by_spin[spin],
                None,
                total_bar_occ_raw[spin],
                checked,
                bar_coefficients=None,
                bar_ao=bar_ao_coul_jk,
                seed_scale=spin_mult,
                inputs_mode="ao",
            )
        del total_bar_occ_raw
    bar_ao_coul_jk[:, :obs, :obs] += obs_jk_ao
    del obs_jk_ao
    if jk_rows is not None:
        assert jk_rows.sink is not None
        for tile in jk_rows.tiles:
            jk_rows.sink("ao_coulomb", tile, bar_ao_coul_jk[tile.rows])
        del bar_ao_coul_jk
    else:
        jk_w["ao_coulomb"] = bar_ao_coul_jk
    release_host_memory()
    return FocalF12Increment(f12_energy, count, proj.rank, one_e_w, jk_w, f12_w)
