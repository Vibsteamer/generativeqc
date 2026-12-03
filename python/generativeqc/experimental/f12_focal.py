"""Dispatch and combine same-surface F12 energy and analytic-force increments."""

from __future__ import annotations

import json
import math
import typing
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from functools import cached_property
from os import PathLike
from pathlib import Path
from typing import Generic, Literal, TypeVar

import numpy as np

from .. import (
    _f12_focal_cv,
    _f12_focal_diagnostics,
    _f12_focal_increment,
    _f12_focal_integral_kernel,
    _f12_focal_molecular,
    _f12_focal_one_electron,
    _f12_focal_projector,
    _f12_focal_reference,
    _f12_focal_singles,
    _f12_focal_ucc_triples,
    _f12_focal_ump2,
    _f12_frozen_core,
    _f12_triples_w_policy,
    _native,
    _uccsd_rhf_virtual_pairs,
    _uccsd_uhf_virtual_ladder,
)
from .._api_types import Atom
from .._cbs_plan import native_cbs_plan
from .._model_resolution import snapshot_basis
from ..basis import BasisProvenance, BasisSet
from ..elements import SYMBOLS, atomic_number, checked_integer, electron_state
from ..profiles import canonical_hash

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from .._api_types import Result

BasisRecordInput = BasisSet | str | PathLike[str]
BasisInput = BasisRecordInput | Mapping[str | int, BasisRecordInput]
Role = Literal[
    "hf_cabs",
    "mp2_f12_correlation",
    "post_mp2",
    "ccsd_minus_mp2",
    "ccsd_f12b_minus_mp2_f12",
    "triples",
    "triples_plus",
    "triples_f12",
]
TriplesMethod = Literal["conventional", "tplus", "f12"]
_TRIPLES_ROLES: dict[TriplesMethod, Role] = {
    "conventional": "triples",
    "tplus": "triples_plus",
    "f12": "triples_f12",
}
_METHOD_BY_ROLE = {role: method for method, role in _TRIPLES_ROLES.items()}
_CABS_ROLES = {
    "hf_cabs",
    "mp2_f12_correlation",
    "ccsd_f12b_minus_mp2_f12",
    "triples_plus",
    "triples_f12",
}
Backend = Literal["cuda", "cpu_reference"]
SlaterNormalization = Literal[
    "negative_exponential", "negative_exponential_over_beta"
]
DEFAULT_SLATER_FIT_NORMALIZATION = (
    _f12_focal_integral_kernel.DEFAULT_SLATER_FIT_NORMALIZATION
)
MolecularFocalProvider = _f12_focal_molecular.MolecularFocalProvider
RHFDFLadderOptions = _uccsd_rhf_virtual_pairs.RHFDFLadderOptions
UHFDFLadderOptions = _uccsd_uhf_virtual_ladder.UHFDFLadderOptions
FocalLowOrderForces = _f12_focal_molecular.FocalLowOrderForces
FocalLowOrderEnergy = _f12_focal_molecular.FocalLowOrderEnergy
FocalDeltaCVResult = _f12_focal_cv.FocalDeltaCVResult
conventional_mp2_request = _f12_focal_cv.conventional_mp2_request
DEFAULT_PRODUCTION_CORRELATION_SPACE = _f12_frozen_core.DEFAULT_PRODUCTION_CORRELATION_SPACE
DEFAULT_PRODUCTION_F12_BETA_BY_CARDINAL = _f12_frozen_core.DEFAULT_PRODUCTION_F12_BETA_BY_CARDINAL
FROZEN_CORE_DEFINITION_VERSION = _f12_frozen_core.FROZEN_CORE_DEFINITION_VERSION
frozen_core_orbitals_for_atom = _f12_frozen_core.frozen_core_orbitals_for_atom
frozen_core_spd_orbitals_for_atom = _f12_frozen_core.frozen_core_spd_orbitals_for_atom
cv_active_frozen_orbitals_for_atom = _f12_frozen_core.cv_active_frozen_orbitals_for_atom
resolve_frozen_occupied = _f12_frozen_core.resolve_frozen_occupied
FocalTriplesEvaluation = _f12_focal_molecular.FocalTriplesEvaluation
TriplesWPrecisionError = _f12_triples_w_policy.TriplesWPrecisionError
FocalUCCEquationSources = _f12_focal_molecular.FocalUCCEquationSources
FocalUCCFixedSources = _f12_focal_molecular.FocalUCCFixedSources
FocalUCCStationary = _f12_focal_molecular.FocalUCCStationary
FocalUCCSDResult = _f12_focal_molecular.FocalUCCSDResult
conventional_df_ucc_triples = _f12_focal_ucc_triples.conventional_df_ucc_triples
FocalOneElectron = _f12_focal_one_electron.FocalOneElectron
one_electron_sources = _f12_focal_one_electron.one_electron_sources
FocalReference = _f12_focal_reference.FocalReference
FocalReferenceSeed = _f12_focal_reference.FocalReferenceSeed
df_reference = _f12_focal_reference.df_reference
df_reference_warm_started = _f12_focal_reference.df_reference_warm_started
project_reference_density_across_bases = (
    _f12_focal_reference.project_reference_density_across_bases
)
reference_diagnostics = _f12_focal_reference.reference_diagnostics
diagnose_rhf_external_stability = (
    _f12_focal_reference.diagnose_rhf_external_stability
)
FocalSelfCheckReport = _f12_focal_diagnostics.FocalSelfCheckReport
evaluate_zero_reference_gates = _f12_focal_diagnostics.evaluate_zero_reference_gates
FocalF12Increment = _f12_focal_increment.FocalF12Increment
FocalF12Sources = _f12_focal_increment.FocalF12Sources
reference_f12_increment = _f12_focal_increment.reference_f12_increment
focal_cabs_projector = _f12_focal_projector.focal_cabs_projector
CompensatedProductWorkLimit = _f12_focal_projector.CompensatedProductWorkLimit
FocalCabsSingles = _f12_focal_singles.FocalCabsSingles
reference_cabs_singles = _f12_focal_singles.reference_cabs_singles
FocalCoulombSource = _f12_focal_ump2.FocalCoulombSource
FocalUMP2Weights = _f12_focal_ump2.FocalUMP2Weights
reference_df_ump2 = _f12_focal_ump2.reference_df_ump2


@dataclass(frozen=True)
class FocalTerm:
    """One center from a fixed protocol, energy in Eh and force in Eh/bohr.

    surface_id identifies ordered nuclei, coordinates, Q/M, electronic root,
    pseudopotentials and the correlated-electron convention. series_id identifies
    a basis family and auxiliary policy across cardinal numbers. basis_id
    identifies the actual orbital/auxiliary files used for this term.
    """

    surface_id: str
    series_id: str
    basis_id: str
    cardinal: int
    role: Role
    energy: float
    forces: np.ndarray


def _role_basis(role: str, value: BasisInput, files: dict[Path, BasisSet]) -> BasisSet:
    def record(source: BasisRecordInput) -> BasisSet:
        if isinstance(source, BasisSet):
            return source
        if isinstance(source, str) and not source.endswith(".json"):
            return snapshot_basis(source, "spherical")
        if isinstance(source, (str, PathLike)):
            path = Path(source).resolve()
            if path not in files:
                files[path] = snapshot_basis(path)
            return files[path]
        raise TypeError(f"{role} requires a bundled name or a canonical basis record")

    if not isinstance(value, Mapping):
        return record(value)
    if not value:
        raise ValueError(f"{role} requires at least one element assignment")
    sources: dict[int, BasisSet] = {}
    for key, source in value.items():
        z = atomic_number(key)
        if z in sources:
            raise ValueError(f"{role} has duplicate assignments for {SYMBOLS[z - 1]}")
        basis = record(source)
        if z not in basis.by_element:
            raise ValueError(f"{role} basis {basis.name!r} lacks {SYMBOLS[z - 1]}")
        sources[z] = basis
    representations = {basis.representation for basis in sources.values()}
    if len(representations) != 1:
        raise ValueError(f"{role} element assignments must have one AO representation")
    selections = sorted(sources.items())
    manifest = [
        {"element": z, "name": b.name, "basis_id": b.identity, **asdict(b.provenance)}
        for z, b in selections
    ]
    return BasisSet(
        name=", ".join(f"{SYMBOLS[z - 1]}={b.name}" for z, b in selections),
        elements=tuple(b.by_element[z] for z, b in selections),
        provenance=BasisProvenance(
            source=json.dumps(manifest, sort_keys=True, separators=(",", ":")),
            version="element-selection-v1",
            license=", ".join(
                f"{SYMBOLS[z - 1]}={b.provenance.license}" for z, b in selections
            ),
            checksum=canonical_hash(manifest),
        ),
        representation=representations.pop(),
    )


@dataclass(frozen=True, init=False)
class FocalBasis:
    """Owned canonical basis records for the separate fitted operator roles.

    Give each role a bundled name, canonical record/file, or a mapping from
    element symbol or atomic number to those inputs. Each selection keeps the
    source's shells and ECP. All selections for one role share an AO
    representation. Canonical files are loaded once per FocalBasis and
    bundled names use real spherical shells.
    Declare the correlation and F12 fitting records separately, even when
    they are the same record. For F12 pair correlation, declare beta in
    inverse Bohr at each cardinal.
    """

    cardinal: int
    series_id: str
    orbital: BasisSet
    jk_fit: BasisSet
    mp2_fit: BasisSet | None
    f12_fit: BasisSet | None
    cabs: BasisSet | None
    beta: float | None

    def __init__(
        self,
        cardinal: int,
        series_id: str,
        orbital: BasisInput,
        *,
        jk_fit: BasisInput,
        mp2_fit: BasisInput | None = None,
        f12_fit: BasisInput | None = None,
        cabs: BasisInput | None = None,
        beta: float | None = None,
    ) -> None:
        object.__setattr__(
            self, "cardinal", checked_integer(cardinal, "cardinal", low=2, high=100)
        )
        if not isinstance(series_id, str) or not series_id.strip():
            raise ValueError("a focal basis requires a series identity")
        object.__setattr__(self, "series_id", series_id)
        if beta is not None and (
            isinstance(beta, bool) or not math.isfinite(beta) or beta <= 0
        ):
            raise ValueError("F12 beta must be finite and positive")
        object.__setattr__(self, "beta", float(beta) if beta is not None else None)
        files: dict[Path, BasisSet] = {}
        for name, value in (
            ("orbital", orbital),
            ("jk_fit", jk_fit),
            ("mp2_fit", mp2_fit),
            ("f12_fit", f12_fit),
            ("cabs", cabs),
        ):
            if value is None:
                if name in ("orbital", "jk_fit"):
                    raise TypeError(
                        f"{name} requires a bundled name or a canonical basis record"
                    )
                object.__setattr__(self, name, None)
            else:
                object.__setattr__(self, name, _role_basis(name, value, files))

    @cached_property
    def basis_id(self) -> str:
        """Identify the resolved basis roles and the associated F12 exponent."""
        roles = {
            role: record.identity if record is not None else None
            for role, record in (
                ("orbital", self.orbital),
                ("jk_fit", self.jk_fit),
                ("mp2_fit", self.mp2_fit),
                ("f12_fit", self.f12_fit),
                ("cabs", self.cabs),
            )
        }
        return canonical_hash({**roles, "f12_beta": self.beta})


_Endpoint = TypeVar("_Endpoint", FocalTerm, FocalBasis)


@dataclass(frozen=True)
class FocalSeries(Generic[_Endpoint]):
    """A finite endpoint or a pair with a fixed exponent and decay law."""

    upper: _Endpoint
    lower: _Endpoint | None = None
    power: float | None = None
    extrapolation: Literal["inverse_power", "exponential"] = "inverse_power"


_TriplesInput = (
    _Endpoint
    | FocalSeries[_Endpoint]
    | Mapping[TriplesMethod, _Endpoint | FocalSeries[_Endpoint]]
)
_Result = TypeVar("_Result")


@dataclass(frozen=True)
class FocalTriplesAlternatives(Generic[_Result]):
    """One total per requested triples method, in the requested method order."""

    variants: Mapping[TriplesMethod, _Result]


@dataclass(frozen=True)
class FocalResult:
    """The composed energy and forces and their actual per-role input weights."""

    energy: float
    forces: np.ndarray
    weights: tuple[tuple[Role, str, int, float], ...]


@dataclass(frozen=True)
class FocalRequest:
    """One role/cardinal requested from a component provider."""

    atoms: tuple[Atom, ...]
    charge: int
    multiplicity: int
    root_id: str
    correlation_space_id: str
    surface_id: str
    basis: FocalBasis
    role: Role
    backend: Backend
    slater_normalization: SlaterNormalization = DEFAULT_SLATER_FIT_NORMALIZATION


@dataclass(frozen=True)
class FocalEvaluation:
    """Component output with the convergence and backend reported by its provider."""

    term: FocalTerm
    executed_backend: Backend
    converged: bool
    triples_model_id: str | None = None
    telemetry: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class FocalRunResult(FocalResult):
    """Composed result with the completed component outputs in weight order."""

    components: tuple[FocalEvaluation, ...]
    valence_correlation_space: str | None = field(default=None, kw_only=True)
    frozen_core_definition_version: int | None = field(default=None, kw_only=True)


@dataclass(frozen=True)
class FocalMolecularResult(FocalRunResult):
    """Analytic center with basis-specific determinants and complementary-space ranks."""

    references: dict[str, FocalReferenceSeed]
    cabs_ranks: dict[str, int]


@dataclass(frozen=True)
class FocalEnergyComponent:
    """A converged forward-only molecular energy and its recipe coefficient."""

    request: FocalRequest
    energy: float
    weight: float
    executed_backend: Backend | None = None
    converged: bool | None = None
    triples_model_id: str | None = None
    telemetry: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class FocalEnergyResult:
    """Composed energy in Hartree and its actual forward-only component values."""

    energy: float
    components: tuple[FocalEnergyComponent, ...]
    references: dict[str, FocalReferenceSeed]
    cabs_ranks: dict[str, int]
    valence_correlation_space: str | None = field(default=None, kw_only=True)
    frozen_core_definition_version: int | None = field(default=None, kw_only=True)


def _native_post_mp2_components(
    request: FocalRequest, *, with_forces: bool
) -> tuple[Result, Result]:
    if request.role != "post_mp2":
        raise ValueError("the native grouped correction only returns the post_mp2 role")
    if (
        request.root_id not in ("rhf", "uhf")
        or request.correlation_space_id != "all-active"
    ):
        raise ValueError(
            "native post_mp2 requires an rhf or uhf root and all-active correlation"
        )
    basis = request.basis
    if basis.mp2_fit is None or basis.jk_fit.identity != basis.mp2_fit.identity:
        raise ValueError("native post_mp2 requires the same JKFit and MP2Fit record")
    if request.backend not in ("cuda", "cpu_reference"):
        raise ValueError("focal backend must be cuda or cpu_reference")

    from ..calculator import Calculator

    unrestricted = request.root_id == "uhf"
    method, companion = ("uccsd(t)", "ump2") if unrestricted else ("df-rccsd(t)", "mp2")
    calculator = Calculator(
        method=method,
        device="cuda" if request.backend == "cuda" else "cpu",
        basis=basis.orbital,
        auxiliary_basis=basis.mp2_fit,
        density_fitting="full_cuda",
        initial_guess=None,
    )
    try:
        results = calculator.singlepoint_components(
            request.atoms,
            companions=(companion,),
            charge=request.charge,
            multiplicity=request.multiplicity,
            properties=("energy", "forces") if with_forces else ("energy",),
        )
    finally:
        calculator.clear_cache()
    if set(results) != {method, companion}:
        raise RuntimeError("native post_mp2 did not return both grouped components")
    high, mp2 = results[method], results[companion]
    for result in (high, mp2):
        if not result.converged or result.executed_backend != request.backend:
            raise RuntimeError(
                "native post_mp2 did not converge on the requested backend"
            )
        if not math.isfinite(result.energy):
            raise RuntimeError("native post_mp2 requires finite component energies")
    if (
        high.correlation is None
        or mp2.correlation is None
        or high.correlation.reference_energy != mp2.correlation.reference_energy
    ):
        raise RuntimeError("native post_mp2 components must share one reference energy")
    for name, expected in (
        ("orbital", basis.orbital.identity),
        ("auxiliary", basis.mp2_fit.identity),
    ):
        if high.basis_metadata.get(name, {}).get("basis_identity") != expected:
            raise RuntimeError(f"native post_mp2 used a different {name} basis")
    return high, mp2


def conventional_df_post_mp2_energy(request: FocalRequest) -> float:
    """Compute the conventional increment in Eh for one displaced geometry."""
    high, mp2 = _native_post_mp2_components(request, with_forces=False)
    return high.energy - mp2.energy


def conventional_df_post_mp2(request: FocalRequest) -> FocalEvaluation:
    """Evaluate combined DF-CCSD(T) minus DF-MP2 on one native reference.

    Supply canonical cold-start root ``rhf`` or ``uhf`` and correlation space
    ``all-active``. The grouped native interface shares one auxiliary record
    across the SCF and correlation operators. It returns the full CCSD(T)
    force. The other focal components must use the matching electronic root.
    """
    high, mp2 = _native_post_mp2_components(request, with_forces=True)
    for result in (high, mp2):
        if (
            result.forces is None
            or result.forces.shape != (len(request.atoms), 3)
            or not np.isfinite(result.forces).all()
        ):
            raise RuntimeError("native post_mp2 requires complete finite forces")
    assert high.forces is not None and mp2.forces is not None
    term = FocalTerm(
        request.surface_id,
        request.basis.series_id,
        request.basis.basis_id,
        request.basis.cardinal,
        request.role,
        high.energy - mp2.energy,
        high.forces - mp2.forces,
    )
    return FocalEvaluation(
        term, typing.cast("Backend", high.executed_backend), converged=True
    )


def _weighted_terms(
    hf_cabs: FocalSeries[_Endpoint],
    correlation: FocalSeries[_Endpoint],
    post_mp2: _Endpoint | FocalSeries[_Endpoint] | None,
    triples: _TriplesInput[_Endpoint] | None,
    *,
    f12_doubles: _Endpoint | FocalSeries[_Endpoint] | None = None,
    nuclei: set[int] | None = None,
) -> list[tuple[Role, _Endpoint, float]]:
    roles: list[tuple[FocalSeries[_Endpoint], Role]] = [
        (hf_cabs, "hf_cabs"),
        (correlation, "mp2_f12_correlation"),
    ]
    if f12_doubles is not None:
        if post_mp2 is not None:
            raise ValueError("choose either a conventional or an F12 doubles increment")
        series = (
            f12_doubles
            if isinstance(f12_doubles, FocalSeries)
            else FocalSeries(f12_doubles)
        )
        roles.append((series, "ccsd_f12b_minus_mp2_f12"))
    if post_mp2 is not None:
        high = post_mp2 if isinstance(post_mp2, FocalSeries) else FocalSeries(post_mp2)
        roles.append((high, "post_mp2" if triples is None else "ccsd_minus_mp2"))
    if triples is not None:
        if post_mp2 is None and f12_doubles is None:
            raise ValueError(
                "separate triples require a ccsd_minus_mp2 increment or F12 doubles"
            )
        alternatives = (
            triples if isinstance(triples, Mapping) else {"conventional": triples}
        )
        if not alternatives:
            raise ValueError("select at least one triples method")
        for method, source in alternatives.items():
            if method not in _TRIPLES_ROLES:
                raise ValueError(f"unknown focal triples method {method!r}")
            series = source if isinstance(source, FocalSeries) else FocalSeries(source)
            roles.append((series, _TRIPLES_ROLES[method]))
    weighted = []
    for series, role in roles:
        upper, lower = series.upper, series.lower
        if series.extrapolation not in ("inverse_power", "exponential"):
            raise ValueError("unknown extrapolation law")
        if series.extrapolation == "exponential" and (
            role != "hf_cabs" or lower is None
        ):
            raise ValueError(
                "exponential extrapolation requires an HF plus CABS cardinal pair"
            )
        if lower is None:
            if series.power is not None:
                raise ValueError("a finite endpoint has no extrapolation power")
            weighted.append((role, upper, 1.0))
            continue
        if (
            isinstance(series.power, bool)
            or not isinstance(series.power, (int, float))
            or not math.isfinite(series.power)
            or series.power <= 0
        ):
            raise ValueError("a cardinal pair requires a finite positive power")
        if lower.series_id != upper.series_id or lower.basis_id == upper.basis_id:
            raise ValueError(
                "a cardinal pair requires distinct bases from the same series"
            )
        if isinstance(lower, FocalBasis) and isinstance(upper, FocalBasis):
            lower_elements = lower.orbital.by_element
            upper_elements = upper.orbital.by_element
            selected = (
                nuclei
                if nuclei is not None
                else lower_elements.keys() | upper_elements.keys()
            )
            if lower.orbital.representation == upper.orbital.representation and all(
                z in lower_elements and lower_elements[z] == upper_elements.get(z)
                for z in selected
            ):
                raise ValueError("a cardinal pair requires distinct orbital bases")
        lo = checked_integer(lower.cardinal, "lower cardinal", low=2, high=100)
        hi = checked_integer(upper.cardinal, "upper cardinal", low=2, high=100)
        if lo >= hi:
            raise ValueError("cardinal numbers must increase")
        if series.extrapolation == "exponential":
            weights = native_cbs_plan(
                _native.load_library(), lo, hi, 1.0, series.power, "exponential"
            ).hf_weights
        else:
            weights = native_cbs_plan(
                _native.load_library(), lo, hi, series.power, 1.0, "highest"
            ).mp2_weights
        weighted.extend(((role, lower, weights[0]), (role, upper, weights[1])))
    return weighted


def _values(term: FocalTerm, shape: tuple[int, ...]) -> tuple[float, np.ndarray]:
    value = float(term.energy)
    arr = np.asarray(term.forces)
    if (
        arr.shape != shape
        or not np.issubdtype(arr.dtype, np.floating)
        or not np.isfinite(arr).all()
        or not math.isfinite(value)
    ):
        raise ValueError(
            "energy and Cartesian forces must be finite, with matching shape"
        )
    return value, np.asarray(arr, dtype=np.float64)


def _assemble(weighted: list[tuple[Role, FocalTerm, float]]) -> FocalResult:
    first = weighted[0][1]
    shape = np.shape(first.forces)
    if len(shape) != 2 or shape[0] == 0 or shape[1] != 3:
        raise ValueError("Cartesian forces require shape (atoms, 3)")
    energies = []
    force_terms = []
    inputs = []
    for role, term, coefficient in weighted:
        if term.role != role or term.surface_id != first.surface_id:
            raise ValueError(
                "focal terms must have the requested role and identical surface identity"
            )
        if not all(
            isinstance(v, str) and v.strip()
            for v in (term.surface_id, term.basis_id, term.series_id)
        ):
            raise ValueError("each term requires a surface, basis and series identity")
        checked_integer(term.cardinal, "cardinal", low=2, high=100)
        value, arr = _values(term, shape)
        energies.append(value * coefficient)
        force_terms.append(arr * coefficient)
        inputs.append((term.role, term.basis_id, term.cardinal, coefficient))
    f = np.sum(force_terms, axis=0)
    e = math.fsum(energies)
    if not math.isfinite(e) or not np.isfinite(f).all():
        raise ValueError("combined energy or force is not finite")
    return FocalResult(e, f, tuple(inputs))


def _alternative_indices(roles: Iterable[Role]) -> dict[TriplesMethod, tuple[int, ...]]:
    roles = tuple(roles)
    return {
        method: tuple(
            i
            for i, role in enumerate(roles)
            if role not in _METHOD_BY_ROLE or role == selected
        )
        for method, selected in dict.fromkeys(
            (_METHOD_BY_ROLE[role], role) for role in roles if role in _METHOD_BY_ROLE
        )
    }


def combine(
    hf_cabs: FocalSeries[FocalTerm],
    correlation: FocalSeries[FocalTerm],
    post_mp2: FocalTerm | FocalSeries[FocalTerm] | None,
    *,
    triples: _TriplesInput[FocalTerm] | None = None,
    f12_doubles: FocalTerm | FocalSeries[FocalTerm] | None = None,
) -> FocalResult | FocalTriplesAlternatives[FocalResult]:
    """Apply fixed coefficients to both E and -dE/dR after the electronic solves.

    Correlation includes ordinary MP2 correlation plus the explicit F12 pair term.
    Set post_mp2=None for HF+CABS plus MP2-F12. Supply f12_doubles to add
    CCSD-F12b minus MP2-F12, optionally followed by conventional triples.
    Supply a combined post_mp2 increment, or supply a ccsd_minus_mp2
    increment together with separate conventional triples. Each increment can
    have its own basis series. CCSD and MP2 must be differenced at matching
    basis and correlation space for each cardinal in their increment.
    Exponential extrapolation is available for the HF plus CABS series.
    All energy and force terms must describe the same ordered geometry.
    """
    weighted = _weighted_terms(
        hf_cabs, correlation, post_mp2, triples, f12_doubles=f12_doubles
    )
    alternatives = _alternative_indices(role for role, _, _ in weighted)
    if len(alternatives) > 1:
        return FocalTriplesAlternatives(
            {
                method: _assemble([weighted[i] for i in selected])
                for method, selected in alternatives.items()
            }
        )
    return _assemble(weighted)


def _hamiltonian(
    weighted: list[tuple[Role, FocalBasis, float]],
    geometry: tuple[Atom, ...],
    charge: int,
    multiplicity: int,
) -> tuple[tuple[int, int, str | None], ...]:
    nuclei = {atom.atomic_number for atom in geometry}
    reference = None
    for role, basis, _ in weighted:
        if not isinstance(basis, FocalBasis):
            raise TypeError("singlepoint requires FocalBasis inputs")
        f12_pair = role in (
            "mp2_f12_correlation",
            "ccsd_f12b_minus_mp2_f12",
            "triples_plus",
            "triples_f12",
        )
        if f12_pair and basis.beta is None:
            raise ValueError("F12 pair correlation requires an explicit beta")
        for name, record, required in (
            ("orbital", basis.orbital, True),
            ("JKFit", basis.jk_fit, True),
            ("MP2Fit", basis.mp2_fit, role != "hf_cabs"),
            ("F12 fit", basis.f12_fit, f12_pair),
            ("CABS", basis.cabs, role == "hf_cabs" or f12_pair),
        ):
            if required and record is None:
                raise ValueError(f"{role} requires an explicit {name} basis")
            if record is not None and nuclei - record.by_element.keys():
                raise ValueError(
                    f"{name} basis {record.name!r} lacks a nucleus in the geometry"
                )
        orbital = basis.orbital.by_element
        state = electron_state(
            geometry, charge=charge, multiplicity=multiplicity, element_metadata=orbital
        )
        hamiltonian = tuple(
            (z, core, canonical_hash(json.loads(data)) if data is not None else None)
            for z, core, data in zip(
                state.nuclear_charges,
                state.ecp_core_electrons,
                (orbital[atom.atomic_number].ecp_data for atom in geometry),
                strict=True,
            )
        )
        if reference is not None and hamiltonian != reference:
            raise ValueError(
                "all focal orbital bases must use the same ECP Hamiltonian"
            )
        reference = hamiltonian
    assert reference is not None
    return reference


def plan_singlepoint(
    atoms: Iterable[Atom | tuple[str | int, Sequence[float]]],
    hf_cabs: FocalSeries[FocalBasis],
    correlation: FocalSeries[FocalBasis],
    post_mp2: FocalBasis | FocalSeries[FocalBasis] | None,
    *,
    root_id: str,
    correlation_space_id: str,
    charge: int = 0,
    multiplicity: int = 1,
    backend: Backend = "cuda",
    triples: _TriplesInput[FocalBasis] | None = None,
    f12_doubles: FocalBasis | FocalSeries[FocalBasis] | None = None,
    protocol_id: str | None = None,
    slater_normalization: SlaterNormalization = DEFAULT_SLATER_FIT_NORMALIZATION,
) -> FocalPlan:
    """Resolve one geometry and basis recipe into independently evaluable requests.

    Positions are in Bohr. Each request specifies its basis records, electronic
    surface, component role and backend. For independently archived returns,
    pass the campaign's immutable method and implementation ID as protocol_id.
    """
    geometry = tuple(Atom.from_value(atom) for atom in atoms)
    if not geometry:
        raise ValueError("at least one atom is required")
    charge = checked_integer(charge, "ionic charge", low=-(2**31))
    multiplicity = checked_integer(multiplicity, "multiplicity", low=1)
    if not all(
        isinstance(x, str) and x.strip() for x in (root_id, correlation_space_id)
    ):
        raise ValueError(
            "a focal calculation requires root and correlation-space identities"
        )
    if backend not in ("cuda", "cpu_reference"):
        raise ValueError("focal backend must be cuda or cpu_reference")
    if protocol_id is not None and (
        not isinstance(protocol_id, str) or not protocol_id.strip()
    ):
        raise ValueError("protocol_id must be a nonempty string when supplied")
    _f12_focal_integral_kernel.slater_normalization_code(slater_normalization)
    weighted = _weighted_terms(
        hf_cabs,
        correlation,
        post_mp2,
        triples,
        f12_doubles=f12_doubles,
        nuclei={atom.atomic_number for atom in geometry},
    )
    hamiltonian = _hamiltonian(weighted, geometry, charge, multiplicity)
    surface_id = canonical_hash(
        {
            "geometry_bohr": [
                (
                    atom.atomic_number,
                    tuple((v if v else 0.0).hex() for v in atom.position),
                )
                for atom in geometry
            ],
            "charge": charge,
            "multiplicity": multiplicity,
            "hamiltonian": hamiltonian,
            "electronic_root": root_id,
            "correlation_space": correlation_space_id,
            "frozen_core_definition_version": _f12_frozen_core.FROZEN_CORE_DEFINITION_VERSION,
            "slater_normalization": slater_normalization,
            **({"protocol_id": protocol_id} if protocol_id is not None else {}),
        }
    )
    steps = []
    for role, basis, weight in weighted:
        request = FocalRequest(
            geometry,
            charge,
            multiplicity,
            root_id,
            correlation_space_id,
            surface_id,
            basis,
            role,
            backend,
            slater_normalization=slater_normalization,
        )
        steps.append((request, weight))
    return FocalPlan(tuple(steps))


def _accepted(request: FocalRequest, evaluation: FocalEvaluation) -> FocalEvaluation:
    if not isinstance(evaluation, FocalEvaluation) or not isinstance(
        evaluation.term, FocalTerm
    ):
        raise TypeError("provider must return a FocalEvaluation with a FocalTerm")
    if evaluation.executed_backend != request.backend:
        raise RuntimeError(f"{request.role} returned a different execution backend")
    if evaluation.converged is not True:
        raise RuntimeError(f"{request.role} did not converge")
    term = evaluation.term
    if (
        term.surface_id != request.surface_id
        or term.basis_id != request.basis.basis_id
        or term.series_id != request.basis.series_id
        or term.role != request.role
        or term.cardinal != request.basis.cardinal
    ):
        raise ValueError(
            "component result does not match its requested surface, role and basis"
        )
    value, forces = _values(term, (len(request.atoms), 3))
    return replace(
        evaluation, term=replace(term, energy=value, forces=forces.copy()),
        telemetry=_correlation_telemetry(request, evaluation.telemetry),
    )


def _correlation_telemetry(
    request: FocalRequest, telemetry: Mapping[str, object], reference: FocalReference | None = None,
) -> dict[str, object]:
    version = _f12_frozen_core.FROZEN_CORE_DEFINITION_VERSION
    if ("frozen_core_definition_version" in telemetry and
            telemetry["frozen_core_definition_version"] != version):
        raise ValueError("component returned a different frozen-core definition version")
    if "correlation_space" in telemetry and telemetry["correlation_space"] != request.correlation_space_id:
        raise ValueError("component returned a different correlation space")
    result = {
        **telemetry,
        "correlation_space": request.correlation_space_id,
        "frozen_core_definition_version": version,
    }
    frame = getattr(reference, "frozen_frame", None)
    if frame is not None:
        result["frozen_occupied_indices"] = tuple(
            channel.indices for channel in frame.channels(request.correlation_space_id)
        )
    if reference is not None:
        scf_diag = _f12_focal_reference.reference_diagnostics(reference)
        for key in (
            "homo_energy_hartree",
            "homo_alpha_hartree",
            "homo_beta_hartree",
            "s_squared",
            "spin_contamination",
        ):
            result.setdefault(key, scf_diag[key])
    return result


@dataclass(frozen=True)
class FocalPlan:
    """Ordered (request, weight) pairs produced by plan_singlepoint()."""

    steps: tuple[tuple[FocalRequest, float], ...]

    def _finish(self, evaluations: tuple[FocalEvaluation, ...]) -> FocalRunResult:
        weighted = [
            (request.role, evaluation.term, weight)
            for (request, weight), evaluation in zip(
                self.steps, evaluations, strict=True
            )
        ]
        result = _assemble(weighted)
        spaces = {request.correlation_space_id for request, _ in self.steps}
        if len(spaces) != 1:
            raise ValueError("Focal valence components must share one correlation space")
        return FocalRunResult(
            result.energy, result.forces, result.weights, evaluations,
            valence_correlation_space=spaces.pop(),
            frozen_core_definition_version=_f12_frozen_core.FROZEN_CORE_DEFINITION_VERSION,
        )

    def _selections(self) -> dict[TriplesMethod, tuple[int, ...]]:
        return _alternative_indices(request.role for request, _ in self.steps)

    def _finish_variants(
        self, evaluations: tuple[FocalEvaluation, ...]
    ) -> FocalRunResult | FocalTriplesAlternatives[FocalRunResult]:
        variants = self._selections()
        if len(variants) <= 1:
            return self._finish(evaluations)
        return FocalTriplesAlternatives(
            {
                method: FocalPlan(tuple(self.steps[i] for i in selected))._finish(
                    tuple(evaluations[i] for i in selected)
                )
                for method, selected in variants.items()
            }
        )

    def collect(
        self, evaluations: Iterable[FocalEvaluation]
    ) -> FocalRunResult | FocalTriplesAlternatives[FocalRunResult]:
        """Validate independently returned components and combine them in recipe order.

        Supply one converged result per role and cardinal from the same method
        and implementation used to plan the campaign.
        """
        requests = {(r.role, r.basis.cardinal): r for r, _ in self.steps}
        received = {}
        for evaluation in evaluations:
            if not isinstance(evaluation, FocalEvaluation) or not isinstance(
                evaluation.term, FocalTerm
            ):
                raise TypeError("expected a FocalEvaluation with a FocalTerm")
            key = evaluation.term.role, evaluation.term.cardinal
            if key not in requests:
                raise ValueError(f"unexpected focal component {key}")
            if key in received:
                raise ValueError(f"duplicate focal component {key}")
            received[key] = _accepted(requests[key], evaluation)
        missing = requests.keys() - received.keys()
        if missing:
            raise ValueError(f"missing focal components: {sorted(missing)}")
        return self._finish_variants(tuple(received[key] for key in requests))


def _prefer_qualified_tplus(
    plan: FocalPlan,
    provider: object,
    triples: _TriplesInput[FocalBasis] | None,
    protocol_id: str | None,
) -> FocalPlan:
    if (
        protocol_id is not None
        or triples is None
        or isinstance(triples, Mapping)
        or not isinstance(provider, MolecularFocalProvider)
        or provider.triples_models is None
        or provider.qualified_tplus is None
        or not any(q.role == "ccsd_f12b_minus_mp2_f12" for q, _ in plan.steps)
    ):
        return plan
    candidate = FocalPlan(
        tuple(
            (
                replace(request, role="triples_plus")
                if request.role == "triples"
                else request,
                weight,
            )
            for request, weight in plan.steps
        )
    )
    plus = [request for request, _ in candidate.steps if request.role == "triples_plus"]
    if all(
        request.basis.cabs is not None
        and request.basis.f12_fit is not None
        and request.basis.beta is not None
        and provider.qualified_tplus(request) is True
        for request in plus
    ):
        nuclei = {atom.atomic_number for atom in plus[0].atoms}
        if all(
            nuclei <= request.basis.cabs.by_element.keys()
            and nuclei <= request.basis.f12_fit.by_element.keys()
            for request in plus
        ):
            return candidate
    return plan


def singlepoint(
    atoms: Iterable[Atom | tuple[str | int, Sequence[float]]],
    hf_cabs: FocalSeries[FocalBasis],
    correlation: FocalSeries[FocalBasis],
    post_mp2: FocalBasis | FocalSeries[FocalBasis] | None,
    *,
    provider: Callable[[FocalRequest], FocalEvaluation],
    root_id: str,
    correlation_space_id: str,
    charge: int = 0,
    multiplicity: int = 1,
    backend: Backend = "cuda",
    triples: _TriplesInput[FocalBasis] | None = None,
    f12_doubles: FocalBasis | FocalSeries[FocalBasis] | None = None,
    protocol_id: str | None = None,
    slater_normalization: SlaterNormalization | None = None,
) -> FocalRunResult | FocalTriplesAlternatives[FocalRunResult]:
    """Evaluate a geometry (Bohr) and compose energies (Eh) and forces (Eh/Bohr).

    Pass post_mp2=None to evaluate only HF+CABS and MP2-F12 correlation.
    Each provider result is checked and copied before the next provider call.
    A triples mapping selects conventional, tplus or f12 contributions,
    each with its own total. New unpinned recipes with a single triples basis
    may prefer tplus when the native provider qualifies the whole recipe.
    """
    if not callable(provider):
        raise TypeError("a focal component provider is required")
    resolved_norm: SlaterNormalization
    if isinstance(provider, MolecularFocalProvider):
        if (
            slater_normalization is not None
            and slater_normalization != provider.slater_normalization
        ):
            raise ValueError(
                f"Requested slater_normalization {slater_normalization!r} disagrees with "
                f"provider.slater_normalization {provider.slater_normalization!r}"
            )
        resolved_norm = provider.slater_normalization
    else:
        resolved_norm = (
            DEFAULT_SLATER_FIT_NORMALIZATION
            if slater_normalization is None
            else slater_normalization
        )
    plan = plan_singlepoint(
        atoms,
        hf_cabs,
        correlation,
        post_mp2,
        root_id=root_id,
        correlation_space_id=correlation_space_id,
        charge=charge,
        multiplicity=multiplicity,
        backend=backend,
        triples=triples,
        f12_doubles=f12_doubles,
        protocol_id=protocol_id,
        slater_normalization=resolved_norm,
    )
    plan = _prefer_qualified_tplus(plan, provider, triples, protocol_id)
    if (
        isinstance(provider, MolecularFocalProvider)
        and provider.high_order is None
        and post_mp2 is None
    ):
        molecular = _molecular_f12_plan(plan, provider, forces=True)
        assert isinstance(molecular, (FocalMolecularResult, FocalTriplesAlternatives))
        return molecular
    evaluations = tuple(
        _accepted(request, provider(request)) for request, _ in plan.steps
    )
    return plan._finish_variants(evaluations)


def _molecular_f12_plan(
    plan: FocalPlan,
    provider: MolecularFocalProvider,
    *,
    forces: bool,
    center: FocalMolecularResult | None = None,
    cross_basis_warm_start: bool = True,
    dual_guess_base: bool = False,
) -> (
    FocalMolecularResult
    | FocalEnergyResult
    | FocalTriplesAlternatives[FocalMolecularResult]
    | FocalTriplesAlternatives[FocalEnergyResult]
):
    """Compose molecular roles and share compatible determinants at one geometry."""
    model_roles = {"triples_plus", "triples_f12"}
    if provider.triples_models is None and any(q.role in model_roles for q, _ in plan.steps):
        raise NotImplementedError(
            "this molecular provider has no native tplus or f12 triples models"
        )
    for req_step, _ in plan.steps:
        if (
            req_step.basis.f12_fit is not None
            and req_step.slater_normalization != provider.slater_normalization
        ):
            raise ValueError(
                f"Plan slater_normalization {req_step.slater_normalization!r} disagrees "
                f"with provider.slater_normalization {provider.slater_normalization!r}"
            )
    by_basis: dict[str, list[FocalRequest]] = {}
    for request, _ in plan.steps:
        by_basis.setdefault(request.basis.basis_id, []).append(request)
    ordered_bases = sorted(
        by_basis.items(),
        key=lambda item: (item[1][0].basis.cardinal, item[0]),
    )
    share_references = provider.reference_seed is None or center is not None
    use_cross_basis = (
        cross_basis_warm_start and center is None and provider.reference_seed is None
    )
    if center is not None:
        provider = replace(
            provider, reference_seed=lambda r: center.references[r.basis.basis_id]
        )
    evaluate_models = provider.triples_models
    builtin_models = getattr(evaluate_models, "__func__", None) is MolecularFocalProvider.default_triples_models
    if builtin_models:
        for req, _ in plan.steps:
            if req.role == "triples_f12":
                provider.check_explicit_triples_scope(req, forces=forces)
    references_by_fit: dict[
        tuple[str, Backend, str, str, tuple[int, int, tuple[int, ...], float] | None],
        FocalReference,
    ] = {}
    roots = {}
    ranks = {}
    energies = {}
    gradients = {}
    triples_meta: dict[tuple[str, Role], FocalTriplesEvaluation] = {}
    doubles_telemetry: dict[tuple[str, Role], dict[str, object]] = {}
    warm_source: tuple[FocalRequest, FocalReference] | None = None
    for identity, requests in ordered_bases:
        roles = {r.role for r in requests}
        share_explicit_parent = builtin_models and not forces and "triples_f12" in roles
        pair = replace(requests[0], role="mp2_f12_correlation")
        reference = None
        low_order = None
        fit_key = None
        if share_references:
            origin = center.references[identity] if center is not None else None
            # A displaced role can reuse a solve only when it tracks the same
            # center determinant with the same occupied-overlap threshold.
            seed_key = (
                (
                    id(origin.reference.coefficients),
                    id(origin.reference.overlap),
                    origin.reference.occupied,
                    origin.minimum_overlap,
                )
                if origin is not None
                else None
            )
            fit_key = (
                pair.surface_id,
                pair.backend,
                pair.basis.orbital.identity,
                pair.basis.jk_fit.identity,
                seed_key,
            )
        expected_rank = center.cabs_ranks.get(identity) if center is not None else None
        if roles & {"mp2_f12_correlation", "ccsd_f12b_minus_mp2_f12"}:
            include_hf_cabs = "hf_cabs" in roles
            pre_ref = None
            if use_cross_basis and (warm_source is not None or dual_guess_base):
                pre_ref = df_reference_warm_started(
                    pair,
                    forces=bool(forces and include_hf_cabs),
                    budget_mib=provider.budget_mib,
                    warm_source=warm_source,
                    dual_guess=bool(dual_guess_base and warm_source is None),
                )
            if forces:
                low_forces = provider.low_order_energy_and_forces(
                    pair, include_hf_cabs=include_hf_cabs, reference=pre_ref
                )
                low = low_forces.energies
                low_order = low_forces
                if include_hf_cabs:
                    gradients[identity, "hf_cabs"] = low_forces.hf_cabs_forces
                gradients[identity, "mp2_f12_correlation"] = (
                    low_forces.mp2_f12_correlation_forces
                )
            else:
                low = provider.low_order_energy(
                    pair,
                    expected_cabs_rank=expected_rank,
                    include_hf_cabs=include_hf_cabs,
                    reference=pre_ref,
                    **(
                        {"include_occupied_partitions": True}
                        if "triples_plus" in roles
                        else {}
                    ),
                )
                low_order = low
                if expected_rank is not None and low.cabs_rank != expected_rank:
                    raise ValueError(
                        "displaced CABS rank differs from the analytic center"
                    )
            reference = low.reference
            ranks[identity] = low.cabs_rank
            if include_hf_cabs:
                energies[identity, "hf_cabs"] = low.hf_cabs_energy
            energies[identity, "mp2_f12_correlation"] = low.mp2_f12_correlation_energy
            if "ccsd_f12b_minus_mp2_f12" in roles and not share_explicit_parent:
                key = identity, "ccsd_f12b_minus_mp2_f12"
                if forces:
                    energies[key], gradients[key] = (
                        provider.f12_doubles_energy_and_forces(
                            pair, low_order=low_forces
                        )
                    )
                else:
                    energies[key] = provider.f12_doubles_energy(
                        pair, low_order=low, expected_cabs_rank=expected_rank
                    )
                cc_tel = provider._pair_source_cache.get("last_ccsdf12b_telemetry")
                if isinstance(cc_tel, Mapping):
                    doubles_telemetry[key] = {
                        k: cc_tel[k]
                        for k in ("t1_diagnostic", "d1_diagnostic", "max_abs_t1", "max_abs_t2")
                        if k in cc_tel
                    }
        elif "hf_cabs" in roles:
            hf = replace(pair, role="hf_cabs")
            if use_cross_basis and (warm_source is not None or dual_guess_base):
                reference = df_reference_warm_started(
                    hf,
                    forces=forces,
                    budget_mib=provider.budget_mib,
                    warm_source=warm_source,
                    dual_guess=bool(dual_guess_base and warm_source is None),
                )
            else:
                reference = df_reference(
                    hf,
                    forces=forces,
                    budget_mib=provider.budget_mib,
                    **provider._seed_options(hf),
                )
            one = one_electron_sources(
                hf,
                library=provider.one_electron_library or provider.shell_library,
                derivatives=forces,
                budget_mib=provider.budget_mib,
            )
            jk = provider._panel(hf, "jk_fit")
            proj = focal_cabs_projector(
                hf,
                one,
                expected_rank=expected_rank,
                relative_cutoff=provider.relative_cutoff,
                library=provider.response_library,
            )
            ranks[identity] = proj.rank
            if forces:
                energies[identity, "hf_cabs"], gradients[identity, "hf_cabs"] = (
                    provider._singles(
                        hf, reference, one, jk, expected_cabs_rank=proj.rank
                    )
                )
            else:
                singles = reference_cabs_singles(
                    hf,
                    reference,
                    one,
                    complement=proj.frame,
                    three_center=jk.data["ao_coulomb"],
                    metric=jk.data["metric"],
                    whitener=jk.whitener,
                    pullback=False,
                    relax=False,
                    run=provider.run,
                    library=provider.response_library,
                    relative_cutoff=provider.relative_cutoff,
                    budget_mib=provider.budget_mib,
                )
                energies[identity, "hf_cabs"] = singles.hf_cabs_energy
        if reference is None:
            shared = references_by_fit.get(fit_key) if fit_key is not None else None
            if shared is None:
                if use_cross_basis and (warm_source is not None or dual_guess_base):
                    reference = df_reference_warm_started(
                        pair,
                        forces=False,
                        budget_mib=provider.budget_mib,
                        warm_source=warm_source,
                        dual_guess=bool(dual_guess_base and warm_source is None),
                    )
                else:
                    reference = df_reference(
                        pair,
                        forces=False,
                        budget_mib=provider.budget_mib,
                        **provider._seed_options(pair),
                    )
            else:
                # The conventional triples role keeps its own correlation fit
                # and basis provenance while using the original SCF determinant.
                reference = replace(shared, basis_id=identity)
        if reference.executed_backend != pair.backend:
            raise RuntimeError(
                "molecular focal reference executed on a different backend"
            )
        if fit_key is not None:
            references_by_fit[fit_key] = reference
        if warm_source is None:
            warm_source = (pair, reference)
        roots[identity] = FocalReferenceSeed(pair, reference)
        if roles & model_roles:
            assert evaluate_models is not None
            selected = tuple(r for r in requests if r.role in _METHOD_BY_ROLE)
            returned = evaluate_models(
                selected,
                reference=reference,
                low_order=low_order,
                forces=forces,
                expected_cabs_rank=expected_rank,
            )
            if set(returned) != {r.role for r in selected}:
                raise ValueError(
                    "native triples results do not match the requested models"
                )
            if share_explicit_parent and "ccsd_f12b_minus_mp2_f12" in roles:
                # The Köhn triples contraction uses the stationary CCSD-F12b parent
                # on this exact determinant, frozen space, fit and CABS frame.
                parent_energy = returned["triples_f12"].telemetry["ccsd_f12b_energy"]
                energies[identity, "ccsd_f12b_minus_mp2_f12"] = (
                    parent_energy - low.mp2_f12_correlation_energy
                )
            for r in selected:
                result = returned[r.role]
                if not isinstance(result, FocalTriplesEvaluation):
                    raise TypeError("expected a FocalTriplesEvaluation")
                if result.executed_backend is None:
                    raise RuntimeError(
                        f"{r.role} callback must report executed_backend; refusing to fabricate "
                        f"{'CUDA' if r.backend == 'cuda' else 'CPU'} provenance"
                    )
                if result.executed_backend != r.backend:
                    raise RuntimeError(f"{r.role} returned a different execution backend")
                if result.converged is not True:
                    raise RuntimeError(f"{r.role} must report successful convergence")
                if not isinstance(result.triples_model_id, str) or not result.triples_model_id.strip():
                    raise ValueError(f"{r.role} callback must report its triples_model_id")
                if center is not None and not any(
                    component.term.basis_id == identity and component.term.role == r.role
                    and component.triples_model_id == result.triples_model_id
                    for component in center.components
                ):
                    raise ValueError(f"{r.role} displaced triples_model_id differs from the center")
                if r.role in model_roles:
                    rank = checked_integer(result.cabs_rank, "triples CABS rank", low=1)
                    for other in (ranks.get(identity), expected_rank):
                        if other is not None and other != rank:
                            raise ValueError(
                                "native triples CABS rank differs from the shared or center rank"
                            )
                    ranks[identity] = rank
                if (result.forces is not None) != forces:
                    raise ValueError(
                        "native triples result has the wrong derivative scope"
                    )
                key = identity, r.role
                energies[key] = result.energy
                triples_meta[key] = result
                if forces:
                    assert result.forces is not None
                    gradients[key] = np.asarray(result.forces).copy()
        elif "triples" in roles:
            triple = replace(pair, role="triples")
            key = identity, "triples"
            telemetry = {}
            # Fewer than three occupied spin orbitals leaves no triples determinants at any geometry.
            if (
                triple.root_id == "rhf"
                and len(reference.occupied) == 1
                and reference.occupied[0] == 1
            ):
                energies[key] = 0.0
                telemetry = {"execution_mode": "empty_triples_space", "forward_w_precision": "n/a",
                             "reverse_w_precision": "n/a"}
                if forces:
                    gradients[key] = np.zeros((len(triple.atoms), 3))
            elif forces:
                energies[key], gradients[key] = provider.triples_energy_and_forces(
                    triple, reference=reference, telemetry=telemetry
                )
            else:
                energies[key] = provider.triples_energy(triple, reference=reference, telemetry=telemetry)
            triples_meta[key] = FocalTriplesEvaluation(
                energies[key], gradients.get(key), executed_backend=reference.executed_backend,
                converged=True, triples_model_id=f"conventional_{triple.root_id}", telemetry=telemetry,
            )
    parts = []
    for request, weight in plan.steps:
        value = float(energies[request.basis.basis_id, request.role])
        if not math.isfinite(value):
            raise RuntimeError(f"nonfinite {request.role} molecular energy")
        meta = triples_meta.get((request.basis.basis_id, request.role))
        raw_tel = (
            meta.telemetry
            if meta is not None
            else doubles_telemetry.get((request.basis.basis_id, request.role), {})
        )
        parts.append(FocalEnergyComponent(
            request, value, weight, (meta.executed_backend if meta is not None else
                                     roots[request.basis.basis_id].reference.executed_backend),
            meta.converged if meta is not None else True,
            meta.triples_model_id if meta is not None else None,
            _correlation_telemetry(
                request, raw_tel,
                roots[request.basis.basis_id].reference,
            ),
        ))
    variants = plan._selections()

    def frames(
        subset: Iterable[tuple[FocalRequest, float]],
    ) -> tuple[dict[str, FocalReferenceSeed], dict[str, int]]:
        subset = tuple(subset)
        bases = {r.basis.basis_id for r, _ in subset}
        complementary = {r.basis.basis_id for r, _ in subset if r.role in _CABS_ROLES}
        return (
            {key: seed for key, seed in roots.items() if key in bases},
            {key: rank for key, rank in ranks.items() if key in complementary},
        )

    if not forces:

        def energy_result(selected: Iterable[int]) -> FocalEnergyResult:
            selected = tuple(selected)
            chosen = tuple(parts[i] for i in selected)
            total = math.fsum(c.energy * c.weight for c in chosen)
            if not math.isfinite(total):
                raise RuntimeError("combined molecular energy is not finite")
            return FocalEnergyResult(
                total, chosen, *frames(plan.steps[i] for i in selected),
                valence_correlation_space=chosen[0].request.correlation_space_id,
                frozen_core_definition_version=_f12_frozen_core.FROZEN_CORE_DEFINITION_VERSION,
            )

        if len(variants) > 1:
            return FocalTriplesAlternatives(
                {
                    method: energy_result(selected)
                    for method, selected in variants.items()
                }
            )
        return energy_result(range(len(parts)))
    evaluated = []
    for part in parts:
        r = part.request
        term = FocalTerm(
            r.surface_id,
            r.basis.series_id,
            r.basis.basis_id,
            r.basis.cardinal,
            r.role,
            part.energy,
            gradients[r.basis.basis_id, r.role],
        )
        meta = triples_meta.get((r.basis.basis_id, r.role))
        if meta is not None:
            evaluated.append(
                _accepted(
                    r,
                    FocalEvaluation(
                        term,
                        part.executed_backend,
                        part.converged,
                        triples_model_id=part.triples_model_id,
                        telemetry=part.telemetry,
                    ),
                )
            )
        else:
            evaluated.append(
                _accepted(r, FocalEvaluation(term, r.backend, True, telemetry=part.telemetry))
            )

    def force_result(selected: Iterable[int]) -> FocalMolecularResult:
        selected = tuple(selected)
        subset = tuple(plan.steps[i] for i in selected)
        result = FocalPlan(subset)._finish(tuple(evaluated[i] for i in selected))
        return FocalMolecularResult(
            result.energy,
            result.forces,
            result.weights,
            result.components,
            *frames(subset),
            valence_correlation_space=result.valence_correlation_space,
            frozen_core_definition_version=result.frozen_core_definition_version,
        )

    if len(variants) > 1:
        return FocalTriplesAlternatives(
            {method: force_result(selected) for method, selected in variants.items()}
        )
    return force_result(range(len(evaluated)))


def _plan_weights(
    steps: Iterable[tuple[FocalRequest, float]],
) -> tuple[tuple[Role, str, int, float], ...]:
    return tuple((q.role, q.basis.basis_id, q.basis.cardinal, w) for q, w in steps)


def _shared_center(
    plan: FocalPlan,
    centers: FocalTriplesAlternatives[FocalMolecularResult],
) -> FocalMolecularResult:
    selections = plan._selections()
    if set(centers.variants) != set(selections):
        raise ValueError(
            "center and displacement must select the same triples alternatives"
        )
    references = {}
    ranks = {}
    for method, indices in selections.items():
        center = centers.variants[method]
        steps = tuple(plan.steps[i] for i in indices)
        if (
            not isinstance(center, FocalMolecularResult)
            or center.weights != _plan_weights(steps)
            or set(center.references) != {q.basis.basis_id for q, _ in steps}
            or set(center.cabs_ranks)
            != {q.basis.basis_id for q, _ in steps if q.role in _CABS_ROLES}
        ):
            raise ValueError(
                "center and displacement must use matching molecular recipes"
            )
        for key, seed in center.references.items():
            if key in references and references[key] is not seed:
                raise ValueError(
                    "triples alternatives must share a determinant at a common basis"
                )
            references[key] = seed
        for key, rank in center.cabs_ranks.items():
            if key in ranks and ranks[key] != rank:
                raise ValueError(
                    "triples alternatives must share CABS ranks at a common basis"
                )
            ranks[key] = rank
    return replace(
        next(iter(centers.variants.values())),
        components=tuple(c for variant in centers.variants.values() for c in variant.components),
        weights=_plan_weights(plan.steps),
        references=references,
        cabs_ranks=ranks,
    )


def singlepoint_energy(
    atoms: Iterable[Atom | tuple[str | int, Sequence[float]]],
    hf_cabs: FocalSeries[FocalBasis],
    correlation: FocalSeries[FocalBasis],
    post_mp2: None = None,
    *,
    provider: MolecularFocalProvider,
    root_id: str,
    correlation_space_id: str,
    charge: int = 0,
    multiplicity: int = 1,
    backend: Backend = "cuda",
    triples: _TriplesInput[FocalBasis] | None = None,
    f12_doubles: FocalBasis | FocalSeries[FocalBasis] | None = None,
    protocol_id: str | None = None,
    slater_normalization: SlaterNormalization | None = None,
    center: FocalMolecularResult
    | FocalTriplesAlternatives[FocalMolecularResult]
    | None = None,
) -> FocalEnergyResult | FocalTriplesAlternatives[FocalEnergyResult]:
    """Evaluate one molecular HF+CABS/MP2-F12 recipe with optional F12 doubles and (T).

    Positions are in Bohr and energies in Hartree. Each compatible basis uses one
    forward-only determinant. Supply the center result for the same single recipe
    or alternatives to track the occupied root and CABS rank.
    """
    if post_mp2 is not None:
        raise ValueError("use f12_doubles for a molecular CCSD-F12b recipe")
    if (
        not isinstance(provider, MolecularFocalProvider)
        or provider.high_order is not None
    ):
        raise ValueError(
            "singlepoint_energy requires the molecular provider's native energy implementations"
        )
    if (
        slater_normalization is not None
        and slater_normalization != provider.slater_normalization
    ):
        raise ValueError(
            f"Requested slater_normalization {slater_normalization!r} disagrees with "
            f"provider.slater_normalization {provider.slater_normalization!r}"
        )
    resolved_norm = provider.slater_normalization
    plan = plan_singlepoint(
        atoms,
        hf_cabs,
        correlation,
        None,
        root_id=root_id,
        correlation_space_id=correlation_space_id,
        charge=charge,
        multiplicity=multiplicity,
        backend=backend,
        triples=triples,
        f12_doubles=f12_doubles,
        protocol_id=protocol_id,
        slater_normalization=resolved_norm,
    )
    plan = _prefer_qualified_tplus(plan, provider, triples, protocol_id)
    if isinstance(center, FocalTriplesAlternatives):
        center = _shared_center(plan, center)
    if center is not None:
        if not isinstance(center, FocalMolecularResult):
            raise TypeError("center must be a molecular focal result")
        cabs_requests = {
            q.basis.basis_id: q for q, _ in plan.steps if q.role in _CABS_ROLES
        }
        if set(center.cabs_ranks) != set(cabs_requests):
            raise ValueError(
                "center CABS ranks must identify every requested complementary basis"
            )
        for identity, q in cabs_requests.items():
            assert q.basis.cabs is not None
            if q.basis.cabs.representation != "spherical":
                raise ValueError("molecular CABS requires a real-spherical basis")
            elements = q.basis.cabs.by_element
            dimension = sum(
                (2 * shell.angular_momentum + 1) * len(shell.coefficients)
                for atom in q.atoms
                for shell in elements[atom.atomic_number].shells
            )
            checked_integer(
                center.cabs_ranks[identity], "center CABS rank", low=1, high=dimension
            )
        if center.weights != _plan_weights(plan.steps):
            raise ValueError(
                "center and displacement must use the same weighted focal recipe"
            )
        bases = {q.basis.basis_id for q, _ in plan.steps}
        if set(center.references) != bases:
            raise ValueError(
                "center and displacement must use the same molecular bases"
            )
        if any(
            not isinstance(seed, FocalReferenceSeed)
            or seed.request.basis.basis_id != identity
            or seed.reference.executed_backend != seed.request.backend
            for identity, seed in center.references.items()
        ):
            raise ValueError("center has an incompatible basis-specific determinant")
        source_atoms = next(iter(center.references.values())).request.atoms
        if tuple(a.atomic_number for a in source_atoms) != tuple(
            a.atomic_number for a in plan.steps[0][0].atoms
        ):
            raise ValueError(
                "center and displacement must have the same ordered nuclei"
            )
        source_plan = plan_singlepoint(
            source_atoms,
            hf_cabs,
            correlation,
            None,
            root_id=root_id,
            correlation_space_id=correlation_space_id,
            charge=charge,
            multiplicity=multiplicity,
            backend=backend,
            triples=triples,
            f12_doubles=f12_doubles,
            protocol_id=protocol_id,
            slater_normalization=resolved_norm,
        )
        if any(
            seed.request.atoms != source_atoms
            or seed.request.surface_id != source_plan.steps[0][0].surface_id
            for seed in center.references.values()
        ):
            raise ValueError(
                "center and displacement must use the same electronic surface and protocol"
            )
    result = _molecular_f12_plan(plan, provider, forces=False, center=center)
    assert isinstance(result, (FocalEnergyResult, FocalTriplesAlternatives))
    return result


@dataclass(frozen=True)
class FocalPointEvaluation:
    """Complete focal evaluation with optional Delta-CV/Delta-SR and zero-reference self-checks."""

    valence: FocalMolecularResult | FocalEnergyResult
    self_check: FocalSelfCheckReport
    quarantined: bool
    self_healed: bool = False
    delta_cv: FocalDeltaCVResult | None = None
    delta_sr: typing.Any | None = None
    total_energy_Eh: float = 0.0
    total_forces_Eh_per_bohr: np.ndarray | None = None


def _self_check_from_valence(
    valence: FocalMolecularResult | FocalEnergyResult,
    *,
    charge: int,
    external_stability: dict[str, typing.Any] | None = None,
) -> FocalSelfCheckReport:
    """Extract per-cardinal energies & SCF/CC diagnostics and run zero-reference gates."""
    refs = valence.references
    hf_by_card: dict[int, float] = {}
    hfc_by_card: dict[int, float] = {}
    mp2_by_card: dict[int, float] = {}
    cc_by_card: dict[int, float] = {}
    ordt_by_card: dict[int, float] = {}
    hfo_by_card: dict[int, float] = {}
    best_scf_diag: dict[str, float | None] = {}
    best_cc_diag: dict[str, float | None] = {}
    n_ve = 0

    for seed in refs.values():
        req = seed.request
        ref = seed.reference
        card = req.basis.cardinal
        is_f12 = req.basis.f12_fit is not None
        if is_f12:
            hf_by_card[card] = float(ref.energy)
        else:
            hfo_by_card[card] = float(ref.energy)
        # Track active valence electron count from the lowest-cardinal reference
        if n_ve == 0:
            occ_pair = (ref.occupied[0], ref.occupied[-1])
            frozen = _f12_frozen_core.resolve_frozen_occupied(req, occ_pair)
            n_ve = max(0, (occ_pair[0] - frozen[0]) + (occ_pair[1] - frozen[1]))
            best_scf_diag = reference_diagnostics(ref)

    for comp in valence.components:
        if isinstance(comp, FocalEvaluation):
            role = comp.term.role
            card = comp.term.cardinal
            val = float(comp.term.energy)
            tel = comp.telemetry
            is_f12 = True
        else:
            role = comp.request.role
            card = comp.request.basis.cardinal
            val = float(comp.energy)
            tel = comp.telemetry
            is_f12 = comp.request.basis.f12_fit is not None
        if role == "hf_cabs":
            hfc_by_card[card] = val
        elif role == "mp2_f12_correlation":
            mp2_by_card[card] = val
        elif role == "ccsd_f12b_minus_mp2_f12":
            cc_by_card[card] = val
        elif role == "triples" and not is_f12:
            ordt_by_card[card] = val
        for k in ("t1_diagnostic", "d1_diagnostic", "max_abs_t1", "max_abs_t2"):
            v = tel.get(k) if isinstance(tel, Mapping) else None
            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                prev = best_cc_diag.get(k)
                best_cc_diag[k] = float(v) if prev is None else max(prev, float(v))

    return evaluate_zero_reference_gates(
        n_valence_electrons=n_ve,
        charge=charge,
        hf_D=hf_by_card.get(2),
        hf_T=hf_by_card.get(3),
        hf_Q=hf_by_card.get(4),
        hf_cabs_D=hfc_by_card.get(2),
        hf_cabs_T=hfc_by_card.get(3),
        hf_cabs_Q=hfc_by_card.get(4),
        mp2_f12_D=mp2_by_card.get(2),
        mp2_f12_T=mp2_by_card.get(3),
        mp2_f12_Q=mp2_by_card.get(4),
        cc_inc_D=cc_by_card.get(2),
        cc_inc_T=cc_by_card.get(3),
        ordT_D=ordt_by_card.get(2),
        ordT_T=ordt_by_card.get(3),
        hf_ord_D=hfo_by_card.get(2),
        hf_ord_T=hfo_by_card.get(3),
        homo_energy_hartree=best_scf_diag.get("homo_energy_hartree"),
        homo_alpha_hartree=best_scf_diag.get("homo_alpha_hartree"),
        homo_beta_hartree=best_scf_diag.get("homo_beta_hartree"),
        s_squared=best_scf_diag.get("s_squared"),
        spin_contamination=best_scf_diag.get("spin_contamination"),
        t1_diagnostic=best_cc_diag.get("t1_diagnostic"),
        d1_diagnostic=best_cc_diag.get("d1_diagnostic"),
        max_abs_t1=best_cc_diag.get("max_abs_t1"),
        max_abs_t2=best_cc_diag.get("max_abs_t2"),
        external_stability=external_stability,
    )


def evaluate_f12_focal_point(
    atoms: Iterable[Atom | tuple[str | int, Sequence[float]]],
    hf_cabs: FocalSeries[FocalBasis],
    correlation: FocalSeries[FocalBasis],
    *,
    provider: MolecularFocalProvider,
    root_id: str,
    correlation_space_id: str = DEFAULT_PRODUCTION_CORRELATION_SPACE,
    charge: int = 0,
    multiplicity: int = 1,
    backend: Backend = "cuda",
    triples: _TriplesInput[FocalBasis] | None = None,
    f12_doubles: FocalBasis | FocalSeries[FocalBasis] | None = None,
    forces: bool = False,
    delta_cv_basis: FocalBasis | None = None,
    delta_sr_bases: tuple[BasisSet, BasisSet] | None = None,
    protocol_id: str | None = None,
    slater_normalization: SlaterNormalization | None = None,
    cross_basis_warm_start: bool = True,
    dual_guess_base: bool = False,
    check_external_stability: bool = False,
    auto_self_heal: bool = True,
) -> FocalPointEvaluation:
    """Evaluate a complete F12 focal point with cross-basis warm-start and self-check gates.

    Solves the lowest-cardinal reference first (with native internal RHF/UHF stability
    verification and downhill restarts), cascades cross-basis occupied-orbital projection
    across higher cardinals, ordinary triples bases, optional Delta-CV, and optional
    Delta-SR, runs all size-intensive zero-reference gates (A/B/C/D), and retries once
    with dual-guess base-cardinal selection when a hard gate triggers.
    """
    resolved_norm = (
        provider.slater_normalization
        if slater_normalization is None
        else slater_normalization
    )
    geometry = tuple(Atom.from_value(a) for a in atoms)
    plan = plan_singlepoint(
        geometry,
        hf_cabs,
        correlation,
        None,
        root_id=root_id,
        correlation_space_id=correlation_space_id,
        charge=charge,
        multiplicity=multiplicity,
        backend=backend,
        triples=triples,
        f12_doubles=f12_doubles,
        protocol_id=protocol_id,
        slater_normalization=resolved_norm,
    )
    plan = _prefer_qualified_tplus(plan, provider, triples, protocol_id)

    def _run_once(use_dual_guess: bool):
        raw_val = _molecular_f12_plan(
            plan,
            provider,
            forces=forces,
            cross_basis_warm_start=cross_basis_warm_start,
            dual_guess_base=use_dual_guess,
        )
        if isinstance(raw_val, FocalTriplesAlternatives):
            val_obj = next(iter(raw_val.variants.values()))
        else:
            val_obj = raw_val
        base_seed = min(
            val_obj.references.values(), key=lambda s: s.request.basis.cardinal
        )
        ext_stab = None
        if check_external_stability and root_id == "rhf" and multiplicity == 1:
            ext_stab = diagnose_rhf_external_stability(
                base_seed.request, base_seed.reference, budget_mib=provider.budget_mib
            )
        report = _self_check_from_valence(
            val_obj, charge=charge, external_stability=ext_stab
        )
        return val_obj, base_seed, report

    valence, base_seed, report = _run_once(dual_guess_base)
    self_healed = False
    if report.quarantined and auto_self_heal and not dual_guess_base:
        retry_val, retry_seed, retry_report = _run_once(True)
        if not retry_report.quarantined or len(retry_report.quarantine_reasons) < len(
            report.quarantine_reasons
        ):
            valence, base_seed, report = retry_val, retry_seed, retry_report
            self_healed = not report.quarantined

    delta_cv_res: FocalDeltaCVResult | None = None
    if delta_cv_basis is not None:
        req_cv = conventional_mp2_request(
            geometry,
            delta_cv_basis,
            root_id=root_id,
            correlation_space_id="cv-active",
            charge=charge,
            multiplicity=multiplicity,
            backend=backend,
            protocol_id=protocol_id,
        )
        req_fc = replace(req_cv, correlation_space_id=correlation_space_id)
        cv_init = None
        if cross_basis_warm_start:
            try:
                cv_init, _ = project_reference_density_across_bases(
                    base_seed.request,
                    base_seed.reference,
                    req_cv,
                    budget_mib=provider.budget_mib,
                )
            except Exception:
                cv_init = None
        if forces:
            delta_cv_res = provider.delta_cv_mp2_energy_and_forces(
                req_cv, req_fc, initial_density=cv_init
            )
        else:
            delta_cv_res = provider.delta_cv_mp2_energy(
                req_cv, req_fc, initial_density=cv_init
            )

    delta_sr_res = None
    if delta_sr_bases is not None:
        from .._x2c1e import evaluate_delta_sr
        from .._x2c1e_device import DeltaSrDevice

        x2c_orb, x2c_jk = delta_sr_bases
        sr_init = None
        if cross_basis_warm_start:
            try:
                sr_basis = FocalBasis(3, "x2c-sr-warmstart", x2c_orb, jk_fit=x2c_jk)
                sr_req = replace(base_seed.request, basis=sr_basis)
                sr_init, _ = project_reference_density_across_bases(
                    base_seed.request,
                    base_seed.reference,
                    sr_req,
                    budget_mib=provider.budget_mib,
                )
            except Exception:
                sr_init = None
        delta_sr_res = evaluate_delta_sr(
            geometry,
            x2c_orb,
            x2c_jk,
            x2c_jk,
            charge=charge,
            multiplicity=multiplicity,
            root_id=root_id,
            mode="dlu1e",
            correlation_space=correlation_space_id,
            forces=forces,
            include_hf_forces=forces,
            backend="cuda" if backend == "cuda" else "cpu",
            device=(
                DeltaSrDevice(
                    provider=provider,
                    focal_backend="cuda",
                    capacity_fallback="cpu",
                    scf_failure="cpu",
                )
                if backend == "cuda"
                else None
            ),
            initial_density=sr_init,
        )

    total_e = float(valence.energy)
    if delta_cv_res is not None:
        total_e += float(delta_cv_res.delta_ordinary_mp2_Eh)
    if delta_sr_res is not None:
        total_e += float(delta_sr_res.delta_sr_mp2)

    total_f = None
    if forces and isinstance(valence, FocalMolecularResult):
        total_f = np.asarray(valence.forces, dtype=np.float64).copy()
        if delta_cv_res is not None and delta_cv_res.delta_forces is not None:
            total_f += np.asarray(delta_cv_res.delta_forces, dtype=np.float64)
        if delta_sr_res is not None and delta_sr_res.delta_forces_mp2 is not None:
            total_f += np.asarray(delta_sr_res.delta_forces_mp2, dtype=np.float64)

    return FocalPointEvaluation(
        valence=valence,
        self_check=report,
        quarantined=report.quarantined,
        self_healed=self_healed,
        delta_cv=delta_cv_res,
        delta_sr=delta_sr_res,
        total_energy_Eh=total_e,
        total_forces_Eh_per_bohr=total_f,
    )

