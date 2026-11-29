"""Orbital-g/auxiliary-h shell-unit contracts checked without a CUDA device."""

from __future__ import annotations

import subprocess
import typing
from itertools import product

import pytest
from generativeqc_compiler.integral.df_rys_shell import (
    RYS_SHELL_CLASSES,
    emit_df_rys_policy_cpp,
    emit_df_rys_shell_cuda,
)
from generativeqc_compiler.integral.df_shell_derivatives import (
    AUXILIARY_G_SHELL_CLASSES,
    SCALAR_DOMAINS,
    SHELL_CLASSES,
    SUPPORTED_SHELL_CLASSES,
    emit_df_shell_derivatives_cuda,
    select_shell_classes,
    shell_scalar_domain,
    shell_schedule,
)
from generativeqc_compiler.integral.df_values import build_df_axis_moment

if typing.TYPE_CHECKING:
    from conftest import NativeCxx

# Public bounds and axis-moment options of the derivative headers emitted for
# each namespace: (maximum orbital l, maximum auxiliary l, options).
DOMAIN_BOUNDS = {
    "generated_df_derivatives": (3, 3, {"internal_derivative": True}),
    "generated_df_auxiliary_g_derivatives": (3, 4, {"auxiliary_g_derivative": True}),
    "generated_df_auxiliary_h_derivatives": (
        4,
        5,
        {"auxiliary_h_derivative": True, "maximum_orbital": 4},
    ),
}


def test_domain_is_orbital_through_g_and_auxiliary_through_h() -> None:
    assert sorted(SUPPORTED_SHELL_CLASSES) == sorted(
        product(range(5), range(5), range(6))
    )
    assert len(set(SUPPORTED_SHELL_CLASSES)) == len(SUPPORTED_SHELL_CLASSES)
    # Existing units keep their registry positions ahead of the extension.
    prefix = SHELL_CLASSES + AUXILIARY_G_SHELL_CLASSES
    assert SUPPORTED_SHELL_CLASSES[: len(prefix)] == prefix


@pytest.mark.parametrize("angular", [(5, 0, 0), (0, 5, 0), (0, 0, 6), (5, 5, 6)])
def test_classes_beyond_the_domain_are_rejected(angular: tuple[int, int, int]) -> None:
    with pytest.raises(ValueError, match="supported orbital s/p/d/f/g"):
        select_shell_classes([angular])


@pytest.mark.parametrize("angular", SUPPORTED_SHELL_CLASSES)
def test_scalar_domain_is_the_narrowest_covering_one_derivative_raise(
    angular: tuple[int, int, int],
) -> None:
    """Every raised orbital power must lie inside the selected generated domain."""
    a, b, c = angular
    names = list(DOMAIN_BOUNDS)
    covering = []
    for name in names:
        orbital, auxiliary, options = DOMAIN_BOUNDS[name]
        if max(a, b) > orbital or c > auxiliary:
            continue
        build_df_axis_moment(a + 1, b, c, **options)
        build_df_axis_moment(a, b + 1, c, **options)
        covering.append(name)
    assert SCALAR_DOMAINS[shell_scalar_domain(angular)] == covering[0]


@pytest.mark.parametrize("angular", SUPPORTED_SHELL_CLASSES)
def test_schedules_fit_portable_shared_storage(angular: tuple[int, int, int]) -> None:
    for variant in range(3):
        schedule = shell_schedule(angular, variant)
        if schedule.dynamic_shared:
            # Opt-in storage holds one cooperative group per workgroup.
            assert schedule.cooperative.groups_per_workgroup == 1
            assert 48 * 1024 < schedule.shared_bytes <= 99 * 1024
            assert shell_scalar_domain(angular) == "h"
        else:
            assert schedule.shared_bytes <= 48 * 1024


@pytest.mark.parametrize("angular", [(4, 0, 0), (0, 0, 5), (4, 4, 5)])
def test_high_angular_units_reject_narrow_lowering(
    angular: tuple[int, int, int],
) -> None:
    emit_df_shell_derivatives_cuda(classes=[angular])
    with pytest.raises(ValueError, match="no FP32 contraction"):
        emit_df_shell_derivatives_cuda(classes=[angular], scalar_type="float")


@pytest.mark.parametrize(
    "classes", [[(0, 0, 0), (4, 0, 0)], [(0, 0, 4), (0, 0, 5)], [(1, 1, 1), (0, 0, 4)]]
)
def test_units_never_mix_scalar_domains(classes: list[tuple[int, int, int]]) -> None:
    with pytest.raises(ValueError, match="scalar geometry domain"):
        emit_df_shell_derivatives_cuda(classes=classes)
    with pytest.raises(ValueError, match="scalar geometry domain"):
        emit_df_rys_shell_cuda(classes=classes)


def test_rys_availability_does_not_alias_high_angular_classes(
    tmp_path: typing.Any, native_cxx: NativeCxx
) -> None:
    """Bits are 16a+4b+c, so a or b = 4 would otherwise alias through-f classes."""
    (tmp_path / "policy.hpp").write_text(emit_df_rys_policy_cpp())
    rows = ",".join(
        f"rys_available<{a},{b},{c}>" for a, b, c in SUPPORTED_SHELL_CLASSES
    )
    source = tmp_path / "probe.cpp"
    source.write_text(
        '#include <cstdio>\n#include "policy.hpp"\n'
        "using namespace generativeqc::scf::generated_df_shell;\n"
        f"int main() {{ const bool rows[]={{{rows}}};\n"
        '  for (bool row : rows) std::printf("%d", row ? 1 : 0); }\n'
    )
    executable = native_cxx.build_executable(
        [source], tmp_path / "probe", compile_args=["-std=c++20", "-I", str(tmp_path)]
    )
    observed = subprocess.run(
        [str(executable)], check=True, capture_output=True, text=True, timeout=10
    ).stdout
    assert observed == "".join(
        "1" if angular in RYS_SHELL_CLASSES else "0"
        for angular in SUPPORTED_SHELL_CLASSES
    )
