"""Execute the pair-response cuBLAS workspace ownership against injected failures.

The probe compiles the production device-budget meter and cuBLAS guard from
f12_mp2_pair_response_cuda.cu with stub CUDA and cuBLAS entry points. Real-device
parity, exact-fit budgets and endpoint timing are qualified separately on GPUs.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from conftest import NativeCxx

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src/posthf/f12/f12_mp2_pair_response_cuda.cu"


def _definition(source: str, marker: str, *, terminator: str = "") -> str:
    """Extract the current production definition starting at marker."""
    start = source.index(marker)
    opening = source.index("{", start)
    depth = 0
    for position in range(opening, len(source)):
        depth += (source[position] == "{") - (source[position] == "}")
        if depth == 0:
            return source[start : position + 1] + terminator
    raise AssertionError(f"unterminated production definition: {marker}")


def _line(source: str, marker: str) -> str:
    start = source.index(marker)
    return source[start : source.index("\n", start)]


_STUBS = r"""
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <initializer_list>
#include <string>
#include <vector>
using cudaError_t = int;
constexpr int cudaSuccess = 0, cudaErrorMemoryAllocation = 2;
using cublasHandle_t = void*;
using cublasStatus_t = int;
constexpr int CUBLAS_STATUS_SUCCESS = 0, CUBLAS_STATUS_ALLOC_FAILED = 3,
              CUBLAS_STATUS_INVALID_VALUE = 7;
struct Event { std::string call; const void* pointer; std::size_t bytes; };
std::vector<Event> events;
int create_status = CUBLAS_STATUS_SUCCESS, malloc_status = cudaSuccess,
    workspace_status = CUBLAS_STATUS_SUCCESS;
int handle_token = 0;
cublasStatus_t cublasCreate(cublasHandle_t* handle) {
  events.push_back({"create", nullptr, 0});
  if (create_status != CUBLAS_STATUS_SUCCESS) return create_status;
  *handle = &handle_token;
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasDestroy(cublasHandle_t handle) {
  events.push_back({"destroy", handle, 0});
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasSetWorkspace(cublasHandle_t handle, void* pointer, std::size_t bytes) {
  events.push_back({handle == &handle_token ? "workspace" : "workspace-bad-handle", pointer, bytes});
  return workspace_status;
}
template <class T> cudaError_t cudaMalloc(T** pointer, std::size_t bytes) {
  if (malloc_status != cudaSuccess) {
    events.push_back({"malloc-failed", nullptr, bytes});
    return malloc_status;
  }
  *pointer = static_cast<T*>(std::malloc(bytes));
  events.push_back({"malloc", *pointer, bytes});
  return cudaSuccess;
}
cudaError_t cudaFree(void* pointer) {
  events.push_back({"free", pointer, 0});
  std::free(pointer);
  return cudaSuccess;
}
"""

_SCENARIOS = r"""
int failures = 0;
void require(bool value, const char* what) {
  if (!value) { std::fprintf(stderr, "FAILED: %s\n", what); ++failures; }
}
bool sequence(std::initializer_list<const char*> calls) {
  if (events.size() != calls.size()) return false;
  std::size_t index = 0;
  for (const char* call : calls) if (events[index++].call != call) return false;
  return true;
}
void reset(int create = CUBLAS_STATUS_SUCCESS, int memory = cudaSuccess,
           int workspace = CUBLAS_STATUS_SUCCESS) {
  events.clear();
  create_status = create; malloc_status = memory; workspace_status = workspace;
}
constexpr Size MiB = Size(1) << 20;

int main() {
  require(kCublasWorkspaceBytes >= 4 * MiB, "the cuBLAS pool is at least 4 MiB");
  require(cublas_planning_budget(64 * MiB) == 64 * MiB - kCublasWorkspaceBytes,
          "planning budget excludes the pool");
  require(cublas_planning_budget(0) == kDefaultDeviceWorkspaceBytes - kCublasWorkspaceBytes,
          "the default budget is charged too");
  require(cublas_planning_budget(kCublasWorkspaceBytes) == 0, "an exact pool budget plans nothing");
  require(cublas_planning_budget(kCublasWorkspaceBytes - 1) == 0, "a short budget plans nothing");

  {  // Success: the pool is metered, bound to the handle, and freed after the handle.
    reset();
    DeviceWorkspace workspace(64 * MiB);
    const void* pool = nullptr;
    {
      CublasGuard guard;
      require(guard.init() == CUBLAS_STATUS_SUCCESS, "init succeeds");
      require(sequence({"create", "malloc", "workspace"}), "create, allocate, bind");
      pool = events[1].pointer;
      require(events[1].bytes == kCublasWorkspaceBytes, "allocates exactly the pool");
      require(events[2].pointer == pool && events[2].bytes == kCublasWorkspaceBytes,
              "binds the allocated pool and its size");
      require(workspace.available == cublas_planning_budget(64 * MiB), "pool charged to budget");
      WorkspaceBuffer<unsigned char> rest;
      require(rest.alloc(cublas_planning_budget(64 * MiB)) == cudaSuccess,
              "the planning budget fits exactly beside the pool");
      bool exceeded = false;
      WorkspaceBuffer<unsigned char> extra;
      try { (void)extra.alloc(1); } catch (const DeviceBudgetExceeded&) { exceeded = true; }
      require(exceeded, "one byte past the planning budget is refused");
    }
    require(sequence({"create", "malloc", "workspace", "malloc", "free", "destroy", "free"}),
            "locals release in reverse order");
    require(events.size() == 7 && events[6].pointer == pool,
            "the handle is destroyed before its pool is freed");
    require(workspace.available == 64 * MiB, "budget restored after the guard");
  }
  {  // Exactly the pool: the handle still gets its workspace and nothing else fits.
    reset();
    DeviceWorkspace workspace(kCublasWorkspaceBytes);
    CublasGuard guard;
    require(guard.init() == CUBLAS_STATUS_SUCCESS, "an exact pool budget initializes");
    require(workspace.available == 0, "an exact pool budget leaves nothing");
  }
  {  // Below the pool: refused before any device allocation; the handle is released.
    reset();
    DeviceWorkspace workspace(kCublasWorkspaceBytes - 1);
    bool exceeded = false;
    {
      CublasGuard guard;
      try { (void)guard.init(); } catch (const DeviceBudgetExceeded&) { exceeded = true; }
    }
    require(exceeded, "a budget below the pool is refused");
    require(sequence({"create", "destroy"}), "no allocation or binding below the pool");
    require(workspace.available == kCublasWorkspaceBytes - 1, "short budget unchanged");
  }
  {  // cublasCreate failure: no allocation and no destroy of an absent handle.
    reset(CUBLAS_STATUS_ALLOC_FAILED);
    DeviceWorkspace workspace(64 * MiB);
    {
      CublasGuard guard;
      require(guard.init() == CUBLAS_STATUS_ALLOC_FAILED, "create failure is returned");
    }
    require(sequence({"create"}), "create failure touches nothing else");
    require(workspace.available == 64 * MiB, "create failure charges nothing");
  }
  {  // Device allocation failure: reported as a cuBLAS allocation failure, nothing bound.
    reset(CUBLAS_STATUS_SUCCESS, cudaErrorMemoryAllocation);
    DeviceWorkspace workspace(64 * MiB);
    {
      CublasGuard guard;
      require(guard.init() == CUBLAS_STATUS_ALLOC_FAILED, "allocation failure is reported");
      require(workspace.available == 64 * MiB, "a failed allocation charges nothing");
    }
    require(sequence({"create", "malloc-failed", "destroy"}), "no binding after a failed allocation");
  }
  {  // Binding failure: returned, and the pool is still released after the handle.
    reset(CUBLAS_STATUS_SUCCESS, cudaSuccess, CUBLAS_STATUS_INVALID_VALUE);
    DeviceWorkspace workspace(64 * MiB);
    {
      CublasGuard guard;
      require(guard.init() == CUBLAS_STATUS_INVALID_VALUE, "binding failure is returned");
    }
    require(sequence({"create", "malloc", "workspace", "destroy", "free"}),
            "binding failure still destroys then frees");
    require(workspace.available == 64 * MiB, "binding failure restores the budget");
  }
  return failures == 0 ? 0 : 17;
}
"""


def test_pair_response_cublas_pool_is_budgeted_bound_and_released(
    tmp_path: Path, required_native_cxx: NativeCxx
) -> None:
    production = SOURCE.read_text()
    probe = tmp_path / "pair_response_cublas_workspace.cpp"
    probe.write_text(
        _STUBS
        + "namespace {\n"
        + _line(production, "using Size = ")
        + "\n"
        + _line(production, "constexpr Size kDefaultDeviceWorkspaceBytes")
        + "\n"
        + _definition(production, "inline Size effective_device_budget(")
        + "\n"
        + _line(production, "constexpr Size kCublasWorkspaceBytes")
        + "\n"
        + _definition(production, "inline Size cublas_planning_budget(")
        + "\n"
        + _definition(production, "struct DeviceBudgetExceeded", terminator=";")
        + "\n"
        + _definition(production, "struct DeviceWorkspace {", terminator=";")
        + "\n"
        + _line(production, "thread_local DeviceWorkspace* DeviceWorkspace::current")
        + "\n"
        + _definition(production, "template <typename T> struct WorkspaceBuffer {", terminator=";")
        + "\n"
        + _definition(production, "struct CublasGuard {", terminator=";")
        + "\n}\n"
        + _SCENARIOS
    )
    executable = tmp_path / "pair_response_cublas_workspace"
    required_native_cxx.build_executable(
        [probe], executable, compile_args=["-std=c++20", "-Wall", "-Wextra", "-Werror"]
    )
    result = subprocess.run(
        [str(executable)], check=False, capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stderr
