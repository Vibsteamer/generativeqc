"""Release launch-time CUDA stack growth without lowering explicit owners' floors.

The production runtime translation unit is compiled against a stub CUDA runtime
whose context-wide stack limit models the driver: a launch raises it to the
kernel's static frame and never lowers it.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from conftest import NativeCxx

ROOT = Path(__file__).resolve().parents[2]

HEADER = r"""
#pragma once
#include <cstddef>
using cudaError_t = int;
constexpr int cudaSuccess=0, cudaErrorInvalidValue=1, cudaErrorNotSupported=801;
enum cudaDeviceAttr {
  cudaDevAttrComputeCapabilityMajor, cudaDevAttrComputeCapabilityMinor,
  cudaDevAttrWarpSize, cudaDevAttrMaxThreadsPerBlock, cudaDevAttrMaxThreadsPerMultiProcessor,
  cudaDevAttrMaxBlocksPerMultiprocessor, cudaDevAttrMaxRegistersPerMultiprocessor,
  cudaDevAttrMaxSharedMemoryPerBlock, cudaDevAttrMaxSharedMemoryPerBlockOptin,
  cudaDevAttrMaxSharedMemoryPerMultiprocessor, cudaDevAttrMultiProcessorCount,
  cudaDevAttrSingleToDoublePrecisionPerfRatio, cudaDevAttrClockRate,
  cudaDevAttrMemoryClockRate, cudaDevAttrGlobalMemoryBusWidth
};
struct cudaDeviceProp {
  char name[256]{};
  int major{},minor{},warpSize{},maxThreadsPerBlock{},maxThreadsPerMultiProcessor{};
  int maxBlocksPerMultiProcessor{},regsPerMultiprocessor{},multiProcessorCount{};
  std::size_t sharedMemPerBlock{},sharedMemPerBlockOptin{},sharedMemPerMultiprocessor{};
  std::size_t totalGlobalMem{};
  int singleToDoublePrecisionPerfRatio{},clockRate{},memoryClockRate{},memoryBusWidth{};
};
cudaError_t cudaDeviceGetAttribute(int*,cudaDeviceAttr,int);
cudaError_t cudaGetDeviceProperties(cudaDeviceProp*,int);
cudaError_t cudaPeekAtLastError();
cudaError_t cudaGetLastError();
constexpr int cudaLimitStackSize=0;
cudaError_t cudaDeviceGetLimit(std::size_t*,int);
cudaError_t cudaDeviceSetLimit(int,std::size_t);
cudaError_t cudaRuntimeGetVersion(int*);
"""

DRIVER_HEADER = r"""
#pragma once
using CUresult = int;
using CUdevice = int;
using CUcontext = struct CUctx_st*;
struct CUuuid { char bytes[16]; };
CUresult cuCtxGetCurrent(CUcontext*);
CUresult cuCtxGetId(CUcontext,unsigned long long*);
CUresult cuCtxGetDevice(CUdevice*);
CUresult cuDeviceGetUuid_v2(CUuuid*,CUdevice);
CUresult cuDriverGetVersion(int*);
"""

HARNESS = r"""
#include "runtime/cuda_device_facts.hpp"
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <thread>
using namespace generativeqc::runtime;
constexpr std::size_t kDefault = 1024, kDualFrame = 39344;
std::atomic<std::size_t> stack_bytes{kDefault};
std::atomic<int> gets{0}, sets{0}, get_error{0}, set_error{0};
std::atomic<bool> slow_read_done{false};
thread_local bool slow_read = false;
cudaError_t cudaDeviceGetLimit(std::size_t* output, int limit) {
  assert(limit == cudaLimitStackSize);
  ++gets;
  if (get_error) return get_error;
  *output = stack_bytes.load();
  if (slow_read) {
    slow_read_done = true;
    // Open a read/write window for a peer that is not serialized with us.
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  return cudaSuccess;
}
cudaError_t cudaDeviceSetLimit(int limit, std::size_t value) {
  assert(limit == cudaLimitStackSize);
  ++sets;
  if (set_error) return set_error;
  stack_bytes = value;
  return cudaSuccess;
}
cudaError_t cudaDeviceGetAttribute(int*, cudaDeviceAttr, int) { return cudaErrorNotSupported; }
cudaError_t cudaGetDeviceProperties(cudaDeviceProp*, int) { return cudaErrorNotSupported; }
cudaError_t cudaPeekAtLastError() { return cudaSuccess; }
cudaError_t cudaGetLastError() { return cudaSuccess; }
// The driver's launch-time growth: up to the static frame, never down.
void launch(std::size_t frame) {
  std::size_t current = stack_bytes.load();
  while (current < frame && !stack_bytes.compare_exchange_weak(current, frame)) {}
}
void wait_for_slow_read() {
  while (!slow_read_done.load()) std::this_thread::yield();
}

int main(int argc, char** argv) {
  assert(argc == 2);
  const int mode = std::atoi(argv[1]);
  if (mode == 0) {
    {
      CudaStackGrowthScope scope;
      launch(kDualFrame);
      assert(scope.release() == cudaSuccess && stack_bytes == kDefault && sets == 1);
      assert(scope.release() == cudaSuccess && sets == 1);
    }
    assert(sets == 1);
    { CudaStackGrowthScope scope; }
    assert(sets == 1 && stack_bytes == kDefault);
    { CudaStackGrowthScope scope; launch(kDualFrame); }
    assert(stack_bytes == kDefault && sets == 2);
    // A larger entry limit is neither lowered nor raised.
    stack_bytes = 65536;
    {
      CudaStackGrowthScope scope;
      launch(kDualFrame);
      assert(scope.release() == cudaSuccess);
    }
    assert(stack_bytes == 65536 && sets == 2);
    // Nested growth unwinds to each scope's own entry limit.
    stack_bytes = kDefault;
    {
      CudaStackGrowthScope outer;
      launch(16384);
      {
        CudaStackGrowthScope inner;
        launch(kDualFrame);
      }
      assert(stack_bytes == 16384);
    }
    assert(stack_bytes == kDefault);
    return 0;
  }
  if (mode == 1) {
    {
      CudaStackGrowthScope scope;
      launch(kDualFrame);
      // Already satisfied by the transient growth, but still this owner's floor.
      assert(cuda_ensure_stack_limit(16384) == cudaSuccess && stack_bytes == kDualFrame);
      assert(scope.release() == cudaSuccess && stack_bytes == 16384);
    }
    // The floor is process-wide: a fresh context is never released below it.
    stack_bytes = kDefault;
    {
      CudaStackGrowthScope scope;
      launch(kDualFrame);
      assert(scope.release() == cudaSuccess && stack_bytes == 16384);
    }
    // A larger owner request leaves nothing to release.
    assert(cuda_ensure_stack_limit(65536) == cudaSuccess && stack_bytes == 65536);
    const int before = sets;
    {
      CudaStackGrowthScope scope;
      launch(kDualFrame);
      assert(scope.release() == cudaSuccess);
    }
    assert(stack_bytes == 65536 && sets == before);
    return 0;
  }
  if (mode == 2) {
    get_error = 77;
    {
      CudaStackGrowthScope scope;
      get_error = 0;
      launch(kDualFrame);
      // An unknown entry limit is reported, and nothing is guessed or lowered.
      assert(scope.release() == 77 && stack_bytes == kDualFrame && sets == 0);
      assert(scope.release() == cudaSuccess && sets == 0);
    }
    assert(stack_bytes == kDualFrame && sets == 0);
    stack_bytes = kDefault;
    // A failed owner request is not recorded as a floor.
    set_error = 88;
    assert(cuda_ensure_stack_limit(16384) == 88);
    set_error = 0;
    {
      CudaStackGrowthScope scope;
      launch(kDualFrame);
      get_error = 79;
      assert(scope.release() == 79 && stack_bytes == kDualFrame);
      get_error = 0;
    }
    assert(stack_bytes == kDualFrame);
    stack_bytes = kDefault;
    {
      CudaStackGrowthScope scope;
      launch(kDualFrame);
      set_error = 89;
      assert(scope.release() == 89 && stack_bytes == kDualFrame);
      set_error = 0;
    }
    stack_bytes = kDefault;
    {
      CudaStackGrowthScope scope;
      launch(kDualFrame);
      assert(scope.release() == cudaSuccess && stack_bytes == kDefault);
    }
    return 0;
  }
  if (mode == 3) {
    // A release that has read the grown limit must not undo a concurrent raise.
    CudaStackGrowthScope scope;
    launch(kDualFrame);
    std::thread releaser([&] {
      slow_read = true;
      assert(scope.release() == cudaSuccess);
    });
    std::thread owner([] {
      wait_for_slow_read();
      assert(cuda_ensure_stack_limit(65536) == cudaSuccess);
    });
    releaser.join();
    owner.join();
    assert(stack_bytes == 65536);
    return 0;
  }
  if (mode == 4) {
    // An owner satisfied by the transient growth keeps its floor even when the
    // release is requested while the owner is still inside its transaction.
    CudaStackGrowthScope scope;
    launch(kDualFrame);
    std::thread owner([] {
      slow_read = true;
      assert(cuda_ensure_stack_limit(16384) == cudaSuccess);
    });
    std::thread releaser([&] {
      wait_for_slow_read();
      assert(scope.release() == cudaSuccess);
    });
    owner.join();
    releaser.join();
    assert(stack_bytes == 16384);
    return 0;
  }
  return 2;
}
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="ELF loader gate")
def test_stack_growth_scope_releases_growth_above_entry_and_floors(
    tmp_path: Path, required_native_cxx: NativeCxx
) -> None:
    (tmp_path / "cuda_runtime_api.h").write_text(HEADER)
    (tmp_path / "cuda.h").write_text(DRIVER_HEADER)
    source = tmp_path / "scope.cpp"
    source.write_text(HARNESS)
    binary = required_native_cxx.build_executable(
        [source, ROOT / "src/runtime/cuda_device_facts.cpp"],
        tmp_path / "scope",
        compile_args=[
            "-std=c++20",
            "-O2",
            "-I" + str(tmp_path),
            "-I" + str(ROOT / "src"),
            "-DGENERATIVEQC_CUDA_PROVIDER_CUMETAL=0",
        ],
        link_args=["-ldl", "-pthread"],
        compile_timeout=60,
    )
    for mode in range(5):
        subprocess.run([str(binary), str(mode)], check=True, timeout=10)
