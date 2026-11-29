#pragma once

#include <cuda_runtime_api.h>

#include "runtime/cuda_target_info.hpp"

namespace generativeqc::runtime {

/** Query the resource facts used by native contexts and compiler profiles.
 *
 * Every call reads the currently visible device. No ordinal/resource cache is
 * retained across context owners. On NVIDIA/Linux, selected runtime attributes
 * and optional driver name/memory queries avoid expensive unrelated properties.
 * Providers without that complete route retain cudaGetDeviceProperties.
 * Failure clears both outputs; callers never receive a partially qualified GPU.
 */
cudaError_t cuda_device_facts(int device, CudaTargetInfo& target, char (&name)[256]) noexcept;

/** Raise the current CUDA context's stack floor without lowering a live owner's
 * requirement. Serialize native owners' read/raise transactions; CUDA's limit
 * is context-wide, so independent get/set calls can race across host threads.
 * No device selection or context-limit cache is retained. Each successful
 * request also becomes a process-wide explicit floor below which
 * CudaStackGrowthScope never releases, on any device. */
cudaError_t cuda_ensure_stack_limit(std::size_t minimum_bytes);

/** Bound the driver's launch-time stack growth to one large-frame operation.
 *
 * CUDA raises the context-wide per-thread stack limit at launch to a kernel's
 * static frame and never lowers it; its backing, (limit - 1 KiB) x resident
 * threads, stays reserved for the context's lifetime (about 8 GiB on an A100
 * after a 39 KiB frame). Construct and release on the device that runs the
 * operation. release() lowers the limit to the larger of its entry value and
 * every explicit cuda_ensure_stack_limit floor, never raises it, and reports a
 * failed entry read. Lowering blocks until preceding device work completes and
 * later launches regrow the limit on demand, so it never makes a launch
 * invalid. The destructor releases and discards errors. */
class CudaStackGrowthScope {
 public:
  CudaStackGrowthScope() noexcept;
  ~CudaStackGrowthScope();
  CudaStackGrowthScope(const CudaStackGrowthScope&) = delete;
  CudaStackGrowthScope& operator=(const CudaStackGrowthScope&) = delete;
  cudaError_t release() noexcept;

 private:
  std::size_t entry_bytes_{};
  cudaError_t entry_status_{};
  bool active_{};
};

}  // namespace generativeqc::runtime
