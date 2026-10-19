// Operation-only launch adapter for the exact pinned native Marlin kernels.
// No CUDA kernel is compiled here. See marlin_dispatch_source_v336/capture.json.
#include "scalar_type.hpp"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <dlfcn.h>
#include <stdexcept>

using Type = vllm::ScalarType;
struct Config { int k, n, threads; };
using Native = void (*)(const void*, const void*, void*, void*, void*, void*,
    void*, void*, void*, int, int, int, int, void*, const Type&, const Type&,
    const Type&, const Type&, bool, bool, int, int, int, cudaStream_t,
    int, int, int, bool, bool, bool);
using Kernel = void* (*)(Type, Type, Type, Type, int, int, int, bool, bool,
                        int, int, bool, int);
using Valid = bool (*)(const Config&, int, int, int, int, int, int, int,
                       bool, bool, int, int);
static Native native = nullptr;
static Kernel kernel = nullptr;
static Valid valid = nullptr;
static int last_resident_blocks = 0;
static_assert(sizeof(Type) == 12 && alignof(Type) == 4);
static_assert(vllm::kBFloat16.id() == 1125899906909960LL);
static_assert(vllm::kU4B8.id() == 1125899907892224LL);

static void check(cudaError_t code) {
  if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

extern "C" int launch_init(const char* library, char* error, size_t length) {
  try {
    void* handle = dlopen(library, RTLD_NOW | RTLD_NOLOAD);
    if (!handle) throw std::runtime_error(dlerror());
    native = reinterpret_cast<Native>(dlsym(handle,
      "_ZN6marlin9marlin_mmEPKvS1_PvS2_S2_S2_S2_S2_S2_iiiiS2_RKN4vllm10ScalarTypeES6_S6_S6_bbiiiP11CUstream_stiiibbb"));
    kernel = reinterpret_cast<Kernel>(dlsym(handle,
      "_ZN6marlin17get_marlin_kernelEN4vllm10ScalarTypeES1_S1_S1_iiibbiibi"));
    valid = reinterpret_cast<Valid>(dlsym(handle,
      "_ZN6marlin15is_valid_configERKNS_15thread_config_tEiiiiiiibbii"));
    if (!native || !kernel || !valid) throw std::runtime_error("Pinned Marlin symbols missing");
    return 0;
  } catch (const std::exception& exception) {
    std::snprintf(error, length, "%s", exception.what()); return 1;
  }
}

extern "C" int launch_partition(int remaining, int n, int mode,
    int* rows, int* m_blocks, int* blocks_per_sm) {
  if (remaining < 1 || remaining > 8192 || n < 1 || (mode != 1 && mode != 2) ||
      !rows || !m_blocks || !blocks_per_sm) return 1;
  int tile = mode == 2 ? 48 : 64;
  int parallel = std::min(remaining / tile, n <= 4096 ? 128 : 16);
  *rows = parallel ? parallel * tile : remaining;
  *m_blocks = std::min((*rows + 15) / 16, tile / 16);
  *blocks_per_sm = mode == 2 ? 2 : 1;
  return 0;
}

extern "C" int launch_last_resident_blocks() { return last_resident_blocks; }

extern "C" int launch_run(void* a, void* b, void* c, void* temporary,
    void* scales, void* locks, int m, int n, int k, int device, void* stream,
    int sms, int mode, char* error, size_t length) {
  try {
    if (!native || !kernel || !valid || !a || !b || !c || !temporary || !scales || !locks ||
        (m != 128 && m != 8192) ||
        !((k == 1536 && (n == 2560 || n == 5120 || n == 12288 || n == 24576)) ||
          (n == 1536 && (k == 6144 || k == 12288))) ||
        device != 0 || (sms != 128 && sms != 170) || mode < 0 || mode > 2)
      throw std::runtime_error("Outside the bounded E2B projection contract");
    auto cuda_stream = static_cast<cudaStream_t>(stream);
    last_resident_blocks = 0;
    if (mode == 0) {
      native(a, b, c, temporary, nullptr, nullptr, scales, nullptr, nullptr,
          m, n, k, k, locks, vllm::kBFloat16, vllm::kU4B8,
          vllm::kBFloat16, vllm::kBFloat16, false, false, k / 32, 32,
          device, cuda_stream, -1, -1, sms, false, true, false);
      return 0;
    }
    int actual_device, actual_sms, memory;
    check(cudaGetDevice(&actual_device));
    check(cudaDeviceGetAttribute(&actual_sms, cudaDevAttrMultiProcessorCount, device));
    check(cudaDeviceGetAttribute(&memory, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    if (actual_device != device || actual_sms != sms) throw std::runtime_error("CUDA device/SM mismatch");
    Config config{64, 128, 128};
    int shared_limit = mode == 2 ? memory / 2 - 1024 : memory;
    int remaining = m;
    while (remaining) {
      int rows, m_blocks, blocks_per_sm;
      if (launch_partition(remaining, n, mode, &rows, &m_blocks, &blocks_per_sm))
        throw std::runtime_error("Native row partition rejected");
      if (!valid(config, m_blocks, rows, n, k, 4, 32, 0, false, false, 4, shared_limit))
        throw std::runtime_error("Native launch configuration rejected");
      void* function = kernel(vllm::kBFloat16, vllm::kU4B8,
          vllm::kBFloat16, vllm::kBFloat16, m_blocks, config.n / 16,
          config.k / 16, false, false, 2, config.threads, false, 4);
      check(cudaFuncSetAttribute(function, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_limit));
      int resident;
      check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, function, config.threads, shared_limit));
      if (resident < blocks_per_sm) throw std::runtime_error("Requested CTA residency is unavailable");
      if (!last_resident_blocks || resident < last_resident_blocks) last_resident_blocks = resident;
      void* bias = nullptr; void* a_scales = nullptr; void* global_scale = nullptr; void* zeros = nullptr;
      bool has_bias = false, atomic = false, fp32 = true;
      void* arguments[] = {&a, &b, &c, &temporary, &bias, &a_scales, &scales,
          &global_scale, &zeros, &rows, &n, &k, &k, &locks, &has_bias, &atomic, &fp32, &shared_limit};
      check(cudaLaunchKernel(function, dim3(sms * blocks_per_sm), dim3(config.threads), arguments, shared_limit, cuda_stream));
      a = static_cast<char*>(a) + static_cast<size_t>(rows) * k * 2;
      c = static_cast<char*>(c) + static_cast<size_t>(rows) * n * 2;
      remaining -= rows;
    }
    return 0;
  } catch (const std::exception& exception) {
    std::snprintf(error, length, "%s", exception.what()); return 1;
  }
}
