// Operation-only bulk-copy prototype. Native Marlin arithmetic is retained in
// the generated Apache-licensed header; see marlin_bulk_v380/transport.patch.
#define MARLIN_NAMESPACE_NAME marlin_bulk_v380
#include "marlin_bulk_template.h"
#include <cstdio>
#include <dlfcn.h>
#include <stdexcept>

static int resident_blocks = 0;
static constexpr int dynamic_bytes = 96 * 1024;

static void check(cudaError_t code) {
  if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

extern "C" int launch_init(const char* library, char* error, size_t length) {
  if (dlopen(library, RTLD_NOW | RTLD_NOLOAD)) return 0;
  std::snprintf(error, length, "%s", dlerror());
  return 1;
}

extern "C" int launch_last_resident_blocks() { return resident_blocks; }

template <bool bulk>
static void launch(const int4* a, const int4* b, int4* c, int4* temporary,
    const int4* scales, int* locks, int m, int n, int k, int sms, cudaStream_t stream) {
  auto function = marlin_bulk_v380::MarlinBulk<vllm::kBFloat16.id(), vllm::kU4B8.id(),
      vllm::kBFloat16.id(), vllm::kBFloat16.id(), 256, 4, 16, 4, false, 4, 2, false, bulk>;
  check(cudaFuncSetAttribute(function, cudaFuncAttributeMaxDynamicSharedMemorySize, dynamic_bytes));
  check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident_blocks, function, 256, dynamic_bytes));
  if (resident_blocks < 1) throw std::runtime_error("No resident CTA");
  while (m) {
    int rows = m > 1024 ? 1024 : m;
    function<<<sms, 256, dynamic_bytes, stream>>>(a, b, c, temporary, nullptr, nullptr,
        scales, nullptr, nullptr, rows, n, k, k, locks, false, false, true, dynamic_bytes);
    check(cudaGetLastError());
    a += static_cast<size_t>(rows) * k / 8;
    c += static_cast<size_t>(rows) * n / 8;
    m -= rows;
  }
}

extern "C" int launch_run(void* a, void* b, void* c, void* temporary,
    void* scales, void* locks, int m, int n, int k, int device, void* stream,
    int sms, int mode, char* error, size_t length) {
  try {
    if (!a || !b || !c || !temporary || !scales || !locks || device != 0 || sms != 170 ||
        (mode != 0 && mode != 1) || (m != 128 && m != 8192) ||
        !((k == 1536 && (n == 2560 || n == 5120 || n == 12288 || n == 24576)) ||
          (n == 1536 && (k == 6144 || k == 12288))))
      throw std::runtime_error("Outside bounded SM120/BF16/W4/group32 operation contract");
    int actual, major, actual_sms;
    check(cudaGetDevice(&actual));
    check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    check(cudaDeviceGetAttribute(&actual_sms, cudaDevAttrMultiProcessorCount, device));
    if (actual != 0 || major != 12 || actual_sms != 170) throw std::runtime_error("Require original leased RTX5090");
    auto run = mode == 1 ? launch<true> : launch<false>;
    run(static_cast<int4*>(a), static_cast<int4*>(b), static_cast<int4*>(c),
        static_cast<int4*>(temporary), static_cast<int4*>(scales), static_cast<int*>(locks),
        m, n, k, sms, static_cast<cudaStream_t>(stream));
    return 0;
  } catch (const std::exception& exception) {
    std::snprintf(error, length, "%s", exception.what());
    return 1;
  }
}
