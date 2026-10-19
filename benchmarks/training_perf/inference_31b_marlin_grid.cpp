// Private host-only adapter to the installed Marlin CUDA implementation.
// No device code, device-property overrides, or changes to precision flags.
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include "core/scalar_type.hpp"

namespace marlin {
void marlin_mm(const void*, const void*, void*, void*, void*, void*, void*,
               void*, void*, int, int, int, int, void*,
               vllm::ScalarType const&, vllm::ScalarType const&,
               vllm::ScalarType const&, vllm::ScalarType const&,
               bool, bool, int, int, int, cudaStream_t, int, int, int,
               bool, bool, bool);
}

extern "C" int64_t scalar_id_roundtrip(int64_t value) {
  return vllm::ScalarType::from_id(value).id();
}

extern "C" int marlin_grid(const char* library, const void* a, const void* b,
    void* c, void* temporary, void* scales, void* locks, int m, int n, int k,
    int device, void* stream, int sms, char* error, size_t error_size) noexcept {
  try {
    if (m <= 0 || n != 5376 || k != 21504 || sms <= 0)
      throw std::invalid_argument("Only the declared down-projection is supported");
    // Keep the original extension loaded for the lifetime of this process.
    static void* handle = dlopen(library, RTLD_NOW | RTLD_LOCAL);
    if (!handle) throw std::runtime_error(dlerror());
    static auto function = reinterpret_cast<decltype(&marlin::marlin_mm)>(dlsym(
        handle, "_ZN6marlin9marlin_mmEPKvS1_PvS2_S2_S2_S2_S2_S2_iiiiS2_RKN4vllm10ScalarTypeES6_S6_S6_bbiiiP11CUstream_stiiibbb"));
    if (!function) throw std::runtime_error("Pinned native Marlin symbol missing");
    function(a, b, c, temporary, nullptr, nullptr, scales, nullptr, nullptr,
        m, n, k, k, locks, vllm::kBFloat16, vllm::kU4B8,
        vllm::kBFloat16, vllm::kBFloat16, false, false, k / 32, 32,
        device, reinterpret_cast<cudaStream_t>(stream), -1, -1, sms,
        false, true, false);
    return 0;
  } catch (const std::exception& exception) {
    std::snprintf(error, error_size, "%s", exception.what());
  } catch (...) {
    std::snprintf(error, error_size, "Unknown native Marlin exception");
  }
  return 1;
}
