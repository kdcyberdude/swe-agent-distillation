// Diagnostic adapter for the pinned binary's existing host dispatcher.
// No CUDA kernel is built here. Keep this outside training until qualified.
#include "scalar_type.hpp"
#include <cstddef>
#include <cstdio>
#include <dlfcn.h>
#include <stdexcept>

struct CUstream_st;
using Type = vllm::ScalarType;
using Dispatcher = void (*)(const void*, const void*, void*, void*, void*, void*,
    void*, void*, void*, int, int, int, int, void*, const Type&, const Type&,
    const Type&, const Type&, bool, bool, int, int, int, CUstream_st*,
    int, int, int, bool, bool, bool);
static Dispatcher dispatch = nullptr;
static_assert(sizeof(Type) == 12 && alignof(Type) == 4);
static_assert(offsetof(Type, bias) == 4 && offsetof(Type, nan_repr) == 9);
static_assert(vllm::kBFloat16.id() == 1125899906909960LL);
static_assert(vllm::kU4B8.id() == 1125899907892224LL);

extern "C" int margin_init(const char* library, char* error, size_t length) {
  try {
    void* handle = dlopen(library, RTLD_NOW | RTLD_NOLOAD);
    if (!handle) throw std::runtime_error(dlerror());
    dispatch = reinterpret_cast<Dispatcher>(dlsym(handle,
        "_ZN6marlin9marlin_mmEPKvS1_PvS2_S2_S2_S2_S2_S2_iiiiS2_RKN4vllm10ScalarTypeES6_S6_S6_bbiiiP11CUstream_stiiibbb"));
    if (!dispatch) throw std::runtime_error(dlerror());
    return 0;
  } catch (const std::exception& exception) {
    std::snprintf(error, length, "%s", exception.what()); return 1;
  }
}

extern "C" int margin_run(void* a, void* b, void* c, void* temporary,
    void* scales, void* locks, int m, int n, int k, int device, void* stream,
    int sms, char* error, size_t length) {
  try {
    if (!dispatch || !a || !b || !c || !temporary || !scales || !locks ||
        (m != 334 && m != 357 && m != 396 && m != 398 && m != 413 && m != 468 && m != 1024) ||
        !((n == 16384 && k == 5376) || (n == 20480 && k == 5376) ||
          (n == 5376 && k == 8192) || (n == 5376 && k == 16384) ||
          (n == 43008 && k == 5376) || (n == 5376 && k == 21504)) || device != 3 ||
        (sms != 128 && sms != 124))
      throw std::runtime_error("Outside the bounded GPU3 projection contract");
    dispatch(a, b, c, temporary, nullptr, nullptr, scales, nullptr, nullptr,
        m, n, k, k, locks, vllm::kBFloat16, vllm::kU4B8, vllm::kBFloat16,
        vllm::kBFloat16, false, false, k / 32, 32, device,
        static_cast<CUstream_st*>(stream), -1, -1, sms, false, true, false);
    return 0;
  } catch (const std::exception& exception) {
    std::snprintf(error, length, "%s", exception.what()); return 1;
  }
}
