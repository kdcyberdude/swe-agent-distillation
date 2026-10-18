
#include <ATen/ATen.h>
#include <ATen/record_function.h>
#include <atomic>
#include <cstring>
#include <memory>
#include <c10/core/impl/TorchDispatchModeTLS.h>
#include <thread>
#include <c10/cuda/CUDACachingAllocator.h>

namespace {
std::atomic<uint64_t> counters[8];
uint64_t target_elements = 0;
int selected_device = -1;
c10::cuda::MempoolId_t selected_pool;
at::CallbackHandle handle = 0;
struct Selected : at::ObserverContext {};

std::unique_ptr<at::ObserverContext> begin(const at::RecordFunction& fn) {
  ++counters[0];
  const auto op = fn.operator_name();
  if (!op || (op->name != "aten::add" && op->name != "aten::add_")) return nullptr;
  if (op->overload_name != "Tensor") return nullptr;
  ++counters[op->name == "aten::add" ? 1 : 2];
  if (op->name != "aten::add") return nullptr;
  const auto inputs = fn.inputs();
  if (inputs.size() < 2 || !inputs[0].isTensor() || !inputs[1].isTensor()) return nullptr;
  const auto& a = inputs[0].toTensor();
  const auto& b = inputs[1].toTensor();
  if (a.device().type() != c10::kCUDA || a.device().index() != selected_device || b.device() != a.device() ||
      a.scalar_type() != at::kBFloat16 || b.scalar_type() != a.scalar_type() ||
      a.numel() != target_elements || a.sizes() != b.sizes()) return nullptr;
  if (c10::impl::dispatch_mode_enabled()) return nullptr;
  auto result = std::make_unique<Selected>();
  uint64_t idle = 0;
  if (!counters[5].compare_exchange_strong(idle, 1)) { ++counters[7]; return nullptr; }
  try {
    const auto thread = std::this_thread::get_id();
    c10::cuda::CUDACachingAllocator::beginAllocateToPool(selected_device, selected_pool,
      [thread](cudaStream_t) { return std::this_thread::get_id() == thread; });
  } catch (...) { ++counters[7]; --counters[5]; return nullptr; }
  ++counters[3];
  const uint64_t active = 1;
  auto maximum = counters[6].load();
  while (maximum < active && !counters[6].compare_exchange_weak(maximum, active)) {}
  return result;
}

void end(const at::RecordFunction&, at::ObserverContext* context) {
  if (!context) return;
  try { c10::cuda::CUDACachingAllocator::endAllocateToPool(selected_device, selected_pool); }
  catch (...) { ++counters[7]; }
  try { c10::cuda::CUDACachingAllocator::releasePool(selected_device, selected_pool); }
  catch (...) { ++counters[7]; }
  ++counters[4];
  --counters[5];
}
}

extern "C" int native_add_observer_enable(uint64_t elements) noexcept {
  if (handle || !elements) return 1;
  for (auto& value : counters) value = 0;
  target_elements = elements;
  try {
    handle = at::addGlobalCallback(at::RecordFunctionCallback(begin, end)
      .needsInputs(true).scopes({at::RecordScope::FUNCTION}));
    return handle ? 0 : 2;
  } catch (...) { ++counters[7]; return 3; }
}

extern "C" int native_add_observer_disable() noexcept {
  if (!handle) return 1;
  try { at::removeCallback(handle); handle = 0; }
  catch (...) { ++counters[7]; return 2; }
  return counters[5] == 0 ? 0 : 3;
}

extern "C" uint64_t native_add_observer_stat(int field) noexcept {
  return field >= 0 && field < 8 ? counters[field].load() : UINT64_MAX;
}

extern "C" int native_add_pool_enable(uint64_t elements, int device,
    uint64_t pool_first, uint64_t pool_second) noexcept {
  if (handle || !elements || device < 0 || (pool_first == 0 && pool_second == 0)) return 1;
  selected_device = device;
  selected_pool = {pool_first, pool_second};
  return native_add_observer_enable(elements);
}
