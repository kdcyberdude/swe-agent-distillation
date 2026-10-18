"""CPU proof of native add observers without changing dispatch or autograd nodes."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

SOURCE = r'''
#include <ATen/ATen.h>
#include <ATen/record_function.h>
#include <atomic>
#include <cstring>
#include <memory>

namespace {
std::atomic<uint64_t> counters[8];
uint64_t target_elements = 0;
at::CallbackHandle handle = 0;
struct Selected : at::ObserverContext {};

std::unique_ptr<at::ObserverContext> begin(const at::RecordFunction& fn) {
  ++counters[0];
  const auto op = fn.operator_name();
  if (!op || (op->name != "aten::add" && op->name != "aten::add_")) return nullptr;
  if (op->overload_name != "Tensor") return nullptr;
  ++counters[op->name == "aten::add" ? 1 : 2];
  const auto inputs = fn.inputs();
  if (inputs.size() < 2 || !inputs[0].isTensor() || !inputs[1].isTensor()) return nullptr;
  const auto& a = inputs[0].toTensor();
  const auto& b = inputs[1].toTensor();
  if (a.device().type() != c10::kCPU || b.device() != a.device() ||
      a.scalar_type() != at::kBFloat16 || b.scalar_type() != a.scalar_type() ||
      a.numel() != target_elements || a.sizes() != b.sizes()) return nullptr;
  auto result = std::make_unique<Selected>();
  ++counters[3];
  const uint64_t active = ++counters[5];
  auto maximum = counters[6].load();
  while (maximum < active && !counters[6].compare_exchange_weak(maximum, active)) {}
  return result;
}

void end(const at::RecordFunction&, at::ObserverContext* context) {
  if (!context) return;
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
'''


def graph(torch, *, retain):
    pointers, owners, joined = [], [], []

    class Join(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x): return x*1

        @staticmethod
        def backward(ctx, incoming):
            joined.append(incoming.data_ptr() in pointers)
            return incoming

    class Branch(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, scale):
            ctx.scale = scale
            return x*scale

        @staticmethod
        def backward(ctx, incoming):
            result = incoming*ctx.scale
            pointers.append(result.data_ptr())
            if retain: owners.append(result)
            return result, None

    x = torch.ones(65536, dtype=torch.bfloat16, requires_grad=True)
    shared = Join.apply(x)
    loss = sum(Branch.apply(shared, v).sum() for v in (2,3,5))
    loss.backward()
    assert bool((x.grad==10).all()) and len(joined)==1
    return joined[0]


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES','')==''
    args.output.mkdir(parents=True, exist_ok=False)
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert not torch.cuda.is_initialized()
    root = Path(torch.__file__).parent
    cpp, library = args.output/'observer.cpp', args.output/'observer.so'
    cpp.write_text(SOURCE)
    assert torch.version.debug is False
    command = ['c++','-std=c++17','-shared','-fPIC','-O2','-DNDEBUG',
        '-D_GLIBCXX_USE_CXX11_ABI='+str(int(torch.compiled_with_cxx11_abi())),
        '-I'+str(root/'include'), str(cpp), '-o', str(library),
        '-L'+str(root/'lib'), '-Wl,-rpath,'+str(root/'lib'), '-ltorch_cpu','-lc10']
    build = subprocess.run(command, capture_output=True, text=True, timeout=90)
    (args.output/'build.stdout').write_text(build.stdout)
    (args.output/'build.stderr').write_text(build.stderr)
    assert build.returncode==0, build.stderr[-4000:]
    native = ctypes.CDLL(str(library))
    native.native_add_observer_enable.argtypes = [ctypes.c_uint64]
    native.native_add_observer_enable.restype = ctypes.c_int
    native.native_add_observer_disable.restype = ctypes.c_int
    native.native_add_observer_stat.argtypes = [ctypes.c_int]
    native.native_add_observer_stat.restype = ctypes.c_uint64
    stats = lambda: [native.native_add_observer_stat(i) for i in range(8)]
    rows = []
    for retain in (False, True):
        before = graph(torch, retain=retain)
        assert native.native_add_observer_enable(65536)==0
        try:
            observed = graph(torch, retain=retain)
        finally:
            assert native.native_add_observer_disable()==0
        counts = stats()
        assert observed==before and counts[3]==counts[4]==2, (retain,before,observed,counts)
        assert counts[5]==counts[7]==0 and counts[6]==1
        graph(torch, retain=retain)
        assert stats()==counts
        rows.append(dict(retained_branch_outputs=retain, engine_reused_branch=before, counters=counts))
    assert native.native_add_observer_enable(65536)==0
    a = torch.ones(65536, dtype=torch.bfloat16)
    torch.add(a.float(), a.float())
    torch.add(a[:32], a[:32])
    assert stats()[3]==0
    try:
        torch.add(a,a,alpha=1+2j)
    except RuntimeError:
        pass
    else:
        raise AssertionError('Expected native BF16/complex-alpha rejection')
    assert native.native_add_observer_disable()==0
    counts = stats()
    assert counts[3]==counts[4]==1 and counts[5]==counts[7]==0
    assert not torch.cuda.is_initialized()
    result = dict(passed=True, rows=rows, exception_counters=counts,
        build_command=command, torch=torch.__version__, torch_git=torch.version.git_version,
        torch_debug=torch.version.debug,
        source_sha256=hashlib.sha256(SOURCE.encode()).hexdigest(),
        library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
        scope='CPU native callback feasibility only: independent engine sums, native branch-storage reuse, exact shape/dtype filtering, callback removal and native exception unwinding. No dispatch mode, replacement autograd node, CUDA allocation, timing, model or MFU qualification.')
    (args.output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)
