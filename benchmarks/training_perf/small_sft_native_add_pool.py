"""Build a native observer that routes only selected out-of-place BF16 additions."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess

import small_sft_native_add_observer as parent


def source():
    edits = [
        ('#include <memory>', '#include <memory>\n#include <thread>\n#include <c10/cuda/CUDACachingAllocator.h>'),
        ('uint64_t target_elements = 0;',
         'uint64_t target_elements = 0;\nint selected_device = -1;\nc10::cuda::MempoolId_t selected_pool;'),
        ('  const auto inputs = fn.inputs();',
         '  if (op->name != "aten::add") return nullptr;\n  const auto inputs = fn.inputs();'),
        ('a.device().type() != c10::kCPU',
         'a.device().type() != c10::kCUDA || a.device().index() != selected_device'),
        ('  auto result = std::make_unique<Selected>();\n  ++counters[3];\n  const uint64_t active = ++counters[5];',
         '  auto result = std::make_unique<Selected>();\n'
         '  uint64_t idle = 0;\n'
         '  if (!counters[5].compare_exchange_strong(idle, 1)) { ++counters[7]; return nullptr; }\n'
         '  try {\n'
         '    const auto thread = std::this_thread::get_id();\n'
         '    c10::cuda::CUDACachingAllocator::beginAllocateToPool(selected_device, selected_pool,\n'
         '      [thread](cudaStream_t) { return std::this_thread::get_id() == thread; });\n'
         '  } catch (...) { ++counters[7]; --counters[5]; return nullptr; }\n'
         '  ++counters[3];\n  const uint64_t active = 1;'),
        ('  ++counters[4];\n  --counters[5];',
         '  try { c10::cuda::CUDACachingAllocator::endAllocateToPool(selected_device, selected_pool); }\n'
         '  catch (...) { ++counters[7]; }\n'
         '  try { c10::cuda::CUDACachingAllocator::releasePool(selected_device, selected_pool); }\n'
         '  catch (...) { ++counters[7]; }\n'
         '  ++counters[4];\n  --counters[5];'),
    ]
    changed = parent.SOURCE
    for before, after in edits:
        assert changed.count(before)==1
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(edits):
        assert inverse.count(after)==1
        inverse = inverse.replace(after, before, 1)
    assert inverse==parent.SOURCE
    return changed+r'''
extern "C" int native_add_pool_enable(uint64_t elements, int device,
    uint64_t pool_first, uint64_t pool_second) noexcept {
  if (handle || !elements || device < 0 || (pool_first == 0 && pool_second == 0)) return 1;
  selected_device = device;
  selected_pool = {pool_first, pool_second};
  return native_add_observer_enable(elements);
}
'''


def library(path):
    native = ctypes.CDLL(str(path))
    native.native_add_pool_enable.argtypes = [ctypes.c_uint64,ctypes.c_int,ctypes.c_uint64,ctypes.c_uint64]
    native.native_add_pool_enable.restype = ctypes.c_int
    native.native_add_observer_disable.argtypes = []
    native.native_add_observer_disable.restype = ctypes.c_int
    native.native_add_observer_stat.argtypes = [ctypes.c_int]
    native.native_add_observer_stat.restype = ctypes.c_uint64
    return native


def stats(native):
    return [native.native_add_observer_stat(i) for i in range(8)]


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES','')==''
    args.output.mkdir(parents=True, exist_ok=False)
    import torch
    assert not torch.cuda.is_initialized() and torch.version.debug is False
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    root = Path(torch.__file__).parent
    cpp, binary = args.output/'selective.cpp', args.output/'selective.so'
    cpp.write_text(source())
    command = ['c++','-std=c++17','-shared','-fPIC','-O2','-DNDEBUG','-pthread',
        '-D_GLIBCXX_USE_CXX11_ABI='+str(int(torch.compiled_with_cxx11_abi())),
        '-I'+str(root/'include'), '-I/usr/local/cuda/include', str(cpp), '-o', str(binary),
        '-L'+str(root/'lib'), '-Wl,-rpath,'+str(root/'lib'), '-ltorch_cpu','-lc10_cuda','-lc10']
    build = subprocess.run(command, capture_output=True, text=True, timeout=90)
    (args.output/'build.stdout').write_text(build.stdout)
    (args.output/'build.stderr').write_text(build.stderr)
    assert build.returncode==0, build.stderr[-4000:]
    native = library(binary)
    assert stats(native)==[0]*8
    for values in [(0,0,0,1),(65536,-1,0,1),(65536,0,0,0)]:
        assert native.native_add_pool_enable(*values)==1 and stats(native)==[0]*8
    rows = []
    for retain in (False,True):
        baseline = parent.graph(torch, retain=retain)
        # Fake pool identity is safe here: CPU tensors must be rejected before any CUDA call.
        assert native.native_add_pool_enable(65536,0,0,1)==0
        try:
            observed = parent.graph(torch, retain=retain)
        finally:
            assert native.native_add_observer_disable()==0
        counts = stats(native)
        assert baseline==observed and counts[0]>0 and counts[3:]==[0]*5
        parent.graph(torch, retain=retain)
        assert stats(native)==counts
        rows.append(dict(retain=retain, native_reuse=baseline, counters=counts))
    assert not torch.cuda.is_initialized()
    result = dict(passed=True, rows=rows, build_command=command,
        source_sha256=hashlib.sha256(source().encode()).hexdigest(),
        library_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
        torch_git=torch.version.git_version, CUDA_initialized=False,
        scope='CPU build, source inverse, invalid configuration guards and CPU-device exclusion with native engine storage reuse. No CUDA allocation, stream/lifetime/exception-routing, timing, model or MFU qualification. Callback routing errors must be checked before any optimizer step.')
    (args.output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)
