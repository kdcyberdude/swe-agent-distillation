"""Check the real host adapter's ABI/forwarding/exception boundary without CUDA."""
import ctypes
import hashlib
import json
from pathlib import Path
import subprocess

source=Path('/code/inference_31b_marlin_grid.cpp').read_text()
symbol=source.split('handle, "',1)[1].split('"',1)[0]
native=Path('/usr/local/lib/python3.12/dist-packages/vllm/_C_stable_libtorch.abi3.so')
exports=subprocess.check_output(['nm','-D','--defined-only',str(native)],text=True)
assert any(line.split()[-1]==symbol for line in exports.splitlines())
stub=r'''
#include <cuda_runtime_api.h>
#include <stdexcept>
#include "core/scalar_type.hpp"
namespace marlin {
void marlin_mm(const void* a,const void* b,void* c,void* tmp,void* bias,
 void* as,void* bs,void* gs,void* zp,int m,int n,int k,int lda,void* locks,
 vllm::ScalarType const& at,vllm::ScalarType const& bt,
 vllm::ScalarType const& ct,vllm::ScalarType const& st,
 bool has_bias,bool has_zp,int groups,int group,int device,cudaStream_t stream,
 int tk,int tn,int sms,bool atomic,bool fp32,bool zpf) {
 if (a!=(void*)1 || b!=(void*)2 || tmp!=(void*)3 || bs!=(void*)4 || locks!=(void*)5 ||
     bias || as || gs || zp || m!=1 || n!=5376 || k!=21504 || lda!=21504 ||
     at.id()!=vllm::kBFloat16.id() || bt.id()!=vllm::kU4B8.id() || ct.id()!=at.id() || st.id()!=at.id() ||
     has_bias || has_zp || groups!=672 || group!=32 || device!=0 ||
     stream!=(cudaStream_t)6 || tk!=-1 || tn!=-1 || atomic || !fp32 || zpf)
   throw std::runtime_error("forwarding check failed");
 *(int*)c=sms;
}
}
'''
Path('/build/CPU_stub.cpp').write_text(stub)
subprocess.run(['g++','-std=c++17','-O2','-fPIC','-shared','/build/CPU_stub.cpp','-I/source/csrc',
    '-I/usr/local/cuda/include','-I/usr/local/lib/python3.12/dist-packages/torch/include',
    '-o','/build/CPU_stub.so'],check=True,timeout=30)
from inference_31b_marlin_grid import grid_size
shim=ctypes.CDLL('/build/marlin_grid.so');call=shim.marlin_grid
call.argtypes=[ctypes.c_char_p]+[ctypes.c_void_p]*6+[ctypes.c_int]*4+[ctypes.c_void_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_size_t]
call.restype=ctypes.c_int;output=ctypes.c_int();error=ctypes.create_string_buffer(256)
for reserved in (0,4):
    sms=grid_size(170,reserved)
    rc=call(b'/build/CPU_stub.so',1,2,ctypes.byref(output),3,4,5,1,5376,21504,0,6,sms,error,len(error))
    assert rc==0 and output.value==sms,error.value
rc=call(b'/build/CPU_stub.so',1,2,ctypes.byref(output),3,4,5,2,5376,21504,0,6,170,error,len(error))
assert rc==1 and error.value==b'forwarding check failed'
from vllm.scalar_type import scalar_types
shim.scalar_id_roundtrip.argtypes=[ctypes.c_int64];shim.scalar_id_roundtrip.restype=ctypes.c_int64
ids=[scalar_types.bfloat16.id,scalar_types.uint4b8.id]
assert [shim.scalar_id_roundtrip(v) for v in ids]==ids
result=dict(CPU_only=True,GPU_devices=0,model_startups=0,native_export_found=True,
    exact_argument_forwarding_passed=True,CXX_exception_caught=True,scalar_ids=ids,
    source_sha256=hashlib.sha256(source.encode()).hexdigest(),
    shim_sha256=hashlib.sha256(Path('/build/marlin_grid.so').read_bytes()).hexdigest(),
    native_library_sha256=hashlib.sha256(native.read_bytes()).hexdigest(),
    scope='CPU ABI and original exported symbol only; full-grid CUDA output admission remains mandatory')
print(json.dumps(result))
