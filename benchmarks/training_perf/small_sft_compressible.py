"""Bounded, explicitly owned CUDA-compressible storage for scratch experiments.

The extension uses the installed DLPack ABI so normal Torch tensor views retain
allocation ownership. Allocation requires an already selected CUDA context.
Destruction synchronizes that context; experiments must retain arenas until
their measured region ends. Every allocation verifies its compression flag.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sysconfig

SOURCE = r'''
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <ATen/dlpack.h>
#include <cuda.h>
#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
namespace py = pybind11;
static std::atomic<uint64_t> live_bytes{0}, peak_bytes{0}, live_allocations{0}, total_allocations{0}, cleanup_errors{0};
struct Owner {
    DLManagedTensor managed{};
    std::vector<int64_t> shape, strides;
    CUcontext context{};
    CUmemGenericAllocationHandle handle{};
    CUdeviceptr address{};
    size_t bytes{};
    bool created=false, reserved=false, mapped=false, counted=false;
};
static void check(CUresult result, const char* name) {
    if (result != CUDA_SUCCESS) throw std::runtime_error(std::string(name)+" failed: "+std::to_string(result));
}
static void release(Owner* owner) noexcept {
    auto note=[](CUresult r){if(r!=CUDA_SUCCESS) ++cleanup_errors;};
    if (owner->context) {
        CUresult pushed=cuCtxPushCurrent(owner->context);
        note(pushed);
        if (pushed==CUDA_SUCCESS) {
            if (owner->mapped) {note(cuCtxSynchronize());note(cuMemUnmap(owner->address,owner->bytes));}
            if (owner->reserved) note(cuMemAddressFree(owner->address,owner->bytes));
            if (owner->created) note(cuMemRelease(owner->handle));
            CUcontext popped{};note(cuCtxPopCurrent(&popped));
        }
    }
    if (owner->counted) {live_bytes-=owner->bytes;--live_allocations;}
    delete owner;
}
static void destroy(DLManagedTensor* tensor) noexcept {release(static_cast<Owner*>(tensor->manager_ctx));}
static py::capsule allocate(std::vector<int64_t> shape, bool bf16) {
    Owner* owner=new Owner();
    try {
        if (shape.empty() || shape.size()>4) throw std::invalid_argument("Bounded scratch rank1-4 required");
        uint64_t elements=1, item_bytes=bf16?2:4;
        for (auto n:shape) {
            if (n<=0 || elements>((uint64_t(1)<<31)/item_bytes)/uint64_t(n)) throw std::invalid_argument("At most2GiB per tensor");
            elements*=uint64_t(n);
        }
        owner->shape=shape;owner->strides.resize(shape.size());int64_t stride=1;
        for (int i=int(shape.size())-1;i>=0;--i) {owner->strides[i]=stride;stride*=shape[i];}
        check(cuCtxGetCurrent(&owner->context),"cuCtxGetCurrent");
        if (!owner->context) throw std::runtime_error("Select and initialize the leased Torch CUDA device first");
        CUdevice device{};check(cuCtxGetDevice(&device),"cuCtxGetDevice");
        int supported=0;check(cuDeviceGetAttribute(&supported,CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED,device),"compression capability");
        if (!supported) throw std::runtime_error("Compute data compression unsupported");
        CUmemAllocationProp prop{};prop.type=CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type=CU_MEM_LOCATION_TYPE_DEVICE;prop.location.id=device;
        prop.allocFlags.compressionType=CU_MEM_ALLOCATION_COMP_GENERIC;
        size_t granularity{};check(cuMemGetAllocationGranularity(&granularity,&prop,CU_MEM_ALLOC_GRANULARITY_MINIMUM),"cuMemGetAllocationGranularity");
        uint64_t requested=elements*item_bytes;owner->bytes=((requested+granularity-1)/granularity)*granularity;
        check(cuMemCreate(&owner->handle,owner->bytes,&prop,0),"cuMemCreate");owner->created=true;
        CUmemAllocationProp actual{};check(cuMemGetAllocationPropertiesFromHandle(&actual,owner->handle),"cuMemGetAllocationPropertiesFromHandle");
        if (actual.allocFlags.compressionType!=CU_MEM_ALLOCATION_COMP_GENERIC) throw std::runtime_error("Requested compression was not granted");
        check(cuMemAddressReserve(&owner->address,owner->bytes,0,0,0),"cuMemAddressReserve");owner->reserved=true;
        check(cuMemMap(owner->address,owner->bytes,0,owner->handle,0),"cuMemMap");owner->mapped=true;
        CUmemAccessDesc access{};access.location=prop.location;access.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        check(cuMemSetAccess(owner->address,owner->bytes,&access,1),"cuMemSetAccess");
        auto& t=owner->managed.dl_tensor;
        t.data=reinterpret_cast<void*>(owner->address);t.device={kDLCUDA,device};t.ndim=int(shape.size());
        t.dtype={uint8_t(bf16?kDLBfloat:kDLFloat),uint8_t(bf16?16:32),1};
        t.shape=owner->shape.data();t.strides=owner->strides.data();t.byte_offset=0;
        owner->managed.manager_ctx=owner;owner->managed.deleter=destroy;
        owner->counted=true;++live_allocations;++total_allocations;
        uint64_t now=live_bytes.fetch_add(owner->bytes)+owner->bytes, previous=peak_bytes.load();
        while (previous<now && !peak_bytes.compare_exchange_weak(previous,now)) {}
        return py::capsule(&owner->managed,"dltensor",[](PyObject* object){
            if (PyCapsule_IsValid(object,"dltensor")) {
                auto* managed=static_cast<DLManagedTensor*>(PyCapsule_GetPointer(object,"dltensor"));managed->deleter(managed);
            }
        });
    } catch (...) {release(owner);throw;}
}
PYBIND11_MODULE(small_sft_compressible_ext,module) {
    module.def("allocate",&allocate);
    module.def("stats",[](){
        py::dict d;d["live_bytes"]=live_bytes.load();d["peak_bytes"]=peak_bytes.load();
        d["live_allocations"]=live_allocations.load();d["verified_compressed_allocations"]=total_allocations.load();
        d["cleanup_errors"]=cleanup_errors.load();return d;
    });
}
'''


def load(path):
    spec = importlib.util.spec_from_file_location('small_sft_compressible_ext',path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Arena:
    def __init__(self, extension, *, rank=None):
        self.extension, self.tensors, self.rank = extension, {}, rank

    def get(self, torch, key, shape, dtype, *, zero=False):
        visible = os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
        if not torch.cuda.is_initialized() or not all(v.startswith('GPU-') for v in visible):
            raise ValueError('Initialized queue-owned CUDA device required')
        if self.rank is None:
            if len(visible)!=1 or torch.cuda.current_device()!=0:
                raise ValueError('One initialized queue-owned CUDA device required')
        elif (type(self.rank) is not int or len(visible)!=6 or len(set(visible))!=6
              or os.environ.get('LOCAL_RANK')!=str(self.rank)
              or not 0<=self.rank<6 or torch.cuda.current_device()!=self.rank):
            raise ValueError('Explicit six-rank owned CUDA context required')
        if dtype not in (torch.bfloat16,torch.float32):
            raise ValueError('Only BF16/F32 scratch is bounded here')
        if key not in self.tensors:
            self.tensors[key] = torch.from_dlpack(self.extension.allocate(list(shape),dtype==torch.bfloat16))
        tensor = self.tensors[key]
        assert tuple(tensor.shape)==tuple(shape) and tensor.dtype==dtype and tensor.device.index==torch.cuda.current_device()
        if zero:
            tensor.zero_()
        return tensor

    def close(self):
        self.tensors.clear()


def build(output):
    output.mkdir(parents=True,exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    packages = root/'benchmarks/.venv/lib/python3.12/site-packages'
    source = output/'compressible.cpp';source.write_text(SOURCE)
    binary = output/('small_sft_compressible_ext'+sysconfig.get_config_var('EXT_SUFFIX'))
    compiler = shutil.which('c++')
    command = [compiler,'-shared','-std=c++17','-fPIC','-O2','-MD','-MF',str(output/'dependencies.d'),
        '-I'+sysconfig.get_paths()['include'],'-I'+str(packages/'torch/include'),
        '-I'+str(packages/'nvidia/cu13/include'),str(source),'-l:libcuda.so.1','-o',str(binary)]
    result = subprocess.run(command,capture_output=True,text=True,timeout=90)
    (output/'compile.stdout').write_text(result.stdout);(output/'compile.stderr').write_text(result.stderr)
    if result.returncode:
        raise RuntimeError('Compressible allocator build failed: '+result.stderr[-3000:])
    extension = load(binary)
    assert extension.stats()==dict(live_bytes=0,peak_bytes=0,live_allocations=0,verified_compressed_allocations=0,cleanup_errors=0)
    dependencies = (output/'dependencies.d').read_text().replace('\\\n','').split(':',1)[1].split()
    report = dict(passed=True,extension=str(binary),extension_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(SOURCE.encode()).hexdigest(),command=command,
        dependencies_sha256={name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in dependencies},
        scope='CPU-only C++/DLPack build/import/statics; no allocations. GPU compression flags, values, view/stream/thread lifetime and full VJP gates remain required.')
    (output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=True,extension=str(binary),dependencies=len(dependencies))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    build(parser.parse_args().output)
