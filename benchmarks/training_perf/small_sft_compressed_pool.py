"""Standalone Torch MemPool backend using verified lossless CUDA compression.

This is a capability experiment. It does not replace the global allocator or
change training. The installed C++ allocator ABI has a four-argument free hook.
"""
import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


SOURCE = r'''
#include <cuda.h>
#include <sys/types.h>
#include <cstdint>
#include <map>
#include <mutex>
struct Block {
    CUcontext context{};
    CUmemGenericAllocationHandle handle{};
    CUdeviceptr address{};
    size_t requested{}, bytes{};
    int device{};
    bool created=false, reserved=false, mapped=false;
};
static std::mutex guard;
static std::map<void*,Block> blocks;
static uint64_t live_bytes=0, peak_bytes=0, allocations=0, errors=0, rejected=0;
static int last_status=0;
static constexpr uint64_t cap=uint64_t(4)<<30;
static bool check(CUresult status) {
    if (status==CUDA_SUCCESS) return true;
    last_status=int(status);return false;
}
static bool release(Block& b) {
    if (!b.created && !b.reserved) return true;
    if (!check(cuCtxPushCurrent(b.context))) return false;
    bool ok=true;
    if (b.mapped) {
        ok=check(cuCtxSynchronize()) && ok;
        if (check(cuMemUnmap(b.address,b.bytes))) b.mapped=false; else ok=false;
    }
    if (b.reserved && !b.mapped) {
        if (check(cuMemAddressFree(b.address,b.bytes))) b.reserved=false; else ok=false;
    }
    if (b.created && !b.mapped) {
        if (check(cuMemRelease(b.handle))) b.created=false; else ok=false;
    }
    CUcontext popped{};
    ok=check(cuCtxPopCurrent(&popped)) && ok;
    return ok;
}
extern "C" uint64_t compressed_pool_stat(unsigned index) {
    std::lock_guard<std::mutex> lock(guard);
    switch(index) {
        case 0:return live_bytes;case 1:return peak_bytes;case 2:return blocks.size();
        case 3:return allocations;case 4:return errors;case 5:return rejected;
        case 6:return uint64_t(last_status);default:return uint64_t(-1);
    }
}
extern "C" void* compressed_pool_alloc(size_t size,int device,CUstream stream) noexcept {
    std::lock_guard<std::mutex> lock(guard);
    if (!size || size>(uint64_t(2)<<30)) {++rejected;return nullptr;}
    Block b;b.requested=size;b.device=device;
    auto fail=[&]()->void* {++rejected;if(!release(b))++errors;return nullptr;};
    try {
        CUdevice actual{};
        if (!check(cuCtxGetCurrent(&b.context)) || !b.context ||
            !check(cuCtxGetDevice(&actual)) || int(actual)!=device) return fail();
        CUmemAllocationProp prop{};prop.type=CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type=CU_MEM_LOCATION_TYPE_DEVICE;prop.location.id=device;
        prop.allocFlags.compressionType=CU_MEM_ALLOCATION_COMP_GENERIC;
        size_t granularity{};
        if (!check(cuMemGetAllocationGranularity(&granularity,&prop,CU_MEM_ALLOC_GRANULARITY_MINIMUM))) return fail();
        b.bytes=((size+granularity-1)/granularity)*granularity;
        if (b.bytes>cap || live_bytes>cap-b.bytes) return fail();
        if (!check(cuMemCreate(&b.handle,b.bytes,&prop,0))) return fail();b.created=true;
        CUmemAllocationProp granted{};
        if (!check(cuMemGetAllocationPropertiesFromHandle(&granted,b.handle)) ||
            granted.allocFlags.compressionType!=CU_MEM_ALLOCATION_COMP_GENERIC) return fail();
        if (!check(cuMemAddressReserve(&b.address,b.bytes,0,0,0))) return fail();b.reserved=true;
        if (!check(cuMemMap(b.address,b.bytes,0,b.handle,0))) return fail();b.mapped=true;
        CUmemAccessDesc access{};access.location=prop.location;access.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if (!check(cuMemSetAccess(b.address,b.bytes,&access,1))) return fail();
        void* ptr=reinterpret_cast<void*>(b.address);
        blocks.emplace(ptr,b);live_bytes+=b.bytes;++allocations;
        if(live_bytes>peak_bytes)peak_bytes=live_bytes;
        return ptr;
    } catch (...) {return fail();}
}
extern "C" void compressed_pool_free(void* ptr,size_t size,int device,CUstream stream) noexcept {
    std::lock_guard<std::mutex> lock(guard);
    auto found=blocks.find(ptr);
    if(found==blocks.end()) {++errors;return;}
    Block& b=found->second;
    if(b.requested!=size || b.device!=device)++errors;
    if(release(b)) {live_bytes-=b.bytes;blocks.erase(found);} else ++errors;
}
'''


def library(path):
    result = C.CDLL(str(path))
    result.compressed_pool_stat.argtypes = [C.c_uint]
    result.compressed_pool_stat.restype = C.c_uint64
    result.compressed_pool_alloc.argtypes = [C.c_size_t,C.c_int,C.c_void_p]
    result.compressed_pool_alloc.restype = C.c_void_p
    result.compressed_pool_free.argtypes = [C.c_void_p,C.c_size_t,C.c_int,C.c_void_p]
    result.compressed_pool_free.restype = None
    return result


def stats(handle):
    names = ('live_bytes','peak_bytes','live_allocations','verified_allocations',
             'cleanup_errors','rejected_allocations','last_CUDA_status')
    return {name:int(handle.compressed_pool_stat(index)) for index,name in enumerate(names)}


def build(output):
    output.mkdir(parents=True,exist_ok=False)
    source = output/'compressed_pool.cpp';source.write_text(SOURCE)
    binary = output/'compressed_pool.so'
    command = [shutil.which('c++'),'-shared','-std=c++17','-fPIC','-O2','-pthread',
               '-I/usr/local/cuda-13/include',str(source),'-l:libcuda.so.1','-o',str(binary)]
    result = subprocess.run(command,capture_output=True,text=True,timeout=45)
    (output/'stdout').write_text(result.stdout);(output/'stderr').write_text(result.stderr)
    assert result.returncode==0,result.stderr
    handle = library(binary)
    assert all(value==0 for value in stats(handle).values())
    report = dict(passed=True,command=command,library=str(binary),
                  library_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                  source_sha256=hashlib.sha256(SOURCE.encode()).hexdigest(),
                  scope='CPU build/dlopen/zero-statics only. No cuInit, context or allocation. Fixed4GiB physical-pool cap/2GiB allocation cap, no compression fallback. MemPool/streams/lifetimes/bit identity/accounting remain unqualified.')
    (output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    build(parser.parse_args().output)
