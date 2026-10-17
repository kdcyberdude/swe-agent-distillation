"""Operation-only FP16 P/dS products with a dual-BF16 first32-key prefix.

The prospective prefix covers the initial attention sinks without changing
tokens, masks, probabilities or derivatives. No training/MFU admission.
"""
from functools import lru_cache
import hashlib
import os
from pathlib import Path

try:
    from . import large_sft_half_score_delta as parent
except ImportError:
    import large_sft_half_score_delta as parent

PREFIX=32


def source():
    original=parent.source()
    seams=[
        ('sft_half_pds','sft_prefix_half_pds',3),
        ('#include <cuda_fp16.h>','#include <cuda_fp16.h>\n#include <cuda_bf16.h>',1),
        ('        __half* dh,__half* dl,float* probability,float* derivative,',
         '        __half* dh,__half* dl,__nv_bfloat16* php,__nv_bfloat16* plp,\n'
         '        __nv_bfloat16* dhp,__nv_bfloat16* dlp,float* probability,float* derivative,',1),
        ('                ps.val[j]=p;ds.val[j]=d;',
         '                if (column+j<32) {\n'
         '                    const int64_t index=int64_t(row)*32+column+j;\n'
         '                    php[index]=__float2bfloat16_rn(p);\n'
         '                    plp[index]=__float2bfloat16_rn(__fsub_rn(p,__bfloat162float(php[index])));\n'
         '                    dhp[index]=__float2bfloat16_rn(d);\n'
         '                    dlp[index]=__float2bfloat16_rn(__fsub_rn(d,__bfloat162float(dhp[index])));\n'
         '                }\n                ps.val[j]=p;ds.val[j]=d;',1),
        ('    fused_kernel<<<rows,dim3(32,16),0,at::cuda::getCurrentCUDAStream()>>>(',
         '    auto php=at::empty({rows,32},scores.options().dtype(at::kBFloat16));\n'
         '    auto plp=at::empty_like(php),dhp=at::empty_like(php),dlp=at::empty_like(php);\n'
         '    fused_kernel<<<rows,dim3(32,16),0,at::cuda::getCurrentCUDAStream()>>>(',1),
        ('        debug ? p.data_ptr<float>() : nullptr,debug ? ds.data_ptr<float>() : nullptr,',
         '        reinterpret_cast<__nv_bfloat16*>(php.data_ptr<at::BFloat16>()),\n'
         '        reinterpret_cast<__nv_bfloat16*>(plp.data_ptr<at::BFloat16>()),\n'
         '        reinterpret_cast<__nv_bfloat16*>(dhp.data_ptr<at::BFloat16>()),\n'
         '        reinterpret_cast<__nv_bfloat16*>(dlp.data_ptr<at::BFloat16>()),\n'
         '        debug ? p.data_ptr<float>() : nullptr,debug ? ds.data_ptr<float>() : nullptr,',1),
        ('    return {delta,ph,pl,dh,dl,p,ds};','    return {delta,ph,pl,dh,dl,p,ds,php,plp,dhp,dlp};',1),
    ]
    changed=original
    for before,after,count in seams:
        assert changed.count(before)==count,(before,changed.count(before))
        changed=changed.replace(before,after)
    inverse=changed
    for before,after,_ in reversed(seams):inverse=inverse.replace(after,before)
    assert inverse==original, 'Only add native first32-key packs to the unchanged FP16 proposal'
    return changed


@lru_cache(maxsize=1)
def bind(torch,build_directory):
    assert torch.version.git_version==parent.parent.parent.parent.TORCH_COMMIT
    header=Path(torch.__file__).parent/'include/ATen/native/cuda/Reduce.cuh'
    assert hashlib.sha256(header.read_bytes()).hexdigest()==parent.parent.REDUCE_SHA
    build=Path(build_directory);build.mkdir(parents=True,exist_ok=True)
    path=build/'prefix_half_score_delta.cu';rendered=source()
    if path.exists():assert path.read_text()==rendered
    else:path.write_text(rendered)
    from torch.utils.cpp_extension import load
    old={key:os.environ.get(key) for key in ('MAX_JOBS','TORCH_CUDA_ARCH_LIST')}
    try:
        os.environ.update(MAX_JOBS='2',TORCH_CUDA_ARCH_LIST='8.9;12.0')
        return load(name='sft_prefix_half_score_delta',sources=[str(path.absolute())],
            build_directory=str(build.absolute()),extra_cuda_cflags=['-O3','--ptxas-options=-v'],verbose=True)
    finally:
        for key,value in old.items():
            if value is None:os.environ.pop(key,None)
            else:os.environ[key]=value


def products(torch,result,query,key,incoming,shift):
    _,ph,_,dh,_,_,_,php,plp,dhp,dlp=result
    rows=query.shape[1];classes=key.shape[1]
    ph,dh=[x.reshape(1,rows,classes) for x in (ph,dh)]
    php,plp,dhp,dlp=[x.reshape(1,rows,PREFIX) for x in (php,plp,dhp,dlp)]
    def mm(a,b):
        return torch.bmm(a.float(),b.float()) if a.device.type=='cpu' else torch.bmm(a,b,out_dtype=torch.float32)
    dq=parent.product(torch,dh[:,:,PREFIX:],key[:,PREFIX:],shift)
    dq=dq+(mm(dhp,key[:,:PREFIX])+mm(dlp,key[:,:PREFIX]))
    dk_prefix=mm(dhp.transpose(1,2),query)+mm(dlp.transpose(1,2),query)
    dk_tail=parent.product(torch,dh[:,:,PREFIX:].transpose(1,2),query,shift)
    dv_prefix=mm(php.transpose(1,2),incoming)+mm(plp.transpose(1,2),incoming)
    dv_tail=parent.product(torch,ph[:,:,PREFIX:].transpose(1,2),incoming,14)
    return dq,torch.cat((dk_prefix,dk_tail),dim=1),torch.cat((dv_prefix,dv_tail),dim=1)
