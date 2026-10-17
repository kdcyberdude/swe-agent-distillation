"""Compile the actual position-gated copy for SM89/120 without a CUDA launch."""
import hashlib
import json
import os
from pathlib import Path
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from capture_copy import copy_kernel


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES','')!='':raise ValueError('CPU-only compiler proof')
    signature={name:'*bf16' if name in ('source','destination') else '*i64'
        for name in ('source','destination','count','epoch_out','position_out','positions','armed_epoch')}
    results=[]
    for arch in (89,120):
        for columns in (1536,6144,12288,24576):
            kernel=triton.compile(ASTSource(copy_kernel,signature=signature,constexprs={'N':columns,'BLOCK':256}),
                target=GPUTarget('cuda',arch,32),options={'num_warps':4})
            binary=kernel.asm['cubin']
            results.append(dict(arch=arch,columns=columns,cubin_sha256=hashlib.sha256(binary).hexdigest(),cubin_bytes=len(binary)))
    print(json.dumps(dict(passed=True,CUDA_calls=0,results=results,
        helper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        kernel_source_sha256=hashlib.sha256(Path(copy_kernel.fn.__code__.co_filename).read_bytes()).hexdigest())))


if __name__=='__main__':main()
