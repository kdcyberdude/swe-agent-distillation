"""Default-off synthetic B1/BF16 GEMV plus boundary-preserving rank32 epilogue."""
CASES=(
    ('sliding_qkv',1536,(2048,256,256),(True,False,True)),
    ('full_qkv',1536,(4096,512,512),(True,False,True)),
    ('shared_sliding_q',1536,(2048,),(True,)),
    ('shared_full_q',1536,(4096,),(True,)),
    ('shared_gate_up_base_only',1536,(12288,12288),(False,False)),
    ('shared_down_base_only',12288,(1536,),(False,)),
)
KERNEL_SOURCE='''
@triton.jit
def fused_b1(X,W,S,B,Y,K:tl.constexpr,N:tl.constexpr,
             SLICES:tl.constexpr,CUT0:tl.constexpr,CUT1:tl.constexpr,
             HAS_LORA:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    rows=tl.program_id(0)*BN+tl.arange(0,BN)
    columns=tl.arange(0,BK)
    base=tl.full((BN,),0,tl.float32)
    for start in range(tl.cdiv(K,BK)):
        offsets=start*BK+columns
        x=tl.load(X+offsets,offsets<K,other=0).to(tl.float32)
        w=tl.load(W+rows[:,None]*K+offsets[None,:],(rows[:,None]<N)&(offsets[None,:]<K),other=0).to(tl.float32)
        base+=tl.sum(w*x[None,:],1)
    base_rounded=base.to(tl.bfloat16).to(tl.float32)
    if HAS_LORA:
        rank=tl.arange(0,32)
        slice_id=tl.full((BN,),0,tl.int32)
        if SLICES==3:
            slice_id=tl.where(rows<CUT0,0,tl.where(rows<CUT1,1,2))
        scratch=tl.load(S+slice_id[:,None]*32+rank[None,:],rows[:,None]<N,other=0).to(tl.bfloat16).to(tl.float32)
        weight_b=tl.load(B+rows[:,None]*32+rank[None,:],rows[:,None]<N,other=0).to(tl.float32)
        adapter=tl.sum(scratch*weight_b,1).to(tl.bfloat16).to(tl.float32)
        result=(base_rounded+adapter).to(tl.bfloat16)
    else:
        result=base_rounded.to(tl.bfloat16)
    tl.store(Y+rows,result,rows<N)
'''

def require(ok,message):
    if not ok:raise ValueError(message)

def validate(case,x,w,s,b,out):
    require(case in CASES,'Only six source-derived B1 serving geometries')
    _,k,widths,active=case;n=sum(widths)
    require(tuple(x.shape)==(1,k) and tuple(w.shape)==(n,k) and tuple(out.shape)==(1,n),'Exact B1 row-major base geometry')
    operands=[x,w,out]
    if any(active):
        require(tuple(s.shape)==(len(widths),1,32) and tuple(b.shape)==(n,32),'Exact already-scaled shrink scratch/packed LoRA-B geometry')
        require(str(s.dtype)=='torch.float32' and str(b.dtype)=='torch.bfloat16','Original FP32 scratch/BF16 LoRA weights')
        operands.extend((s,b))
    else:require(s is None and b is None,'Base-only projections have no invented active adapter')
    require(all(str(t.dtype)=='torch.bfloat16' for t in (x,w,out)),'Original BF16 base input/weight/output')
    require(all(t.is_contiguous() and t.device.type=='cuda' and t.device==x.device for t in operands),'One CUDA device/contiguous represented layout')
    require(len({t.untyped_storage().data_ptr() for t in operands})==len(operands),'Distinct input/weight/scratch/output storage lifetimes')

def epilogue_scalar(base,adapter,round_bf16):
    return round_bf16(round_bf16(base)+round_bf16(adapter))

def make(native,*,enabled=False,capability=None):
    require(type(enabled) is bool,'Explicit Boolean operation opt-in')
    if not enabled:return native
    require(capability==(12,0),'Only root-admitted SM120 operation screen')
    import triton
    import triton.language as tl
    import linecache
    filename=__file__+':fused_b1_kernel'
    linecache.cache[filename]=(len(KERNEL_SOURCE),None,KERNEL_SOURCE.splitlines(True),filename)
    namespace=dict(triton=triton,tl=tl,__name__=__name__,__file__=filename)
    exec(compile(KERNEL_SOURCE,filename,'exec'),namespace)
    kernel=namespace['fused_b1']
    def call(case,x,w,s,b,out):
        validate(case,x,w,s,b,out)
        _,k,widths,active=case;n=sum(widths)
        kernel[(triton.cdiv(n,4),)](x,w,s if s is not None else x,b if b is not None else w,out,
            K=k,N=n,SLICES=len(widths),CUT0=widths[0],CUT1=sum(widths[:2]),HAS_LORA=any(active),
            BN=4,BK=512,num_warps=4,enable_fp_fusion=False)
        return out
    return call
