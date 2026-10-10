"""Default-off pointwise dS/high/residual fusion; no framework import on load."""
import hashlib,importlib.util,linecache
from pathlib import Path
from types import ModuleType
H=Path(__file__).resolve().parent
ANCESTOR=H/"sft31-current-attention-centered-BF16-reusable-pack-resume-20261010-candidate-v1.py"
ANCESTOR_SHA="77ac20a076dc9aa89526c0e2544806a62f71181fbe8c2ce00d75b50fcb9638a9"
KERNEL_SOURCE="""@triton.jit
def _kernel(P,DP,DELTA,HIGH,LOW,N:tl.constexpr,L:tl.constexpr,K:tl.constexpr,
            P0:tl.constexpr,P1:tl.constexpr,P2:tl.constexpr,
            G0:tl.constexpr,G1:tl.constexpr,G2:tl.constexpr,
            D0:tl.constexpr,D1:tl.constexpr,ZERO_FIRST:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    live=i<N
    h=i//(L*K);row=(i//K)%L;key=i%K
    p=tl.load(P+h*P0+row*P1+key*P2,live,other=0).to(tl.float32)
    dp=tl.load(DP+h*G0+row*G1+key*G2,live,other=0).to(tl.float32)
    delta=tl.load(DELTA+h*D0+row*D1,live,other=0).to(tl.float32)
    difference=tl.inline_asm_elementwise("sub.rn.f32 $0, $1, $2;","=f,f,f",
        [dp,delta],dtype=tl.float32,is_pure=True,pack=1)
    ds=tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;","=f,f,f",
        [p,difference],dtype=tl.float32,is_pure=True,pack=1)
    if ZERO_FIRST:
        ds=tl.where(row==0,0.0,ds)
    high=ds.to(tl.bfloat16,fp_downcast_rounding="rtne")
    residual=tl.inline_asm_elementwise("sub.rn.f32 $0, $1, $2;","=f,f,f",
        [ds,high.to(tl.float32)],dtype=tl.float32,is_pure=True,pack=1)
    low=residual.to(tl.bfloat16,fp_downcast_rounding="rtne")
    tl.store(HIGH+i,high,live)
    tl.store(LOW+i,low,live)
"""
def bind_kernel():
    # Only the explicitly admitted factory reaches imports; no compile here.
    import triton
    import triton.language as tl
    if triton.__version__!="3.7.1" or Path(triton.__file__).resolve()!=Path('/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/lib/python3.12/site-packages/triton/__init__.py'):
        raise ValueError("Pinned training-interpreter Triton3.7.1/source only")
    name=str(Path(__file__).resolve())+":pointwise_kernel"
    linecache.cache[name]=(len(KERNEL_SOURCE),None,KERNEL_SOURCE.splitlines(True),name)
    module=ModuleType("private_fused_ds_pack_kernel")
    module.__file__=name
    module.__dict__.update(triton=triton,tl=tl)
    exec(compile(KERNEL_SOURCE,name,"exec"),module.__dict__)
    return module._kernel
def pointwise(torch,kernel,scope):
    group=2 if scope=="local" else 8
    def pack(p,dp,delta,query_start):
        if query_start not in (0,1024):
            raise ValueError("Exact original query chunks")
        length=1024 if query_start==0 else 900
        nkeys=1024 if query_start==0 else (1923 if scope=="local" else 1924)
        shape=(group,length,nkeys)
        if tuple(p.shape)!=shape or tuple(dp.shape)!=shape or tuple(delta.shape)!=(group,length,1):
            raise ValueError("Exact original FP32 P/dP/delta geometry")
        if any(x.dtype!=torch.float32 or x.device.type!="cuda" or x.device!=p.device for x in (p,dp,delta)):
            raise ValueError("Same-device original FP32 operands")
        ps,gs,ds=p.stride(),dp.stride(),delta.stride()
        if any(v<=0 for v in (*ps,*gs,*ds)):
            raise ValueError("Positive retained strides only; no staging")
        high=torch.empty(shape,dtype=torch.bfloat16,device=p.device)
        low=torch.empty(shape,dtype=torch.bfloat16,device=p.device)
        n=group*length*nkeys
        kernel[((n+255)//256,)](p,dp,delta,high,low,n,length,nkeys,
            *ps,*gs,*ds[:2],query_start==0,BLOCK=256,num_warps=4,
            enable_fp_fusion=False,enable_reflect_ftz=False)
        return high,low
    return pack
def seams(group):
    return [
      ('    pack_ledger = dict(forward_pack_calls=0,backward_pack_calls=0,forward_packed_elements=0,backward_packed_elements=0)',
       '    pack_ledger = dict(forward_pack_calls=0,backward_pack_calls=0,forward_packed_elements=0,backward_packed_elements=0)\n    fused_ledger = dict(launches=0,elements=0)'),
      ('                ds = p*(dp-delta)\n',''),
      ('                    ds[:,0,:] = 0\n',''),
      ('                ds_high,ds_low = pack(ds,"backward")',
       '                ds_high,ds_low = _fused_pack(p,dp,delta,start)\n                pack_ledger["backward_pack_calls"] += 1\n                pack_ledger["backward_packed_elements"] += p.numel()\n                fused_ledger["launches"] += 1\n                fused_ledger["elements"] += p.numel()'),
      ('del p,gq,gk,gv,incoming,dp,delta,ds,qpart','del p,gq,gk,gv,incoming,dp,delta,qpart'),
      ('pack_ledger=pack_ledger,','pack_ledger=pack_ledger,fused_ledger=fused_ledger,')
    ]
def ancestor():
    raw=ANCESTOR.read_bytes()
    if len(raw)>32768 or hashlib.sha256(raw).hexdigest()!=ANCESTOR_SHA:
        raise ValueError("Frozen reusable-pack source pin")
    spec=importlib.util.spec_from_file_location("private_frozen_reusable_pack",ANCESTOR)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module
def render(scope):
    if scope not in ("local","global"):raise ValueError("Exact retained scope")
    old=ancestor().render(scope);new=old
    for before,after in seams(2 if scope=="local" else 8):
        if new.count(before)!=1:raise ValueError("One exact pointwise fusion seam")
        new=new.replace(before,after,1)
    if inverse(new,scope)!=old:raise ValueError("Whole reusable-pack core inverse")
    return new
def inverse(source,scope):
    # Empty deletion inverses are restored at fixed exact neighboring anchors.
    source=source.replace('                # Absolute query0, one allowed key under this exact contract.\n',
        '                ds = p*(dp-delta)\n                # Absolute query0, one allowed key under this exact contract.\n',1)
    source=source.replace('                    ledger["analytic_one_key_rows"] += '+str(2 if scope=="local" else 8),
        '                    ds[:,0,:] = 0\n                    ledger["analytic_one_key_rows"] += '+str(2 if scope=="local" else 8),1)
    for before,after in reversed(seams(2 if scope=="local" else 8)):
        if not after:continue
        if source.count(after)!=1:raise ValueError("One exact pointwise fusion inverse")
        source=source.replace(after,before,1)
    return source
def create(torch,*,scope="local",enabled=False):
    if not enabled:raise RuntimeError("Pointwise fusion requires explicit admission")
    source=render(scope);name=str(Path(__file__).resolve())+":"+scope
    linecache.cache[name]=(len(source),None,source.splitlines(True),name)
    module=ModuleType("private_centered_fused_ds_pack_"+scope);module.__file__=name
    module.__dict__["_fused_pack"]=pointwise(torch,bind_kernel(),scope)
    exec(compile(source,name,"exec"),module.__dict__)
    return module.create(torch,enabled=True)
