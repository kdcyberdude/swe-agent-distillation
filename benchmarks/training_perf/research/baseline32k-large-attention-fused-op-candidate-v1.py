"""Default-off global dK/dV fusion over the current natural-32K attention core.

BF16 operands and FP32 outputs describe the source contract. Actual CUDA
instructions, register spilling and tensor-pipe utilization require profiling.
"""
import ast
import hashlib
import importlib.util
import linecache
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
BASE = HERE / "baseline32k-large-natural-attention-v1.py"
PINS = {
    "baseline32k-large-natural-attention-v1.py": "d3b7ef3bf4de34c32c491dc7587d85beb3cc68c5b07d9926a48017d9764b7370",
    "grpo-fullcycle-root-default-20261011-local-KV-retirement-v1.py": "5f55708a81221995b30179a6081e68b215435e0e42a778ce3594f31a22a6508e",
    "grpo-fullcycle-root-default-20261011-query-gradient-storage-v1.py": "0157cc7face18fb19a9a34685f336e64e78d27297e29acc5bba3f2f51892d375",
}
CORE_SHA = "bcab71ac4cd957b1b2d24e540638b631c233dd5b6dab91bfb69b4aa0ad2996e5"
POINTWISE_SHA = "87e3658e8696f802801ab985880ec54b470ae058e2c425edb406098d0cd85390"
BEFORE = '''                groupk,groupv = None,None
                for h in range(groups):
                    pk = product(ds_high[h].transpose(0,1),ds_low[h].transpose(0,1),qheads[h],"backward")
                    pv = product(p_high[h].transpose(0,1),p_low[h].transpose(0,1),inheads[h],"backward")
                    if h == 0:
                        groupk,groupv = pk,pv
                    else:
                        groupk,groupv = groupk+pk,groupv+pv
                        ledger["KV_group_adds"] += 2
'''
AFTER = '''                if window is None:
                    groupk,groupv = _fused_kv(ds_high,ds_low,p_high,p_low,qheads,inheads)
                    kv_fusion_ledger["launches"] += 1
                    kv_fusion_ledger["replaced_mm_calls"] += 4*groups
                    kv_fusion_ledger["replaced_group_adds"] += 2*(groups-1)
                    pk = pv = None
                else:
''' + "".join("    " + line if line.strip() else line for line in BEFORE.splitlines(True))
LEDGER_BEFORE = "    fused_ledger = dict(launches=0,elements=0)"
LEDGER_AFTER = LEDGER_BEFORE + '\n    kv_fusion_ledger = dict(launches=0,replaced_mm_calls=0,replaced_group_adds=0)'
RETURN_BEFORE = "fused_ledger=fused_ledger,"
RETURN_AFTER = "fused_ledger=fused_ledger,kv_fusion_ledger=kv_fusion_ledger,"

KERNEL_SOURCE = '''@triton.jit
def _kernel(DH,DL,PH,PL,Q,G,DK,DV,L:tl.constexpr,N:tl.constexpr,
            Q0:tl.constexpr,Q1:tl.constexpr,Q2:tl.constexpr,
            G0:tl.constexpr,G1:tl.constexpr,G2:tl.constexpr,
            BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    keys=tl.program_id(0)*BM+tl.arange(0,BM)
    dims=tl.program_id(1)*BN+tl.arange(0,BN)
    reduction=tl.arange(0,BK)
    total_k=tl.full((BM,BN),0,tl.float32)
    total_v=tl.full((BM,BN),0,tl.float32)
    # Each output coordinate has one CTA. Head order and high/low additions
    # match the native contract; the dot reduction order still needs checking.
    for h in range(8):
        kh=tl.full((BM,BN),0,tl.float32)
        kl=tl.full((BM,BN),0,tl.float32)
        vh=tl.full((BM,BN),0,tl.float32)
        vl=tl.full((BM,BN),0,tl.float32)
        for block in range(tl.cdiv(L,BK)):
            rows=block*BK+reduction
            plane=h*L*N+rows[:,None]*N+keys[None,:]
            live=(rows[:,None]<L)&(keys[None,:]<N)
            dh=tl.trans(tl.load(DH+plane,live,other=0))
            dl=tl.trans(tl.load(DL+plane,live,other=0))
            ph=tl.trans(tl.load(PH+plane,live,other=0))
            pl=tl.trans(tl.load(PL+plane,live,other=0))
            q=tl.load(Q+h*Q0+rows[:,None]*Q1+dims[None,:]*Q2,
                (rows[:,None]<L)&(dims[None,:]<512),other=0)
            g=tl.load(G+h*G0+rows[:,None]*G1+dims[None,:]*G2,
                (rows[:,None]<L)&(dims[None,:]<512),other=0)
            kh=tl.dot(dh,q,kh,input_precision="ieee",out_dtype=tl.float32)
            kl=tl.dot(dl,q,kl,input_precision="ieee",out_dtype=tl.float32)
            vh=tl.dot(ph,g,vh,input_precision="ieee",out_dtype=tl.float32)
            vl=tl.dot(pl,g,vl,input_precision="ieee",out_dtype=tl.float32)
        part_k=tl.inline_asm_elementwise("add.rn.f32 $0, $1, $2;","=f,f,f",
            [kh,kl],dtype=tl.float32,is_pure=True,pack=1)
        part_v=tl.inline_asm_elementwise("add.rn.f32 $0, $1, $2;","=f,f,f",
            [vh,vl],dtype=tl.float32,is_pure=True,pack=1)
        if h==0:
            total_k=part_k
            total_v=part_v
        else:
            total_k=tl.inline_asm_elementwise("add.rn.f32 $0, $1, $2;","=f,f,f",
                [total_k,part_k],dtype=tl.float32,is_pure=True,pack=1)
            total_v=tl.inline_asm_elementwise("add.rn.f32 $0, $1, $2;","=f,f,f",
                [total_v,part_v],dtype=tl.float32,is_pure=True,pack=1)
    offset=keys[:,None]*512+dims[None,:]
    live=(keys[:,None]<N)&(dims[None,:]<512)
    tl.store(DK+offset,total_k,live)
    tl.store(DV+offset,total_v,live)
'''


def native():
    for name, expected in PINS.items():
        raw = (HERE / name).read_bytes()
        if len(raw) > 65536 or hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("Frozen current attention route: " + name)
    spec = importlib.util.spec_from_file_location("private_current_natural_attention", BASE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sources():
    core, pointwise, provider = native().sources()
    if (hashlib.sha256(core.encode()).hexdigest() != CORE_SHA or
            hashlib.sha256(pointwise.encode()).hexdigest() != POINTWISE_SHA):
        raise ValueError("Exact current rendered core/pointwise contract")
    changed = core
    seams = ((BEFORE, AFTER), (LEDGER_BEFORE, LEDGER_AFTER), (RETURN_BEFORE, RETURN_AFTER))
    for before, after in seams:
        if changed.count(before) != 1:
            raise ValueError("One exact KV-fusion seam")
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(seams):
        if inverse.count(after) != 1:
            raise ValueError("One exact KV-fusion inverse seam")
        inverse = inverse.replace(after, before, 1)
    if inverse != core:
        raise ValueError("Whole native core inverse")
    ast.parse(changed)
    ast.parse(KERNEL_SOURCE)
    return changed, pointwise, provider


def bind_kernel():
    import triton
    import triton.language as tl
    if (triton.__version__ != "3.7.1" or Path(triton.__file__).resolve() !=
            HERE.parent.parent / ".venv/lib/python3.12/site-packages/triton/__init__.py"):
        raise ValueError("Pinned training Triton3.7.1 only")
    name = str(Path(__file__).resolve()) + ":fused_KV_kernel"
    linecache.cache[name] = (len(KERNEL_SOURCE), None, KERNEL_SOURCE.splitlines(True), name)
    module = ModuleType("private_global_dual_KV_kernel")
    module.__file__ = name
    module.__dict__.update(triton=triton, tl=tl)
    exec(compile(KERNEL_SOURCE, name, "exec"), module.__dict__)
    return module._kernel


def contraction(torch, kernel):
    def call(dh, dl, ph, pl, q, g):
        shape = tuple(dh.shape)
        if (len(shape) != 3 or shape[0] != 8 or not 1 <= shape[1] <= 256 or
                not 1 <= shape[2] <= 32768 or any(tuple(x.shape) != shape for x in (dl, ph, pl)) or
                tuple(q.shape) != (8, shape[1], 512) or tuple(g.shape) != tuple(q.shape)):
            raise ValueError("Current global G8/D512/query256 contraction geometry")
        operands = (dh, dl, ph, pl, q, g)
        if any(x.dtype != torch.bfloat16 or x.device.type != "cuda" or x.device != dh.device for x in operands):
            raise ValueError("Same-device represented BF16 contraction operands")
        if any(not x.is_contiguous() for x in (dh, dl, ph, pl)) or any(s <= 0 for x in (q, g) for s in x.stride()):
            raise ValueError("Contiguous packed planes/positive Q,G strides; no implicit staging")
        length, nkeys = shape[1:]
        dk = torch.empty((nkeys, 512), dtype=torch.float32, device=dh.device)
        dv = torch.empty_like(dk)
        kernel[((nkeys + 63) // 64, 8)](dh, dl, ph, pl, q, g, dk, dv, length, nkeys,
            *q.stride(), *g.stride(), BM=64, BN=64, BK=32, num_warps=8,
            enable_fp_fusion=False, enable_reflect_ftz=False)
        return dk, dv
    return call


def create(torch, *, enabled=False):
    if not enabled:
        raise RuntimeError("Explicit root-admitted operation required")
    core, pointwise, provider = sources()
    namespace = {}
    exec(compile(pointwise, __file__ + ":geometry", "exec"), namespace)
    module = ModuleType("private_current_global_KV_fusion")
    module.__dict__["_fused_pack"] = namespace["_pointwise"](torch, provider._bind_kernel())
    module.__dict__["_fused_kv"] = contraction(torch, bind_kernel())
    exec(compile(core, __file__ + ":core", "exec"), module.__dict__)
    return provider._load("fill").create(torch, module.create(torch, enabled=True), enabled=True)


if __name__ == "__main__":
    sources()
    print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"CUDA_compiled":false}')
