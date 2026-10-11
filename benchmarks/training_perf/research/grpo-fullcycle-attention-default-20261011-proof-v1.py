"""Pure Python represented-FP32 decomposition and source/geometry proof."""
import ast
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import resource
import struct
from types import SimpleNamespace, ModuleType

resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30))
resource.setrlimit(resource.RLIMIT_CPU,(180,180))
HERE=Path(__file__).resolve().parent
PREFIX='grpo-fullcycle-attention-default-20261011-'
path=HERE/(PREFIX+'three-plane-v1.py')
spec=importlib.util.spec_from_file_location('three_plane',path)
candidate=importlib.util.module_from_spec(spec);spec.loader.exec_module(candidate)


def f32(value): return struct.unpack('<f',struct.pack('<f',value))[0]
def bf16(value):
    bits=struct.unpack('<I',struct.pack('<f',value))[0]
    rounded=(bits+0x7fff+((bits>>16)&1))&0xffff0000
    return struct.unpack('<f',struct.pack('<I',rounded))[0]
def planes(a):
    high=bf16(a);residual=f32(a-high);low=bf16(residual)
    return high,low,bf16(f32(residual-low))


class Scalar:
    def __init__(self,value,dtype='FP32'): self.value,self.dtype=value,dtype
    def to(self,dtype): return Scalar(bf16(self.value) if dtype=='BF16' else f32(self.value),dtype)
    def float(self): return self.to('FP32')
    def __sub__(self,other): return Scalar(f32(self.value-other.value))


def main():
    source=candidate.render();variable=candidate.render(variable_tokens=True)
    assert source.index('ds[:,0,:] = 0') < source.index('ds_high,ds_low,ds_third = pack(ds')
    assert 'dp = mm(incoming,gv.transpose(0,1)' in source
    assert 'logits = mm(groupq,groupk.transpose(0,1)' in source
    assert 'groupk,groupv = groupk+pk,groupv+pv' in source
    module=ModuleType('three_plane_cpu_source');exec(compile(variable,'three_plane_geometry','exec'),module.__dict__)
    flags=SimpleNamespace(allow_tf32=False,allow_bf16_reduced_precision_reduction=False,
                          allow_fp16_reduced_precision_reduction=False)
    fake=SimpleNamespace(float32='FP32',bfloat16='BF16',backends=SimpleNamespace(cuda=SimpleNamespace(matmul=flags)),
        are_deterministic_algorithms_enabled=lambda:True,is_deterministic_algorithms_warn_only_enabled=lambda:False)
    core=module.create(fake,enabled=True)
    pack=dict(zip(core.vjp.__code__.co_freevars,[c.cell_contents for c in core.vjp.__closure__]))['pack']
    assert all(p.value==0 for p in pack(Scalar(0),'backward'))
    device=SimpleNamespace(type='cuda')
    def tensor(shape): return SimpleNamespace(shape=shape,dtype='BF16',device=device)
    geometries=[]
    for tokens in (2,255,256,257,512,513,1024,1025,32768):
        for dim,window in ((256,512),(512,None)):
            assert core.validate(tensor((1,8,tokens,dim)),tensor((1,1,tokens,dim)),
                tensor((1,1,tokens,dim)),tensor((1,tokens,8,dim)),window)==(tokens,dim,8)
            rows=module.blocks(tokens,window)
            assert sum(end-start for start,end,_ in rows)==tokens
            assert rows[::-1]==module.blocks(tokens,window,reverse=True)
            assert module.valid_count(0,tokens,window)==1
            geometries.append(dict(tokens=tokens,dim=dim,window=window,blocks=len(rows)))
    rng=random.Random(20261011)
    samples=[0.,-0.,1.,-1.,f32(1+2**-9+2**-18+2**-23)]
    samples += [f32(rng.uniform(-1,1)*2**rng.randrange(-20,21)) for _ in range(10000)]
    dual_errors=[];third_errors=[]
    for a in samples:
        h,l,t=planes(a)
        actual=pack(Scalar(a),'forward')
        assert [p.value for p in actual]==[h,l,t]
        dual=abs(a-math.fsum((h,l)));triple=abs(a-math.fsum((h,l,t)))
        assert triple<=dual
        dual_errors.append(dual);third_errors.append(triple)
    # Products are ideal sums of represented terms, isolating quantization.
    # This is NOT a model of CUDA reduction/rounding or a performance estimate.
    dots=[]
    for _ in range(256):
        a=[f32(rng.uniform(-1,1)) for _ in range(16)]
        b=[bf16(rng.uniform(-1,1)) for _ in a]
        # Include sign-opposed terms to exercise near cancellation.
        a+= [-x for x in a[:-1]];b+=b[:-1]
        reference=math.fsum(x*y for x,y in zip(a,b))
        dual=math.fsum(p*y for x,y in zip(a,b) for p in planes(x)[:2])
        triple=math.fsum(p*y for x,y in zip(a,b) for p in planes(x))
        dots.append(dict(reference=reference,dual_absolute_error=abs(dual-reference),
                         triple_absolute_error=abs(triple-reference)))
    require= candidate.require
    require(max(x['triple_absolute_error'] for x in dots)<=max(x['dual_absolute_error'] for x in dots),
            'Scalar represented-input decomposition screen')
    try: candidate.create(fake)
    except ValueError: pass
    else: raise AssertionError('Default-off rejected')
    report=dict(passed=True,framework_imports=0,GPU_calls=0,model_payload_reads=0,
        source_inverse=True,QK_and_dP_unchanged=True,FP32_sharedKV_fanin_preserved=True,
        analytic_query0_preserved=True,represented_FP32_samples=len(samples),
        max_scalar_dual_error=max(dual_errors),max_scalar_three_error=max(third_errors),
        scalar_three_exact_count=sum(e==0 for e in third_errors),
        max_ideal_dot_dual_error=max(x['dual_absolute_error'] for x in dots),
        max_ideal_dot_three_error=max(x['triple_absolute_error'] for x in dots),
        geometries=geometries,arithmetic_GPU_qualified=False,quality_qualified=False,
        performance_measured=False,source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (path,candidate.BASE,candidate.GEOMETRY)})
    (HERE/(PREFIX+'proof-v1.json')).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('geometries','source_sha256')}))


if __name__=='__main__': main()
