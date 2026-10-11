"""CPU PREP proof of QKV head geometry, partial NeoX mapping and BF16 norm contract."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import resource
import struct
import sys

resource.setrlimit(resource.RLIMIT_AS,(2**30,)*2)
H=Path(__file__).resolve().parent;R=H.parents[2];P='grpo31-vllm-megakernel-resume-20261011-qkv-'
path=H/(P+'candidate-v1.py');spec=importlib.util.spec_from_file_location('candidate',path);candidate=importlib.util.module_from_spec(spec);spec.loader.exec_module(candidate)
for fn in (lambda:candidate.bind(None,None),lambda:candidate.compile_candidate(None,arch='sm_89')):
    try:fn()
    except RuntimeError:pass
    else:raise AssertionError('Default-off failed')
records=[]
for Q,KV,D,rot in candidate.GEOMETRIES:
    for M in (1,2):
        indices=[set(),set(),set()];inputs=set()
        for row in range(M):
            for head in range(Q+2*KV):
                kind=0 if head<Q else 1 if head<Q+KV else 2
                local=head-(0 if kind==0 else Q if kind==1 else Q+KV)
                for j in range(D):
                    inputs.add(row*(Q+2*KV)*D+head*D+j)
                    indices[kind].add((row*(Q if kind==0 else KV)+local)*D+j)
                    if kind<2 and j<rot:
                        partner=j+rot//2 if j<rot//2 else j-rot//2
                        assert 0<=partner<rot and partner!=j
                        assert (partner+rot//2 if partner<rot//2 else partner-rot//2)==j
        assert inputs==set(range(M*(Q+2*KV)*D))
        assert indices==[set(range(M*Q*D)),set(range(M*KV*D)),set(range(M*KV*D))]
        records.append(dict(Q=Q,KV=KV,D=D,R=rot,M=M,complete_head_axes=True,source_output_bijection=True,
            distinct_K_V_source_slices=True,unrotated_tail=D-rot,input_bytes=M*(Q+2*KV)*D*2,
            output_bytes=M*(Q+2*KV)*D*2,CTAs=M*(Q+2*KV)))
def bf16(x):
    bits=struct.unpack('<I',struct.pack('<f',x))[0];bits=(bits+0x7fff+((bits>>16)&1))&0xffff0000
    return struct.unpack('<f',struct.pack('<I',bits))[0]
rng=random.Random(20261011);witness=None
for _ in range(10000):
    x,w=[bf16(rng.uniform(-2,2)) for _ in range(2)];inv=rng.uniform(.1,2)
    native=bf16(bf16(x*inv)*w);collapsed=bf16(x*inv*w)
    if native!=collapsed:witness=dict(x=x,weight=w,inv_rms=inv,native_IR=native,collapsed_C=collapsed);break
assert witness
class Operand:
    def __init__(self,p,n=8):self.p=p;self.n=n
    def data_ptr(self):return self.p
    def numel(self):return self.n
    def element_size(self):return 2
candidate.require_disjoint([Operand(1024+i*16) for i in range(8)])
try:candidate.require_disjoint([Operand(1024),Operand(1032)])
except ValueError:pass
else:raise AssertionError('Overlap accepted')
for name in ('candidate','probe','proof'):ast.parse((H/(P+name+'-v1.py')).read_text())
source=candidate.CUDA.read_text();assert 'normalized[512]' in source and 'pos<0 || pos>=32768' in source
assert '__float2bfloat16_rn(__bfloat162float(src[j])*inv)' in source
assert 'kind<2 && j<R' in source
v=R/'benchmarks/.venv/lib/python3.12/site-packages/vllm'
paths=[H/(P+s) for s in ('candidate-v1.py','kernel-v1.cu','probe-v1.py','proof-v1.py')]+[v/'ir/ops/layernorm.py',v/'ir/op.py',v/'model_executor/layers/rotary_embedding/base.py',v/'model_executor/layers/rotary_embedding/common.py',v/'model_executor/models/gemma4.py',v/'compilation/passes/fusion/qk_norm_rope_fusion.py',v/'config/vllm.py',Path('/home/kd/Desktop/proj/vllm_local_build/vllm/csrc/pos_encoding_kernels.cu')]
pins={str(p):dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths}
assert not any(n in sys.modules for n in ('torch','vllm','triton'))
report=dict(passed=True,status='CPU_PREP_ONLY',GPU_calls=0,compiled=False,framework_imports=0,geometry_checks=records,
    native_IR_round_before_weight_witness=witness,overlap_rejected=True,model_or_KV_payload_reads=0,
    rope_contract='NeoX BF16 cache; CUDA FP32 rotation then BF16output, not Python BF16 product rounding',
    actor_rotary_binding_verified=False,numerical_qualified=False,performance_qualified=False,source_pins=pins,source_bytes=sum(x['bytes'] for x in pins.values()))
assert report['source_bytes']<32*2**20
(H/(P+'proof-v1.json')).write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:report[k] for k in ('passed','compiled','source_bytes','geometry_checks')}))
