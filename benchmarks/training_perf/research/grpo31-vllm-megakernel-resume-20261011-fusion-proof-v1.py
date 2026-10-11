"""Bounded stdlib source/default-off and BF16 rounding contract proof; no CUDA imports."""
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
ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
PREFIX='grpo31-vllm-megakernel-resume-20261011-fusion-'

def bf16(value):
    bits=struct.unpack('<I',struct.pack('<f',value))[0]
    rounded=(bits+0x7fff+((bits>>16)&1))&0xffff0000
    return struct.unpack('<f',struct.pack('<I',rounded))[0]

spec=importlib.util.spec_from_file_location('candidate',HERE/(PREFIX+'candidate-v1.py'))
candidate=importlib.util.module_from_spec(spec);spec.loader.exec_module(candidate)
for call in (lambda:candidate.bind(None,None),lambda:candidate.compile_candidate(None,arch='sm_89')):
    try:call()
    except RuntimeError:pass
    else:raise AssertionError('Default-off failed')
assert not any(name in sys.modules for name in ('torch','triton','vllm'))
for name in ('candidate','probe','proof'):
    ast.parse((HERE/(PREFIX+name+'-v1.py')).read_text())
source=candidate.CUDA.read_text()
assert source.count('Reduce(storage).Reduce(variance, AddOp{}, blockDim.x)')==2
assert source.count('__float2bfloat16_rn(')==3
assert 'constexpr int H = 5376;' in source and 'constexpr int V = 8;' in source
assert 'cub::BlockReduce<float, 1024>' in source
assert 'rows != 1 && rows != 2' in source
# Explicit witness that eliminating either stored BF16 rounding changes this operation.
rng=random.Random(20261011)
first_boundary_witness=None;second_boundary_witness=None
for _ in range(10000):
    x,w,r=[bf16(rng.uniform(-2,2)) for _ in range(3)]
    inv=rng.uniform(.1,2)
    first=bf16(x*inv*w)
    rounded_sum=bf16(first+r)
    if first_boundary_witness is None and rounded_sum!=bf16(x*inv*w+r):
        first_boundary_witness=[x,w,r,inv,rounded_sum,bf16(x*inv*w+r)]
    if second_boundary_witness is None and float(rounded_sum)**2!=float(first+r)**2:
        second_boundary_witness=[first,r,rounded_sum,float(rounded_sum)**2,float(first+r)**2]
    if first_boundary_witness and second_boundary_witness:break
assert first_boundary_witness and second_boundary_witness
installed=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm'
paths=[HERE/(PREFIX+suffix) for suffix in ('candidate-v1.py','norms-v1.cu','probe-v1.py','proof-v1.py')]+[
 installed/'model_executor/models/gemma4.py',installed/'model_executor/layers/layernorm.py',installed/'kernels/vllm_c.py',
 installed/'model_executor/kernels/linear/mixed_precision/marlin.py',installed/'lora/layers/base_linear.py',
 installed/'lora/punica_wrapper/punica_gpu.py',installed/'lora/ops/triton_ops/lora_expand_op.py',
 installed/'compilation/passes/fusion/add_rms_fusion.py',installed/'config/compilation.py',installed/'_version.py',
 Path('/home/kd/Desktop/proj/vllm_local_build/vllm/csrc/layernorm_kernels.cu'),
 Path('/home/kd/Desktop/proj/vllm_local_build/vllm/csrc/cub_helpers.h')]
pins={str(p):{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths}
read_bytes=sum(v['bytes'] for v in pins.values())
assert read_bytes<32*2**20
flops=2*(5376*43008+21504*5376)
weight_bytes=195084288
report=dict(passed=True,framework_imports=0,GPU_calls=0,compiled=False,source_bytes=read_bytes,
    source_pins=pins,shape={'H':5376,'M':[1,2],'vector_width':8,'threads':672},
    first_BF16_boundary_witness=first_boundary_witness,second_BF16_boundary_witness=second_boundary_witness,
    native_arithmetic_equivalence=False,installed_native_reduction_source_join=False,
    candidate_exact_same_tree_claim=False,operation_numerical_qualified=False,
    actor_compile_fusion_coverage='unknown; installed AddRMSNormPattern can fuse add+second norm',
    MLP_memory_roof={'native_pair_logical_weight_bytes':weight_bytes,'useful_dense_equivalent_FLOPs_M1':flops,
        'useful_FLOPs_per_logical_weight_byte_M1':flops/weight_bytes,
        'condition':'weights read once per pair from DRAM; excludes KV,LoRA,attention,head,launch and cache reuse'},
    planned_traffic={'unfused_chain_logical_bytes_M1':118272,'fused_chain_logical_bytes_M1':64512,
        'logical_bytes_avoided_M1':53760,'measured_HBM_bytes':None},
    status='CPU source/rounding proof only; root must compile and run operation screen')
(HERE/(PREFIX+'proof-v1.json')).write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:report[k] for k in ('passed','source_bytes','compiled','MLP_memory_roof','planned_traffic')}))
