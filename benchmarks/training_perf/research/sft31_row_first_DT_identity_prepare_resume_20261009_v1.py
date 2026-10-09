"""Seal small six-process CPU Gloo identity and exact loader source inverse."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import time
from types import SimpleNamespace

HERE=Path(__file__).parent.resolve();ROOT=HERE.parents[2];STEM='sft31-row-first-DTensor-resume-20261009-';started=time.monotonic()
assert os.sched_getaffinity(0)=={46} and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and resource.getrlimit(resource.RLIMIT_AS)[0]<=128*2**20


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_text())


def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


facade_path=HERE/'sft31_row_first_loader_facade_resume_20261009_v1.py';spec=importlib.util.spec_from_file_location('held_source_only_row_loader',facade_path)
facade=importlib.util.module_from_spec(spec);spec.loader.exec_module(facade)
original_source=facade.ORIGINAL.read_text();tree=ast.parse(original_source)
init=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='init_policy')
source=ast.get_source_segment(original_source,init);changed=facade.initializer_source(source)
assert changed.replace(facade.AFTER,facade.BEFORE,1)==source
negative=source.replace('del packed','del different',1)
try:facade.initializer_source(negative)
except ValueError:pass
else:raise AssertionError('Changed original seam accepted')
namespace={};exec(compile(ast.Module(body=[init],type_ignores=[]),str(facade.ORIGINAL),'exec'),namespace)
original=SimpleNamespace(init_policy=namespace['init_policy'])
factory=SimpleNamespace(init_policy=original.init_policy,__file__=str(facade.FACTORY25),make_policy=lambda _:None,bf16_lora_forward=lambda _:None)
prepared=facade.setup(original,factory)
assert prepared.init_policy.__globals__['_row_first_quantized'] is facade.row_first_quantized
assert '_row_first_quantized' in prepared.init_policy.__code__.co_names
assert prepared.make_policy is factory.make_policy and prepared.bf16_lora_forward is factory.bf16_lora_forward
assert 'torch' not in __import__('sys').modules
worker=HERE/'sft31_row_first_DT_identity_worker_resume_20261009_v1.py';compile(ast.parse(worker.read_text()),str(worker),'exec')
row_prep_path=HERE/'sft31-row-first-decode-resume-20261009-preparation-v1.json';row_prep=read(row_prep_path)
gate_path=HERE/'sft31-row-first-decode-resume-20261009-result-v1.json';gate=read(gate_path)
assert gate['status']=='REPRESENTATIVE_ALL_GEOMETRY_ALL6_LOCAL_BF16_DECODE_BITS_PASS'
assert len(gate['representatives'])==8 and all(s['old_slice_and_row_first_bits_equal'] for x in gate['representatives'] for s in x['shards'])
patterns={}
for item in row_prep['representatives']:
    n,k=item['shape'];patterns.setdefault(n,[]).append([n,k])
row_patterns=[{'rows':n,'original_geometries':items} for n,items in sorted(patterns.items())]
real=min(row_prep['representatives'],key=lambda x:x['shape'][0]*x['shape'][1]);assert real['shape']==[2048,5376]
proof=HERE/(STEM+'source-proof-v1.json');write(proof,{'status':'EXACT_LOADER_SOURCE_INVERSE_AND_BINDING_PASS','original_loader':{'path':str(facade.ORIGINAL),'sha256':sha(facade.ORIGINAL)},
    'facade':{'path':str(facade_path),'sha256':sha(facade_path)},'initializer_source_SHA':hashlib.sha256(changed.encode()).hexdigest(),
    'routes':{'one_original_quantized_decode_block_only':True,'exact_inverse':True,'altered_seam_rejected':True,'executed_helper_global_bound':True,
        'factory_make_policy_and_BF16_lora_function_identity_preserved':True,'LoRA_seed7_loop_and_tiedhead_norm_buffers_frozen_original_tail_unchanged':True},
    'cost_scope':'Deduplicate8 original matrix geometries to6 distinctN row-patterns atK8; one smallest real2048x5376 projection exercises actual helper/global reconstruction and parameter/state metadata. No model factory, full8 reconstructions or GPU.',
    'scope':'Source-only proof; no Torch/actual decode/model/GPU action. Gloo and real helper remain futurequalified.',
    'CPU':{'core':46,'math_threads':1,'AS_bytes':resource.getrlimit(resource.RLIMIT_AS)[0],'VmHWM_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'seconds':time.monotonic()-started}})
venv=ROOT/'benchmarks/.venv/lib/python3.12/site-packages'
paths=[worker,facade_path,Path(__file__).resolve(),proof,facade.ORIGINAL,facade.FACTORY25,gate_path,row_prep_path,
    HERE/'sft31-row-first-decode-resume-20261009-admitted-plan-v1.json',
    ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/sft31_row_first_decode_resume_20261009_v1/job.json',
    ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/sft31_row_first_decode_resume_20261009_v1/receipt.json',
    venv/'torch/distributed/tensor/_api.py',venv/'torch/distributed/tensor/placement_types.py',venv/'torch/version.py',
    venv/'compressed_tensors/compressors/pack_quantized/base.py',venv/'compressed_tensors/compressors/pack_quantized/helpers.py',
    venv/'compressed_tensors/quantization/lifecycle/forward.py',venv/'compressed_tensors/quantization/lifecycle/forward_helpers.py',Path(row_prep['config']['path'])]
source={str(p):sha(p) for p in paths}
prep={'schema':'held_CPU_Gloo_row_first_DT_identity_v1','default_off':True,'dispatch_allowed':False,'worker':{'path':str(worker),'sha256':sha(worker)},
    'row_decode_gate':{'path':str(gate_path),'sha256':sha(gate_path)},'representatives':row_prep['representatives'],'row_patterns':row_patterns,'real_fixture':real,
    'checkpoint_identity':row_prep['checkpoint_identity'],'config':row_prep['config'],'source_sha256':source,
    'resources':{'CPU':6,'rank_math_threads':1,'rank_AS_bytes':64*2**30,'rank_RSS_bytes':2**30,'tree_RSS_bytes':8*2**30,'worker_seconds':90,'outer_seconds':120,'output_bytes':2*2**20,'GPU':[]},
    'cost_basis':'8 real geometries decode gate reused. Only6 skinnyN×8 synthetic tensors plusone22MB realBF16 projection/rank, approximately6×6.2MB q/scales realinput and6×22MB full BF16 decode; CPU framework+6processes dominateRSS. Actual completecheckpoint mappings are virtualAS64/rank, no fullpayloadscan. Time90/120 finite, no concurrent sustainedDDR/IO diagnostic authorized by this packet.',
    'schema_rationale':'row_patterns deduplicates original8geometryN cases without claiming full8new reconstruction. real_fixture identifies the smallest actual input exercising loader helper. row_decode_gate reuses earlierall8numeric gate.'}
prep_path=HERE/(STEM+'preparation-v1.json');write(prep_path,prep);ap=HERE/(STEM+'admitted-plan-v1.json')
mf={'label':'sft31_row_first_DT_identity_resume_20261009_v1','kind':'cpu','gpus':[],
    'command':[str(ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',str(worker),'--run','--plan',str(ap),'--output','{output}'],
    'cpu_threads':6,'worker_threads':1,'max_ram_gib':8,'timeout_seconds':120,'environment':{},'default_off':True,'dispatch_allowed':False,'diagnostic_timing':True,
    'decision':'Earn exact CPU DTensor local/global/state/seed semantics and executed row-first helper binding before any fullmodelGPU loaderstartup comparison.',
    'hold_reason':'Root source/resource admission; sixCPU Gloo only; concurrent GRPO120s episode contention budget remains root-owned.',
    'source_sha256':{**source,str(prep_path):sha(prep_path)}}
mf_path=HERE/(STEM+'manifest-v1.json');write(mf_path,mf)
ready=HERE/(STEM+'ready-v1.json');write(ready,{'status':'HELD_CPU_GLOO_ROW_FIRST_DT_IDENTITY_READY','preparation':{'path':str(prep_path),'sha256':sha(prep_path)},
    'manifest':{'path':str(mf_path),'sha256':sha(mf_path)},'worker':prep['worker'],'facade':{'path':str(facade_path),'sha256':sha(facade_path)},'proof':{'path':str(proof),'sha256':sha(proof)},
    'resources':prep['resources'],'root_binding':'Copy protected prep, flags admitted; add root_source_admission={path,sha256}; AP source=prep source+prep pin+reviewpin. MF=AP source+APpin, admittedflags. No new checkpoint/datahash or GPU admission.',
    'CPU':{'seconds':time.monotonic()-started,'VmHWM_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}})
print(json.dumps({'ready':str(ready),'SHA':sha(ready),'prep_SHA':sha(prep_path),'worker_SHA':sha(worker),'facade_SHA':sha(facade_path),'manifest_SHA':sha(mf_path)}))
