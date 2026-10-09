"""Retained-header geometry/source feasibility and held representative CPU screen."""
import ast
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import resource
import time

HERE=Path(__file__).parent.resolve();ROOT=HERE.parents[2];STEM='sft31-row-first-decode-resume-20261009-';started=time.monotonic()
assert os.sched_getaffinity(0)=={46} and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and resource.getrlimit(resource.RLIMIT_AS)[0]<=128*2**20


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_text())


def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


ledger_path=HERE/'sft31-packed-layer-owner-full-v1-plan.json';ledger=read(ledger_path)
layouts=ledger['layouts'];assert len(layouts)==410
config=ROOT/'models/gemma-4-31b-it-qat-w4a16-ct/config.json';scheme=read(config)['quantization_config']['config_groups']['group_0']['weights']
assert all(scheme[k]==v for k,v in {'num_bits':4,'group_size':32,'strategy':'group','symmetric':True,'actorder':None}.items())
counts=Counter();selected={};local_bytes=[0]*6
worker=HERE/'sft31_row_first_decode_worker_resume_20261009_v1.py';tree=ast.parse(worker.read_text());compile(tree,str(worker),'exec')
functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('require','bounds')];namespace={}
exec(compile(ast.Module(body=functions,type_ignores=[]),'actual-row-bounds','exec'),namespace)
for n in (1,5,6,7,32,2048,4096,8192,16384,21504):
    spans=[namespace['bounds'](n,r) for r in range(6)]
    assert spans[0][0]==0 and spans[-1][1]==n and all(spans[i][1]==spans[i+1][0] for i in range(5))
    assert all(0<=a<=b<=n for a,b in spans) and sum(b-a for a,b in spans)==n
try:namespace['bounds'](1,6)
except ValueError:pass
else:raise AssertionError('Invalid original rank accepted')
for stem,item in sorted(layouts.items()):
    n,k=item['shape'];assert item['q_shape']==[n,k//8] and item['scale_shape']==[n,k//32]
    assert item['q_dtype']=='I32' and item['scale_dtype']=='BF16' and k%32==0
    counts[(n,k)]+=1;selected.setdefault((n,k),{'stem':stem,'shape':[n,k]})
    for rank in range(6):
        a,b=namespace['bounds'](n,rank);local_bytes[rank]+=(b-a)*k*2
assert local_bytes==ledger['memory']['original_dense_local_bytes_by_rank']
total=sum(local_bytes);representatives=list(selected.values());payload=sum(n*k*9//16+16 for n,k in selected)
assert total==58573455360 and payload<2**30
venv=ROOT/'benchmarks/.venv/lib/python3.12/site-packages'
loader=ROOT/'grpo_workstation_lab/adapters/qat_bf16_recomputed_policy_v1.py';loader_text=loader.read_text()
assert 'PackedQuantizationCompressor.decompress(packed, scheme)["weight"]' in loader_text
assert 'generator = torch.Generator(device="cpu").manual_seed(7)' in loader_text
api=venv/'torch/distributed/tensor/_api.py';api_text=api.read_text()
distribute=next(n for n in ast.parse(api_text).body if isinstance(n,ast.FunctionDef) and n.name=='distribute_tensor')
dist_text=ast.get_source_segment(api_text,distribute)
assert dist_text.index('tensor = tensor.to(device_type)')<dist_text.index('local_tensor = Shard._make_shard_tensor(')
feasibility=HERE/(STEM+'feasibility-v1.json')
write(feasibility,{'status':'SOURCE_FEASIBLE_EXACT_ROW_FIRST_DECODE_SCREEN_HELD','geometry_classes':[{'shape':list(shape),'projection_count':count} for shape,count in sorted(counts.items())],
    'all410_projection_original_local_BF16_bytes':local_bytes,'original_dense_matrix_bytes':total,
    'logical_startup_matrix_scope':{'original_full_CPU_decode_and_BF16_outputs_all6_bytes':6*total,'candidate_local_CPU_decode_and_BF16_outputs_all6_bytes':total,
        'original_full_BF16_H2D_tensor_inputs_all6_bytes':6*total,'candidate_exact_local_BF16_H2D_tensor_inputs_all6_bytes':total,
        'potential_avoided_fraction':5/6,'scope':'Source logical full matrix inputs/output materialization only. This is neither physical DRAM/PCIe traffic nor a measured startup gain. Quantized reads/casts/norm/head/LoRA/constructors/native packing/framework/source validation remain separate.'},
    'exact_decode_contract':'Installed unpack_from_int32 packed_dim1: 8 nibble lanes, mask15, offset8, INT8. Original group32 per-row scale BF16; cast INT8 to scale.dtype, multiply in that dtype, BF16 output cast. No zero_point/g_idx/global_scale enters original three-key packed dictionary. Cropping row dimension0 before this exact original decompress commutes with elementwise group dequantization; actual bytes still must be tested.',
    'prospective_loader_branch':{'eligibility':'Only source-bound410 frozen2D packed projections with actual target DTensor placement exactly(Shard(0),), mesh6/row-major contiguous global shape. Reject unknown quant, placement, shape/stride or checkpoint domain; do not silently generalize.',
        'seam':'After original fully_shard/state_dict, obtain mesh-local rank and exact ceil(N/6) unpadded row interval. Get original q/scales, crop rows before original decompress; clone weight_shape and change only first dimension. Cast BF16 as original, copy only local CPU tensor to target CUDA, DTensor.from_local(...target.device_mesh,target.placements,run_check=False,shape=target.shape,stride=target.stride()). Preserve target.requires_grad, strict assign and original final validation.',
        'preserved':'Original full LoRA A seed7 CPU generator iteration and BF16 cast, Bzero, unquantized/norm/scalar paths, ignored tied embedding/head identity, state keys/placements/globalshape/stride/nonpersistent buffers/frozen gates/return mesh. Native prepared CPU/GPU ownership and all forward/backward/update arithmetic remain unchanged.',
        'unqualified':'Actual DTensor local/global/state reconstruction, seed/head equality and full startup performance need source-bound qualification after this representative decode screen. from_local(run_check=False) avoids initialization collective only after each rank earns identical represented checkpoint ownership.'},
    'prior_distinction':'Existing full60 compressed-owner loader deliberately preserves original full decode/cast/distribute; actual full60 owner2.45% slower concerns runtime backward transport, not row-first startup. No source-bound existing row-first trial found in scoped loader/source filenames.',
    'decision':'First CPU representative exact all-geometry/all6-local decode. If any bit/dtype/geometry mismatch, stop. If pass, qualify DTensor reconstruction cheaply before a timestamp-instrumented future initialization; do not replay full6 solely to speculate.',
    'source_scope':'Retained header/layout ledger and current tiny source/config only. No checkpoint/header/payload scan/hash, actual decode, model construction, framework or GPU call during preparation.'})
proof=HERE/(STEM+'source-proof-v1.json');write(proof,{'status':'ROW_CHUNK_SOURCE_AND_LEDGER_PROOF_PASS','worker':{'path':str(worker),'sha256':sha(worker)},
    'fixtures':'10 shapes including uneven/empty final shards, coverage/contiguity/exact row count and invalidrank6 rejection; compiled executed bounds function.',
    'ledger_projection_count':410,'geometry_classes':len(counts),'original_dense_bytes_reconciled':True,'distribute_full_to_device_precedes_sharding':True,
    'no_new_dequant_arithmetic':True,'representation_screen_not_yet_run':True,'source_scope':str(feasibility),
    'CPU':{'core':46,'math_threads':1,'AS_bytes':resource.getrlimit(resource.RLIMIT_AS)[0],'VmHWM_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'seconds':time.monotonic()-started}})
paths=[worker,Path(__file__).resolve(),feasibility,proof,ledger_path,HERE/'sft31-packed-layer-owner-full-v1-cpu-proof.json',
    HERE/'sft31-packed-owner-full-loader-v1.py',loader,config,api,
    ROOT/'grpo_workstation_lab/adapters/qat_bf16_recomputed_policy_v25.py',ROOT/'grpo_workstation_lab/adapters/qat_bf16_recomputed_policy_v22.py',
    venv/'torch/distributed/tensor/placement_types.py',venv/'torch/distributed/fsdp/_fully_shard/_fsdp_param.py',venv/'torch/version.py',
    venv/'compressed_tensors/compressors/pack_quantized/base.py',venv/'compressed_tensors/compressors/pack_quantized/helpers.py',
    venv/'compressed_tensors/quantization/lifecycle/forward.py',venv/'compressed_tensors/quantization/lifecycle/forward_helpers.py',venv/'safetensors/torch.py']
source={str(p):sha(p) for p in paths}
prep={'schema':'held_representative_row_first_CPU_decode_v1','default_off':True,'dispatch_allowed':False,'worker':{'path':str(worker),'sha256':sha(worker)},
    'checkpoint_identity':ledger['checkpoint_identity'],'config':{'path':str(config),'sha256':sha(config)},'representatives':representatives,'source_sha256':source,
    'resources':{'CPU':1,'math_threads':1,'AS_bytes':64*2**30,'RSS_bytes':4*2**30,'worker_seconds':110,'outer_seconds':120,'disk_output_bytes':2*2**20,'represented_input_bytes':2**30,'GPU':[]},
    'cost_basis':'At most one representative per retained geometry, full old CPU decode once then all6 cropped decodes sequentially. RSS4GiB bounds the largest old INT32 unpack/INT8/group/BF16 temporaries and CPU framework. AS64GiB permits original23.265GB dual safe_open/Torch mappings plus runtime (original40GiB mapping failure retained,64GiB source-earned). No fullmodel/fullcheckpoint traversal or dense factory.'}
prep_path=HERE/(STEM+'preparation-v1.json');write(prep_path,prep);ap=HERE/(STEM+'admitted-plan-v1.json');output=HERE/(STEM+'result-v1.json')
mf={'label':'sft31_row_first_decode_resume_20261009_v1','kind':'cpu','gpus':[],
    'command':[str(ROOT/'benchmarks/.venv/bin/python'),str(worker),'--run','--plan',str(ap),'--output',str(output)],
    'cpu_threads':1,'worker_threads':1,'max_ram_gib':4,'timeout_seconds':120,'environment':{},'default_off':True,'dispatch_allowed':False,'diagnostic_timing':True,
    'decision':'Earn exact original BF16 represented local rows for every unique packed projection geometry before any model loader integration or GPU allocation.',
    'hold_reason':'Root resource allocation and source admission required; representative CPU tensors only, no fullmodel.',
    'source_sha256':{**source,str(prep_path):sha(prep_path)}}
mf_path=HERE/(STEM+'manifest-v1.json');write(mf_path,mf)
ready=HERE/(STEM+'ready-v1.json');write(ready,{'status':'HELD_ROW_FIRST_CPU_DECODE_READY','preparation':{'path':str(prep_path),'sha256':sha(prep_path)},
    'manifest':{'path':str(mf_path),'sha256':sha(mf_path)},'worker':prep['worker'],'feasibility':{'path':str(feasibility),'sha256':sha(feasibility)},'proof':{'path':str(proof),'sha256':sha(proof)},
    'resources':prep['resources'],'representative_count':len(representatives),'represented_input_bytes_header_estimate':payload,
    'root_binding':'Copy protected prep; default_off=false/dispatch_allowed=true; add root_source_admission={path,sha256}; AP sources=prep sources+prep pin+review pin. MF=AP sources+AP pin, admittedflags. Original checkpoint stat/header witness reused; no fullcheckpoint hash added.',
    'CPU':{'seconds':time.monotonic()-started,'VmHWM_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}})
print(json.dumps({'ready':str(ready),'SHA':sha(ready),'prep_SHA':sha(prep_path),'worker_SHA':sha(worker),'manifest_SHA':sha(mf_path),'geometry_classes':len(counts),'represented_input_bytes':payload}))
