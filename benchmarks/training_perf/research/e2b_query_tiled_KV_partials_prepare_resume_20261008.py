"""Seal held same-input KV partial operation and prospective CPU reader; no dispatch."""
import ast
import copy
import hashlib
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text())
def link(path):return {'path':str(path),'sha256':sha(path)}
def write(path,value):
    if path.exists():
        assert read(path)==value,'Existing retained metadata differs';return
    with path.open('x') as f:json.dump(value,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')

import e2b_query_tiled_KV_partials_operation_resume_20261008 as worker
oldresult=read(worker.OLD_RESULT);oldprep=read(oldresult['operation']['preparation']['path'])
oldjob=Path(oldresult['operation']['job']);runtime_path=oldjob/'worker/tiled-attention-operation.json';runtime=read(runtime_path)
observer=HERE/'e2b_query_tiled_KV_partials_resume_20261008.py';operation=Path(worker.__file__).resolve()
reader=HERE/'e2b_query_tiled_KV_partials_readout_resume_20261008.py'
proof=HERE/'e2b-query-tiled-KV-partials-resume-20261008-CPU-proof-v1.json';source=HERE/'e2b_query_tiled_KV_partials_CPU_proof_resume_20261008.py'
passed=read(proof);assert passed['status']=='PASS' and passed['checks_count']==70
assert passed['worker_sha256']==sha(operation) and passed['observer_sha256']==sha(observer) and passed['reader_sha256']==sha(reader)
assert passed['proof_source_sha256']==sha(source)
body=worker.source();generated=HERE/'e2b-query-tiled-KV-partials-resume-20261008-generated-operation-source-v1.txt'
if generated.exists():assert generated.read_text()==body+'\n'
else:
    with generated.open('x') as f:f.write(body+'\n')
seams=HERE/'e2b-query-tiled-KV-partials-resume-20261008-source-contract-v1.json'
write(seams,{'schema':'e2b_tiled_KV_partials_passive_source_contract_v1','original_operation_worker':link(worker.original.__file__),
    'actual_generated_run_source':link(generated),'generated_run_body_sha256':hashlib.sha256(body.encode()).hexdigest(),
    'original_native_forward':link(HERE/'e2b_attention_candidate_v2_integration.py'),'original_tiled_forward':link(worker.KERNEL),
    'changes':['Load source-pinned original input.Q/K/V/gY/mask BF16 instead of repeating generation.',
        'Record FP32 repeat_kv expanded and shared incoming gradients via return-None passive hooks.',
        'Retain unchanged native/tiled/repeat complete BF16 Y/gQ/shared-KV gradients.',
        'Remove only old full-output F64 reference contraction; reuse exact original reference file.',
        'Change output schema/name and record original proof/observer witnesses.'],
    'readout_admission_exact_original_body_seams':['WORKER path global','runtime output filename','runtime output schema'],
    'readout_array_parser_only_extension':'Add F32/4-byte dtype and mmap type; original extent/hash/shape/gap/coverage checks unchanged.',
    'observer_forward_or_backward_tensor_replaced':False,'private_methods_and_precision_flags_restored':True,
    'head_partial_scope':'Combined per-head F32 gradients already include any tile accumulation. Capture immediately before shared repeat_kv reduction and capture actual F32 result after that reduction, before BF16 leaf rounding.',
    'same_partial_reduction_diagnostic':'Full arrays: F64 head sum then direct F64->BF16 RNE. Fixed coordinates: exact signed dyadic sum of eight F32 partials with independently pinned rne_dyadic helper, no F64->F32 double-round.',
    'all_original_strict_budgets_unchanged':True,'original8192_guard_unchanged':True,'promotion_eligible':False})
files=[operation,observer,reader,proof,source,Path(__file__),generated,seams,worker.OLD_RESULT,runtime_path,
    HERE/'e2b_query_tiled_attention_readout_resume_20261008.py',HERE/'e2b_query_tiled_attention_readout_CPU_proof_resume_20261008.py',
    HERE/'e2b_compact_dyadic_floor_resume_20261008.py',HERE/'e2b-compact-dyadic-floor-resume-20261008-cpu-proof-v1.json',
    Path(oldresult['operation']['preparation']['path']),Path(oldresult['operation']['admitted_plan']['path']),
    Path(oldresult['operation']['manifest']['path']),oldjob/'receipt.json',oldjob/'launch.json',oldjob/'job.json']
files += [Path(stage['proof']['path']) for stage in runtime['cases']]
sources={**oldprep['source_sha256'],**{str(p):sha(p) for p in files}}
prep={'schema':'e2b_query_tiled_KV_partials_operation_preparation_v1','dispatch_allowed':False,'default_off':True,
    'worker':str(operation),'worker_sha256':sha(operation),'observer':link(observer),'kernel':str(worker.KERNEL),'kernel_sha256':sha(worker.KERNEL),
    'physical_GPU':1,'UUID':worker.UUID,'cases':worker.CASES,'policy':worker.POLICY,'source_sha256':sources,
    'CPU_source_hook_admission_proof':link(proof),'source_contract':link(seams),'prospective_reader':link(reader),
    'original_operation':oldresult['operation'],'original_runtime':link(runtime_path),'original_strict_failure':link(worker.OLD_RESULT),
    'fixed_failure_coordinates':worker.TARGETS,'generated_inputs_not_model_capture':True,'reference_recomputed':False,
    'decision':'Require passive recorder full BF16 output/gradient equality against the earned old native/tiled/repeat cases. Diagnose the two fixed KV failures from actual expanded/shared F32 gradients and a same-partial F64/exact-scalar reduction, preserving all original strict gates.',
    'hold_reason':'Root source/live-owner/lease/resource admission required; no actual new partials or metrics read before prospective reader freezes.',
    'scope':'One SM120 operation-only diagnostic, no whole-model13187 numerical or learner8192 admission, no training/quality/performance promotion.',
    'cost_estimate':'Reuse all4 represented original inputs/references;12 BF16 forward/autograd calls, no new F64 attention contraction. Max case new recorder ~160MB CPU proof; original allocator3.5GiB/card4GiB and host16GiB/oneCPU110worker120queue unchanged. Host-copy instrumentation is diagnostic, no speed measurement.',
    'worker_max_seconds':110,'queue_max_seconds':120,'allocator_GiB':3.5,'host_RAM_GiB':16,'CPU_threads':1,'GPU_added_cap_MiB':4096,
    'automatic_promotion':False,'controlled_performance_or_actual13187_numerical_or_GRPO_update_or_quality_admitted':False}
pfile=HERE/'e2b-query-tiled-KV-partials-resume-20261008-preparation-v1.json';write(pfile,prep)
manifest={'label':'e2b_query_tiled_KV_partials_resume_20261008_gpu1_v2','kind':'diagnostic','diagnostic_timing':True,
    'dispatch_allowed':False,'default_off':True,'hold_reason':prep['hold_reason'],'decision':prep['decision'],
    'command':[str(ROOT/'benchmarks/.venv/bin/python'),str(operation),'--run','--plan',str(HERE/'e2b-query-tiled-KV-partials-resume-20261008-admitted-plan-v2.json'),'--output','{output}'],
    'gpus':[1],'cpu_threads':1,'worker_threads':1,'max_ram_gib':16,'timeout_seconds':120,'max_gpu_memory_mib':{'1':4096},
    'environment':{},'source_sha256':{**sources,str(pfile):sha(pfile)}}
mfile=HERE/'e2b-query-tiled-KV-partials-resume-20261008-manifest-preparation-v1.json';write(mfile,manifest)
cpu={'schema':'e2b_query_tiled_KV_partials_CPU_readout_preparation_v1','dispatch_admitted':False,'default_off':True,
    'reader':str(reader),'reader_sha256':sha(reader),'CPU_source_hook_admission_proof':link(proof),'source_contract':link(seams),
    'expected_job_label':manifest['label'],'operation':None,'cost_limit':{'CPU_threads':1,'RAM_bytes':2*2**30,'worker_seconds':110,'external_seconds':120},
    'source_sha256':{**sources,str(pfile):sha(pfile)},'original_strict_failure':link(worker.OLD_RESULT),
    'original_case_policy':worker.POLICY,'fixed_failure_coordinates':worker.TARGETS,
    'fresh_all_Y_Q_K_V_BF16_bytes_match_earned_before_interpretation':True,'same_partial_F64_hybrids_diagnostic_only':True,
    'original_failure_or_budgets_reinterpreted':False,'automatic_promotion':False,
    'hold_reason':'Root must bind actual completed operation/root metadata/source archive before CPU reads new outputs.'}
cfile=HERE/'e2b-query-tiled-KV-partials-readout-resume-20261008-preparation-v1.json';write(cfile,cpu)
print(json.dumps({'status':'FROZEN_HELD','worker':link(operation),'observer':link(observer),'reader':link(reader),
    'GPUpreparation':link(pfile),'manifest':link(mfile),'CPUpreparation':link(cfile),'proof':link(proof),'source_contract':link(seams),'sourcepins':len(sources)},indent=2))
