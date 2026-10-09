"""Seal held F64 accuracy control, retained references and prospective reader; no dispatch."""
import hashlib
import json
from pathlib import Path
import e2b_query_tiled_attention_fp64_operation_resume_20261008 as worker

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text())
def link(path):return {'path':str(path),'sha256':sha(path)}
def write(path,value):
    if path.exists():assert read(path)==value,'Retained packet differs';return
    with path.open('x') as f:json.dump(value,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')

operation=Path(worker.__file__).resolve();kernel=worker.KERNEL
reader=HERE/'e2b_query_tiled_attention_fp64_readout_resume_20261008.py'
math_source=HERE/'e2b_query_tiled_attention_fp64_CPU_proof_resume_20261008.py'
math_proof=HERE/'e2b-query-tiled-attention-fp64-resume-20261008-CPU-proof-v1.json'
reader_source=HERE/'e2b_query_tiled_attention_fp64_readout_CPU_proof_resume_20261008.py'
reader_proof=HERE/'e2b-query-tiled-attention-fp64-readout-resume-20261008-CPU-proof-v2.json'
proved=read(math_proof);readproved=read(reader_proof)
assert proved['status']=='PASS' and proved['checks_count']==74 and proved['worker_sha256']==sha(operation)
assert proved['kernel_sha256']==sha(kernel) and proved['reader_sha256']==sha(reader) and proved['proof_source_sha256']==sha(math_source)
assert readproved['status']=='PASS' and readproved['checks_count']==39
assert readproved['reader_sha256']==sha(reader) and readproved['worker_sha256']==sha(operation) and readproved['proof_source_sha256']==sha(reader_source)
reduction=HERE/'e2b-query-tiled-KV-partials-readout-resume-20261008-result-v1.json'
assert sha(reduction)=='0414c263bb86de7c3fd56d94288faba256214d756516872824107601e56001ef'
earned=read(worker.OLD_RESULT);oldprep=read(earned['operation']['preparation']['path'])
oldjob=Path(earned['operation']['job']);runtime=oldjob/'worker/tiled-attention-operation.json'
original_binding={'original_operation':earned['operation'],'original_runtime':link(runtime)}
cases=worker.prior(original_binding)
body=worker.source();assert hashlib.sha256(body.encode()).hexdigest()==proved['source_generated_run_sha256']
generated=HERE/'e2b-query-tiled-attention-fp64-resume-20261008-generated-operation-source-v1.txt'
if generated.exists():assert generated.read_text()==body+'\n'
else:
    with generated.open('x') as f:f.write(body+'\n')
contract=HERE/'e2b-query-tiled-attention-fp64-resume-20261008-source-contract-v1.json'
write(contract,{'schema':'e2b_tiled_attention_fp64_accuracy_control_source_contract_v1',
    'original_kernel':link(worker.original.KERNEL),'new_kernel':link(kernel),'kernel_declared_seams':proved['kernel_declared_seams'],
    'original_operation':link(worker.original.__file__),'generated_operation_source':link(generated),
    'generated_operation_body_sha256':hashlib.sha256(body.encode()).hexdigest(),
    'operation_changes':['Load exact source-pinned original input.Q/K/V/gY/mask BF16 instead of generating.',
        'Import new F64 tiled arithmetic; run only F64 candidate and candidate repeat.',
        'Retain original BF16 consumed inputs/incoming/mask and all complete BF16 Y/Q/shared-KV gradients.',
        'Remove original full-row F64 reference contraction; reuse already pinned original full-reference arrays.',
        'Change only new operation schema/output name and retained-reference witness metadata.'],
    'readout_admission_changes':['WORKER executable path','actual runtime output filename','actual runtime output schema'],
    'readout_array_and_strict_metric_sources_unchanged':True,
    'original_input_scale_seeds_masks_loss_and_BF16_output_boundaries_unchanged':True,
    'F64_scope':'Outer Q/K/V casts occur once outside all nonreentrant query512 checkpoints; full-key QK/mask/softmax/AV and their VJP run in F64, including tile/head shared accumulation before original BF16 leaf casts.',
    'precision_control_is_expensive_not_selected_performance':True,
    'repeatability_separate_from_numerical_accuracy':True,'original8192_learner_guard_unchanged':True,'automatic_promotion':False})
files=[operation,kernel,reader,math_source,math_proof,reader_source,reader_proof,Path(__file__),generated,contract,
    worker.OLD_RESULT,reduction,runtime,Path(worker.fixtures.__file__),
    Path(earned['operation']['preparation']['path']),Path(earned['operation']['admitted_plan']['path']),
    Path(earned['operation']['manifest']['path']),oldjob/'receipt.json',oldjob/'launch.json',oldjob/'job.json']
files += [Path(stage['proof']['path']) for stage in cases]
sources={**oldprep['source_sha256'],**{str(p):sha(p) for p in files}}
prep={'schema':'e2b_query_tiled_attention_fp64_accuracy_control_preparation_v1','dispatch_allowed':False,'default_off':True,
    'worker':str(operation),'worker_sha256':sha(operation),'kernel':str(kernel),'kernel_sha256':sha(kernel),
    'physical_GPU':1,'UUID':worker.UUID,'cases':worker.CASES,'policy':worker.POLICY,'source_sha256':sources,
    'CPU_source_semantic_admission_proof':link(math_proof),'CPU_complete_case_reader_proof':link(reader_proof),
    'source_contract':link(contract),'prospective_reader':link(reader),**original_binding,
    'original_strict_failure':link(worker.OLD_RESULT),'earned_reduction_diagnosis':link(reduction),
    'candidate_arithmetic':'Complete F64 tile QK/softmax/AV backward plus F64 outer/shared accumulation, final original BF16 output and leaf-gradient boundaries.',
    'generated_inputs_not_model_capture':True,'reference_recomputed':False,'original_native_and_F32_tiled_rerun':False,
    'decision':'Do the new F64 candidate and its repeat meet every unchanged coordinate, each-row and exact-zero gate against all four retained original full F64 references? Final head-reduction-only repair is already ruled out; this accuracy control tests removal of upstream F32 arithmetic. No learner or performance promotion.',
    'hold_reason':'Root source/live-owner/lease/resource admission required; no new GPU outputs read before prospective reader freezes.',
    'scope':'One SM120 retained generated operation accuracy control; no actual-model13187 accuracy, learner8192 admission, GRPO update, quality or speed claim.',
    'cost_estimate':'Eight fresh F64 tiled forward/autograd calls (four cases times two), including checkpoint recomputation; no native/F32 rerun or complete reference generation. Largest score tile8x512x1025x8=33587200 bytes, with full shared casts/expanded heads and gradients; additional live intermediates remain subject to actual3.5GiB allocator/4GiB added-card caps. F64 throughput is low on consumer cards; expected seconds to tens of seconds,110s worker/120s queue remain hard limits. CPU proof files retain complete outputs only, not timing claims.',
    'worker_max_seconds':110,'queue_max_seconds':120,'allocator_GiB':3.5,'host_RAM_GiB':16,'CPU_threads':1,'GPU_added_cap_MiB':4096,
    'repeatability_is_separate_from_accuracy':True,'automatic_promotion':False,
    'controlled_performance_or_actual13187_numerical_or_GRPO_update_or_quality_admitted':False}
pfile=HERE/'e2b-query-tiled-attention-fp64-resume-20261008-preparation-v1.json';write(pfile,prep)
manifest={'label':'e2b_query_tiled_attention_fp64_resume_20261008_gpu1_v2','kind':'diagnostic','diagnostic_timing':True,
    'dispatch_allowed':False,'default_off':True,'hold_reason':prep['hold_reason'],'decision':prep['decision'],
    'command':[str(ROOT/'benchmarks/.venv/bin/python'),str(operation),'--run','--plan',str(HERE/'e2b-query-tiled-attention-fp64-resume-20261008-admitted-plan-v2.json'),'--output','{output}'],
    'gpus':[1],'cpu_threads':1,'worker_threads':1,'max_ram_gib':16,'timeout_seconds':120,
    'max_gpu_memory_mib':{'1':4096},'environment':{},'source_sha256':{**sources,str(pfile):sha(pfile)}}
mfile=HERE/'e2b-query-tiled-attention-fp64-resume-20261008-manifest-preparation-v1.json';write(mfile,manifest)
cpu={'schema':'e2b_query_tiled_attention_fp64_CPU_readout_preparation_v1','dispatch_admitted':False,'default_off':True,
    'reader':str(reader),'reader_sha256':sha(reader),'CPU_source_semantic_admission_proof':link(math_proof),
    'CPU_complete_case_reader_proof':link(reader_proof),'source_contract':link(contract),'expected_job_label':manifest['label'],
    'operation':None,'cost_limit':{'CPU_threads':1,'RAM_bytes':2*2**30,'worker_seconds':110,'external_seconds':120},
    'source_sha256':{**sources,str(pfile):sha(pfile)},'original_strict_failure':link(worker.OLD_RESULT),'original_case_policy':worker.POLICY,
    'all_original_input_and_full_Y_Q_K_V_arrays_required':True,'all_strict_budgets_unchanged':True,
    'repeatability_is_separate_from_accuracy':True,'original_failure_reinterpreted':False,'automatic_promotion':False,
    'command':[str(ROOT/'benchmarks/.venv/bin/python'),str(reader),'--run','--plan',str(HERE/'e2b-query-tiled-attention-fp64-readout-resume-20261008-admitted-plan-v2.json'),
        '--output',str(HERE/'e2b-query-tiled-attention-fp64-readout-resume-20261008-result-v1.json')],
    'environment':{'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'},
    'hold_reason':'Root binds actual completed operation, exact root metadata and archived source closure before reading new outputs.'}
cfile=HERE/'e2b-query-tiled-attention-fp64-readout-resume-20261008-preparation-v1.json';write(cfile,cpu)
print(json.dumps({'status':'FROZEN_HELD','worker':link(operation),'kernel':link(kernel),'reader':link(reader),
    'GPUpreparation':link(pfile),'manifest':link(mfile),'CPUpreparation':link(cfile),'CPUproof':link(math_proof),
    'readerCPUproof':link(reader_proof),'source_contract':link(contract),'sourcepins':len(sources)},indent=2))
