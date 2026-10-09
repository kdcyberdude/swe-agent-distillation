"""Seal held numerical and actual-shape memory packets; never dispatch."""
import copy
import json
from pathlib import Path
import hashlib
from e2b_query_tiled_attention_operation_resume_20261008 import POLICY as OP_POLICY,CASES,UUID as OP_UUID
from e2b_query_tiled_attention_fullmodel_memory_resume_20261008 import POLICY as MEM_POLICY,UUID as MEM_UUID
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]

def sha(p):
    with Path(p).open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def link(p):return {'path':str(p),'sha256':sha(p)}
def write(p,x):
    with Path(p).open('x') as s:json.dump(x,s,indent=2,sort_keys=True,allow_nan=False);s.write('\n')
def source(paths):return {str(p):sha(p) for p in paths}

old=read(HERE/'e2b-graph-cycle-resume-fullmodel-memory-resume-20261008-preparation-v1.json')
earned=HERE/'e2b-graph-cycle-resume-pending5-readout-resume-20261008-result-v1.json';prefix=read(earned)
assert sha(earned)=='50dda36b4c62384f34314dffd10ba830017b9541ef156308b6b7117919bb7d44'
assert max(r['maximum_full_tokens'] for r in prefix['records'])==13187
record=prefix['records'][4]['record']
mathproof=HERE/'e2b-query-tiled-attention-resume-20261008-CPU-proof-v1.json'
readproof=HERE/'e2b-query-tiled-attention-readout-resume-20261008-CPU-proof-v1.json'
kernel=HERE/'e2b_query_tiled_attention_resume_20261008.py';opworker=HERE/'e2b_query_tiled_attention_operation_resume_20261008.py'
memworker=HERE/'e2b_query_tiled_attention_fullmodel_memory_resume_20261008.py';reader=HERE/'e2b_query_tiled_attention_readout_resume_20261008.py'
common_paths=[kernel,mathproof,readproof,HERE/'e2b_query_tiled_attention_CPU_proof_resume_20261008.py',
    HERE/'e2b_query_tiled_attention_readout_CPU_proof_resume_20261008.py',
    HERE/'e2b-query-tiled-attention-fullmodel-memory-resume-20261008-source-seams-v1.json',Path(__file__),
    HERE/'e2b_attention_candidate_v2_integration.py',HERE/'e2b_actor_density_v1.py',HERE/'e2b_owner_snapshot_v2.py',
    ROOT/'benchmarks/gpu_setup/run.py',ROOT/'benchmarks/training_perf/gpu_queue.py',
    HERE/'e2b_graph_cycle_resume_memory_modeling_gemma4_resume_20261008.txt']
strategy=read(HERE/'e2b-graph-cycle-resume-tiled-attention-memory-strategy-resume-20261008-v1.json')
correction={'schema':'e2b_tiled_attention_actual_prefix6_geometry_addendum_v2','basis':link(HERE/'e2b-graph-cycle-resume-tiled-attention-memory-strategy-resume-20261008-v1.json'),
    'earned_prefix6':link(earned),'all6_actual_real_rewards':[0]*6,'maximum_full_tokens':13187,'attempt_index':4,'segment_index':7,
    'actual_prompt_tokens':12755,'actual_actions':432,'original_per_call_output_cap':512,
    'correction':'Frozen strategy v1 illustrative phrase512 realactions is wrong for the longest retained segment; actual incoming unit-VJP spans432 realaction positions. No input truncation or reward change.',
    'arithmetic':'All original full-key additive mask rows retained; casts outside inner query checkpoints; original score-only caller discards attention weights.',
    'expected_gain':'Avoid quadratic saved attention probabilities and scores by query512 nested checkpoint; actual peak/runtime unmeasured. Additional recomputation may increase runtime; no wholecycle speed prediction.',
    'old_8192_guard_unchanged':True,'candidate_qualified':False,'hardware_limit_reached':False}
strategyfile=HERE/'e2b-graph-cycle-resume-tiled-attention-memory-strategy-resume-20261008-v2.json';write(strategyfile,correction);common_paths.append(strategyfile)

opprep={'schema':'e2b_query_tiled_generated_attention_numerical_preparation_v1','dispatch_allowed':False,'default_off':True,
    'hold_reason':'Root source/resource/owner/lease review; source-only CPU qualification does not establish CUDA numerical accuracy.',
    'worker':str(opworker),'worker_sha256':sha(opworker),'kernel_sha256':sha(kernel),'physical_GPU':1,'UUID':OP_UUID,'cases':CASES,'policy':OP_POLICY,
    'CPU_math_proof':link(mathproof),'independent_readout_CPU_proof':link(readproof),'prospective_reader':link(reader),
    'decision':'Screen query512 native-F32 attention FWD/shared-GQA8 VJP against same represented BF16 operands/incoming with full F64 refs, both original native and candidate; no long-model memory/quality/update claim.',
    'input_scope':'Deterministic generated local/global T513/T1025,D256/D512 BF16, declared scale.125; actual13187 weights/activations NOT represented.',
    'source_closure_scope':'Direct project source/helpers, policy and installed Gemma4 source COPY archived. Full installed Torch/Transformers/shared-library import closure not claimed. No custom compiler/JIT implementation.',
    'source_sha256':source(common_paths+[opworker,reader,HERE/'sft31_sdpa_fp64_reference_v1.py',HERE/'sft31_attention_tail_audit_v1.py',HERE/'e2b_gelu_product_backward_readout_resume_20261008.py']),
    'automatic_promotion':False,'quality_or_actual_GRPO_qualification':False}
opfile=HERE/'e2b-query-tiled-attention-operation-resume-20261008-preparation-v1.json';write(opfile,opprep)
mem=copy.deepcopy(old)
for key in ['source_sha256']:mem.pop(key)
mem.update(schema='e2b_query_tiled_actual13187_fullmodel_memory_preparation_v1',worker=str(memworker),worker_sha256=sha(memworker),
    kernel_sha256=sha(kernel),policy=MEM_POLICY,earned_record_readout=link(earned),record=record,partial_group_rewards=[0]*6,
    CPU_source_proof=link(readproof),CPU_math_proof=link(mathproof),actual_geometry_addendum=link(strategyfile),
    decision='Measure actual full13187 query512 nonreentrant attention checkpoint policy FWD+unit selected-score localVJP memory, preserving all IDs/masks/432 realactions; no actual GRPO update or8192 admission.',
    represented_input='Earned attempt4 segment7 prompt12755+actions432 unchanged; declared unit-score incoming only for memory, no reward/advantage.',
    native_route='OriginalBF16 model35q15v rank32/initialLoRA/nativeV5 FP32 headchunk128/outer checkpoint; only nativeF32 attention query512 nested checkpoints, sharedF32 Q/K/V cast outside tiles; no attention weights exported in original score-only caller.',
    hold_reason='Root source/resource/owner/lease admission; unqualified arithmetic memory diagnostic; generated numerical screen separately needed before candidate integration.',
    higher_precision_accuracy_qualified=False,all_K6_or_variance_qualified=False,automatic_promotion=False)
mem['source_sha256']={p:h for p,h in old['source_sha256'].items() if p not in [old['record']['path'],old['earned_record_readout']['path'],old['worker'],old['CPU_source_proof']['path']]}
mem['source_sha256'].update(source(common_paths+[memworker,earned,Path(record['path'])]))
memfile=HERE/'e2b-query-tiled-attention-fullmodel-memory-resume-20261008-preparation-v1.json';write(memfile,mem)

def manifest(prep,plan,gpu,cap,label,timing):
    return {'label':label,'kind':'diagnostic','diagnostic_timing':timing,'dispatch_allowed':False,'default_off':True,'hold_reason':prep['hold_reason'],
        'decision':prep['decision'],'command':[str(ROOT/'benchmarks/.venv/bin/python'),prep['worker'],'--run','--plan',str(plan),'--output','{output}'],
        'gpus':[gpu],'cpu_threads':1,'worker_threads':1,'max_ram_gib':16,'timeout_seconds':120,'max_gpu_memory_mib':{str(gpu):cap},
        'environment':{},'source_sha256':{**prep['source_sha256'],str(opfile if gpu==1 else memfile):sha(opfile if gpu==1 else memfile)}}
for kind,prep,gpu,cap,label,timing in [('operation',opprep,1,4096,'e2b_query_tiled_attention_operation_resume_20261008_gpu1_v2',True),
    ('fullmodel-memory',mem,0,30000,'e2b_query_tiled_actual13187_fullmodel_memory_resume_20261008_gpu0_v2',False)]:
    write(HERE/f'e2b-query-tiled-attention-{kind}-resume-20261008-manifest-preparation-v1.json',
        manifest(prep,HERE/f'e2b-query-tiled-attention-{kind}-resume-20261008-admitted-plan-v2.json',gpu,cap,label,timing))
readprep={'schema':'e2b_query_tiled_attention_readout_preparation_v1','dispatch_admitted':False,'default_off':True,
    'reader':str(reader),'reader_sha256':sha(reader),'CPU_math_proof':link(mathproof),'CPU_reader_proof':link(readproof),'operation':None,
    'expected_job_label':'e2b_query_tiled_attention_operation_resume_20261008_gpu1_v2',
    'operation_binding_schema':{'job':'exact queue path','preparation':'path/sha','admitted_plan':'path/sha','manifest':'path/sha',
        'root_metadata':'EXACT admitted plan fields absentheldprep','root_sources':'EXACT source additions excluding own heldpreparation'},
    'policy':OP_POLICY,'cost_limit':{'CPU_threads':1,'max_RAM_bytes':2*2**30,'internal_seconds':110,'external_seconds':120},
    'source_sha256':source(common_paths+[opworker,reader,HERE/'sft31_sdpa_fp64_reference_v1.py',HERE/'sft31_attention_tail_audit_v1.py',HERE/'e2b_gelu_product_backward_readout_resume_20261008.py']),
    'no_automatic_training_or_quality_promotion':True,'actual13187_model_accuracy_qualified':False}
write(HERE/'e2b-query-tiled-attention-readout-resume-20261008-preparation-v1.json',readprep)
print(json.dumps({'status':'HELD_PACKETS_PREPARED','operation_preparation':link(opfile),'memory_preparation':link(memfile),'readout_preparation':link(HERE/'e2b-query-tiled-attention-readout-resume-20261008-preparation-v1.json')}))
