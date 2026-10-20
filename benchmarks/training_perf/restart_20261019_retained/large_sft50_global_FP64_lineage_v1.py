"""Reuse closed global FP64 evidence only after checking the actual current lineage."""
from datetime import datetime,timezone
import hashlib,json,resource,sys,time
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015';Q=A.parent/'gpu_queue/jobs'
sys.path.insert(0,str(R))
from benchmarks.training_perf import large_sft_fresh_attention_qualification as qualified
def read(path):return json.loads(Path(path).read_text())
def ref(path):
    path=Path(path)
    with path.open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(path),sha256=digest)
def reference(record):assert ref(record['path'])['sha256']==record['sha256'];return read(record['path'])
began=time.monotonic();archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
current=Q/'large-sft50-cache33-model-20261020-v1';job=read(current/'job.json');receipt=read(current/'receipt.json')
assert receipt['exit_code']==0 and not receipt['timed_out']
path=job['command'][job['command'].index('--plan')+1];plan=reference(dict(path=path,sha256=job['source_sha256'][path]))
pilot=read(A/'cache33_readout_v1.json');assert pilot['passed'] and pilot['all18_owned_gradient_words_exact'] and pilot['all880_endpoint_words_exact']
original=reference(plan['fresh_global_attention_operation']);operation=Path(original['job']['path']).parent;op_job=reference(original['job'])
assert qualified.closed(operation)==original,'Re-close all original FP64, full-word, zero and archived-source checks'
op_path=op_job['command'][op_job['command'].index('--plan')+1]
op_plan=read(operation/'sources'/op_job['source_sha256'][op_path]);child=read(operation/'sources'/op_plan['stage_plans'][0]['sha256'])
capture,geometry,capture_evidence,initial=qualified.probe.metadata.load_capture(child['diagnostic_job'],47)
assert geometry[1:]==(32212,4) and capture['lineage']['fixture']==plan['fresh_fixture']
assert capture['lineage']['checkpoint_identity']==plan['checkpoint_identity']
assert initial['initial_adapter_sha256']=='048a222b1920eb22a0d468baff7555a61acd1a46b67aba97bf82df6ef4dad5f8'
shared=set(job['source_sha256'])&set(op_job['source_sha256'])
assert all(job['source_sha256'][name]==op_job['source_sha256'][name] for name in shared),'Shared implementation drift'
required=('large_sft_single_bf16_high_frame.py','large_sft_single_bf16_high_PDS.py','large_sft_single_bf16_token_frame.py',
    'large_sft_single_bf16_global.py','large_sft_global_native_pack_layer.py','large_sft_global_token_forward.py',
    'large_sft_shared_mixed_stage.py','large_sft_static_KV_frame.py','large_sft_static_KV_stage.py')
for name in required:assert str(H/name) in shared,'Required arithmetic/frame source absent from both jobs'
for name in shared:
    digest=job['source_sha256'][name]
    assert ref(name)['sha256']==digest and ref(current/'sources'/digest)['sha256']==digest
runtime_scopes=0
for rank in range(6):
    result=read(current/f'worker/rank{rank}.result.json')
    for row in result['rows']:
        for document in row['documents']:
            for layer in document['execution']['layers']:
                if layer['index']%6==5:
                    assert layer['actual_high_only_PDS_backend']=='sft_single_BF16_high_PDS';runtime_scopes+=1
assert runtime_scopes==180
metrics=[]
for card in (2,5):
    result=read(operation/f'worker/gpu{card}/result.json');assert result['capture_manifest']==capture
    metrics.extend(dict(physical_gpu=card,KV_group=int(head),component=name,**metric)
        for head,row in result['FP64_checks'].items() for name,metric in row['metrics'].items())
assert len(metrics)==32 and all(row['passed'] and row['significant_outlier_count']==0 for row in metrics)
report=dict(schema='large_sft_current_global_FP64_lineage_v1',utc=datetime.now(timezone.utc).isoformat(),source=ref(archive),
    current_job=ref(current/'job.json'),current_receipt=ref(current/'receipt.json'),pilot_readout=ref(A/'cache33_readout_v1.json'),
    original_operation=plan['fresh_global_attention_operation'],original_closed_reader_reproduced=True,
    shared_implementation_pins_checked=len(shared),required_arithmetic_sources={name:job['source_sha256'][str(H/name)] for name in required},
    all_shared_current_and_archived_source_words_unchanged=True,capture_evidence=capture_evidence,capture_lineage=capture['lineage'],
    actual_current_high_only_backend_scopes=runtime_scopes,full_word_or_zero_checks=512,fixed_FP64_metrics=32,actual_model_FP64_metrics=16,
    policy=original['original_FP64_policy'],metrics=metrics,
    worst_relative_L2_by_component={name:max(row['relative_L2'] for row in metrics if row['component'].removeprefix('actual_model_')==name) for name in ('Y','gQ','gK','gV')},
    global_attention_fixed_FP64_qualified_for_retained_representative_inputs=True,
    scope='Actual reset-warmup global47/Doc2 represented BF16 operands/incoming, both architectures, KVgroups0/3 and11fixed positions with all legal keys and contributing queries. Full32head token-frame output/gradient word correspondence and exact-zero incoming. This is operation qualification on retained representative inputs; no universal-input, longer-training or quality claim.',
    inherited_generic_reader_global_arithmetic_flag=pilot['global_arithmetic_fresh_FP64_qualified'],
    inherited_flag_rewritten=False,additional_GPU_run_needed_for_this_unchanged_operation=False,
    CPU_seconds=time.process_time(),wall_seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
    MFU_qualified=False,training_quality_qualified=False,goal_completed=False)
output=A/'current_global_FP64_lineage_v1.json'
with output.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(readout=ref(output),global_representative_FP64_passed=True,shared_source_pins=len(shared),worst_relative_L2=report['worst_relative_L2_by_component'],seconds=report['wall_seconds'])))
