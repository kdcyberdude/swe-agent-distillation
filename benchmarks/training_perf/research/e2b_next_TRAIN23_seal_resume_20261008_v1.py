"""Seal canonical TRAIN23 and prepare a held exact upstream/snapshot reset."""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def ref(path):return dict(path=str(path),sha256=sha(path))
def require(ok,message):
    if not ok:raise ValueError(message)
def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def main():
    began=time.monotonic();require(os.environ.get('CUDA_VISIBLE_DEVICES','')=='' and os.sched_getaffinity(0)=={44},'EmptyCUDA/sourceCPU44 required')
    partition=ROOT/'grpo_workstation_lab/configs/evaluation_contract_family_partition_v3.json';index=ROOT/'benchmarks/task_ids.json';dataset=ROOT/'data/tasks.jsonl'
    old=HERE/'e2b-next-TRAIN20-independent-selection-resume-20261008-prespec-v1.json';prior=json.loads(old.read_text())
    for p in (partition,index,dataset):require(sha(p)==prior['sources'][str(p)],'Original canonical source changed')
    roles={task['instance_id']:label for label,clusters in json.loads(partition.read_text())['partitions'].items() for cluster in clusters for task in cluster['tasks']}
    selected=min((n,t) for n,t in enumerate(json.loads(index.read_text()),1) if n>20 and roles.get(t)=='train');require(selected==(23,'fastapi_15023'),'Original next canonical TRAIN membership required')
    rows=[]
    with dataset.open('rb') as stream:
        for n,line in enumerate(stream,1):
            raw=line.rstrip(b'\n');task=json.loads(raw)
            if task['instance_id']==selected[1]:rows.append((n,raw,task))
    require(len(rows)==1,'Unique original task dataset record required');line,raw,task=rows[0]
    require(task['repo']=='fastapi/fastapi' and task['base_commit']=='c0836dc1b7f4ba91e9563c8c4ccd0ebe655bc914','Original FastAPI repository/base required')
    earned=HERE/'e2b-next-TRAIN20-suffix-independent-readout-resume-20261008-result-v2.json';p=json.loads(earned.read_text())
    require(p['task_number']==20 and p['task_id']=='rich_3777' and p['all6_qualified'] is True and p['completed_indices']==list(range(6))
        and p['actual_real_rewards']==[0.]*6 and p['population_reward_variance']==0 and p['original_zero_variance_skip_required'] is True and p['optimizer_updates'] is None,
        'Earned original complete TRAIN20 uniform-skip group required')
    spec=dict(schema='next_original_SMALL_TRAIN_K6_independent_selection_v1',status='HELD_EXACT_RESET_AND_ROOT_SOURCE_ADMISSION_PENDING',default_off=True,dispatch_admitted=False,
        task_number=23,instance_id=task['instance_id'],selection_rule='Smallest canonical number>20 in the original frozen v3 TRAIN partition; no selected-task outcomes inspected.',
        sources={str(f):sha(f) for f in (partition,index,dataset)},inherited_recipe_prespec=ref(old),previous_complete_original_group=ref(earned),
        dataset_row=dict(path=str(dataset),line_number=line,raw_line_sha256=hashlib.sha256(raw).hexdigest(),repo=task['repo'],base_commit=task['base_commit'],created_at=task['created_at']),
        snapshot_stat=dict(path=str(ROOT/'data/snapshots/fastapi_15023.tgz'),compressed_size_bytes=(ROOT/'data/snapshots/fastapi_15023.tgz').stat().st_size),
        seeds=prior['seeds'],group_size=6,collection_limits=prior['collection_limits'],collection_resource_proposal=prior['collection_resource_proposal'],
        summary_input_protocol=prior['summary_input_protocol'],Docker_image_alias_contract=prior['Docker_image_alias_contract'],initial_policy_unchanged=True,
        original_strict_binary_grader_unchanged=True,reward_or_variance_assumed=False,selected_task_outcomes_read=False,
        GPU_HTTP_Docker_framework_snapshot_extraction_calls=0)
    prespec=HERE/'e2b-next-TRAIN23-independent-selection-resume-20261008-prespec-v1.json';write(prespec,spec)
    old_reset=HERE/'e2b_next_TRAIN20_snapshot_reset_resume_20261008.py';before=old_reset.read_text()
    patches=[('TRAIN20','TRAIN23'),('rich_3777','fastapi_15023'),('Textualize/rich','fastapi/fastapi'),
        ('49117ced6648a432d85951f72dce777038f6ce09',task['base_commit']),('5ea0ee81930bc4b9a7709c5c9cae2161340d7997b8f333afda5e5f27e46220ec',sha(prespec)),
        ("'task_number':20","'task_number':23"),('256*2**20','512*2**20'),('signal.alarm(110)','signal.alarm(180)'),('<= 2**30','<= 4*2**30'),("'external_seconds':120,'worker_seconds':110","'external_seconds':210,'worker_seconds':180")]
    after=before
    for a,b in patches:require(a in after,'Unique inherited reset source binding missing:'+a);after=after.replace(a,b)
    recovered=after
    for a,b in reversed(patches):recovered=recovered.replace(b,a)
    require(recovered==before,'Exact primary tree/clean/reset/source/HTTP bound inverse changed');ast.parse(after)
    reset_worker=HERE/'e2b_next_TRAIN23_snapshot_reset_resume_20261008_v1.py'
    with reset_worker.open('x') as stream:stream.write(after)
    proof=HERE/'e2b-next-TRAIN23-selection-reset-source-proof-resume-20261008-v1.json'
    write(proof,dict(status='SOURCE_METADATA_ONLY_NEXT_CANONICAL_TRAIN_AND_RESET_READY',sealed_selection=ref(prespec),prior20_earned_actual_group=ref(earned),
        inherited_reset_source=ref(old_reset),new_reset_source=ref(reset_worker),whole_source_inverse_exact=True,source_bindings=patches,
        cap_changes='Prospective512MiB AS/process-tree RSS,180s reset/210s outer and4GiB temporary disk for retained275.8MB compressed FastAPI snapshot. Expanded archive bound is checked before extraction; actual expanded size remains unknown.',
        selected_task_outcomes_or_snapshot_payload_read_or_hashed=False,
        CPU=dict(affinity=[44],math_threads=1,seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,AS_cap_bytes=128*2**20)))
    reset_prep=HERE/'e2b-next-TRAIN23-reset-preparation-resume-20261008-v1.json'
    write(reset_prep,dict(schema='held_original_FastAPI_snapshot_reset_resource_preparation_v1',default_off=True,dispatch_allowed=False,
        decision='Earn exact original FastAPI base commit/tree, reconstructed published snapshot HEAD and fresh clean reset before facades/collector dispatch; no selected task outcome search.',
        source=ref(reset_worker),prespec=ref(prespec),source_proof=ref(proof),
        command=['timeout','210s','taskset','-c','44','env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','python3',str(reset_worker)],
        expected_reset_result=str(HERE/'e2b-next-TRAIN23-snapshot-reset-evidence-resume-20261008-v1.json'),
        expected_primary_response=str(HERE/'e2b-next-TRAIN23-upstream-commit-resume-20261008-v1.json'),
        cost_limit=dict(CPU=44,threads=1,AS_and_process_tree_RSS_bytes=512*2**20,worker_seconds=180,outer_seconds=210,temporary_folders=1,temporary_disk_bytes=4*2**30,
            network_requests=1,primary_URL='https://api.github.com/repos/fastapi/fastapi/git/commits/'+task['base_commit']),
        monitor_requirement='Root allocation plus inherited hard512MiB AS and total process-tree+monitor512MiB RSS/210s outer; retain receipt and first failure. No dispatch in preparation.'))
    future=HERE/'e2b-next-TRAIN23-collector-and-CPU-contract-preparation-resume-20261008-v1.json'
    write(future,dict(status='HELD_RESET_AND_FACADE_MATERIALIZATION_REQUIRED',default_off=True,dispatch_allowed=False,
        sealed_selection=ref(prespec),reset_preparation=ref(reset_prep),task_number=23,instance_id='fastapi_15023',
        proposed_GPU_contract=dict(gpus=[0],kind='diagnostic',CPU=5,worker_threads=2,RAM_GiB=64,max_GPU_MiB=30000,parent_seconds=1200,controller_seconds=1290,queue_seconds=1320,
            attempts=list(range(6)),seeds=prior['seeds'],tool_steps=8,episode_seconds=120,output_tokens=512,context_tokens=32768,learner_sequence_max=8192,optimizer_admitted=False),
        proposed_CPU_contract=dict(gpus=[],kind='cpu',CPU=1,worker_threads=1,RAM_GiB=2,reader_seconds=110,queue_seconds=150,
            required_gates='Original archived source/argv/resources/declared plan and full runtime source overlay, one actual actor all6 newly reset attempts, q/graph/token/action masks/native grader/exact upstream tree/image/cleanup, denominator6 and original zero-variance skip; no fake variance or steps.'),
        guard_source=ref(HERE/'e2b_next_TRAIN20_parent_session_target_exit_resume_20261008_v1.py'),
        declared_runtime_source_gate=ref(HERE/'e2b_next_TRAIN20_suffix_readout_resume_20261008_v2.py'),
        generation_basis_sources=[ref(HERE/f'e2b_next_TRAIN20_{kind}_resume_20261008_v2.py') for kind in ('group','episode','collector','readout','image_alias')],
        source_and_episode_policy_unchanged=True,actual_new_facades_materialized=False,GPU_or_HTTP_dispatch=False,
        required_next_step='After actual exact reset C0, generate only NEW21 metadata facades, bind target-exit guard to original fullsix collector, prove inverse/FastAPI original bootstrap and binarypytest route, then seal exact GPU/CPU source packet for root admission.'))
    print(json.dumps(dict(prespec=ref(prespec),reset_preparation=ref(reset_prep),proof=ref(proof),collector_CPU_contract=ref(future),CPU_seconds=time.monotonic()-began)))


if __name__=='__main__':main()
