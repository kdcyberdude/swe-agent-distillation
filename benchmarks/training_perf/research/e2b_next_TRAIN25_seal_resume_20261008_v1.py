"""Seal next frozen-partition original TRAIN25; no reset or GPU dispatch."""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ref(path):return dict(path=str(path),sha256=sha(path))
def require(ok,message):
    if not ok:raise ValueError(message)
def write(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')


def main():
    start=time.monotonic();resource.setrlimit(resource.RLIMIT_AS,(128*2**20,128*2**20))
    require(os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')=='','Exact sourceCPU44/emptyCUDA required')
    old=HERE/'e2b-next-TRAIN23-independent-selection-resume-20261008-prespec-v1.json';prior=json.loads(old.read_text())
    partition=ROOT/'grpo_workstation_lab/configs/evaluation_contract_family_partition_v3.json';index=ROOT/'benchmarks/task_ids.json';dataset=ROOT/'data/tasks.jsonl'
    for p in (partition,index,dataset):require(sha(p)==prior['sources'][str(p)],'Original partition/canonical dataset changed')
    roles={t['instance_id']:label for label,clusters in json.loads(partition.read_text())['partitions'].items() for c in clusters for t in c['tasks']}
    selected=min((n,t) for n,t in enumerate(json.loads(index.read_text()),1) if n>23 and roles.get(t)=='train')
    require(selected==(25,'fastapi_14361'),'Original next eligible TRAIN membership required')
    earned=HERE/'e2b-next-TRAIN23-readout-resume-20261008-result-v2.json';require(sha(earned)=='0ea2d18430127974ac2f02459f7a5cdad7131b89158cb5c20011e206f7935b2c','Earned prior23 exact source changed')
    e=json.loads(earned.read_text());require(e['task_number']==23 and e['task_id']=='fastapi_15023' and e['all6_qualified'] is True and e['completed_indices']==list(range(6)) and e['actual_real_rewards']==[0.]*6 and e['population_reward_variance']==0 and e['original_zero_variance_skip_required'] is True and e['optimizer_updates'] is None,'Original earned23 complete uniform-skip/no-update required')
    rows=[]
    with dataset.open('rb') as f:
        for n,line in enumerate(f,1):
            raw=line.rstrip(b'\n');row=json.loads(raw)
            if row['instance_id']==selected[1]:rows.append((n,raw,row))
    require(len(rows)==1,'Unique original task25 metadata required');line,raw,row=rows[0]
    require(row['repo']=='fastapi/fastapi' and row['base_commit']=='5265c4f5cb4d8fb4fb5015bccf1a6de8f3fc6044','Original FastAPI base metadata required')
    snapshot=ROOT/'data/snapshots/fastapi_14361.tgz';spec=dict(schema=prior['schema'],status='HELD_EXACT_RESET_AND_ROOT_SOURCE_ADMISSION_PENDING',default_off=True,dispatch_admitted=False,task_number=25,instance_id=selected[1],selection_rule='Smallest canonical number>23 in original frozen v3 TRAIN partition; #24 fastapi_14512 validation remains excluded. No selected outcomes read.',sources=prior['sources'],inherited_recipe_prespec=ref(old),previous_complete_original_group=ref(earned),dataset_row=dict(path=str(dataset),line_number=line,raw_line_sha256=hashlib.sha256(raw).hexdigest(),repo=row['repo'],base_commit=row['base_commit'],created_at=row['created_at']),snapshot_stat=dict(path=str(snapshot),compressed_size_bytes=snapshot.stat().st_size),seeds=prior['seeds'],group_size=6,collection_limits=prior['collection_limits'],collection_resource_proposal=prior['collection_resource_proposal'],summary_input_protocol=prior['summary_input_protocol'],Docker_image_alias_contract=prior['Docker_image_alias_contract'],initial_policy_unchanged=True,original_strict_binary_grader_unchanged=True,reward_or_variance_assumed=False,selected_task_outcomes_read=False,GPU_HTTP_Docker_framework_snapshot_extraction_calls=0)
    prespec=HERE/'e2b-next-TRAIN25-independent-selection-resume-20261008-prespec-v1.json';write(prespec,spec)
    old_reset=HERE/'e2b_next_TRAIN23_snapshot_reset_resume_20261008_v1.py';before=old_reset.read_text()
    patches=[('TRAIN23','TRAIN25'),('fastapi_15023','fastapi_14361'),('c0836dc1b7f4ba91e9563c8c4ccd0ebe655bc914',row['base_commit']),('ccc1cc2ee1cb9582c5a253a4dd2dd24251865f6cd8da76e385934b3304e43251',sha(prespec)),("'task_number':23","'task_number':25")]
    after=before
    for a,b in patches:require(a in after,'Original reset metadata source seam missing');after=after.replace(a,b)
    recovered=after
    for a,b in reversed(patches):recovered=recovered.replace(b,a)
    require(recovered==before,'Whole original exact upstream/snapshot/tree/clean reset inverse required');ast.parse(after)
    worker=HERE/'e2b_next_TRAIN25_snapshot_reset_resume_20261008_v1.py'
    with worker.open('x') as f:f.write(after)
    proof=HERE/'e2b-next-TRAIN25-selection-reset-source-proof-resume-20261008-v1.json';write(proof,dict(status='SOURCE_ONLY_NEXT_ORIGINAL_TRAIN25_READY',selected_task=ref(prespec),earned_previous23=ref(earned),original_reset_source=ref(old_reset),new_reset_source=ref(worker),source_metadata_bindings=patches,whole_source_inverse_exact=True,original_caps_unchanged=True,excluded24_validation=True,selected_task_outcomes_snapshot_payload_read_hash_extract=False,CPU=dict(affinity=[44],math_threads=1,seconds=time.monotonic()-start,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)))
    prep=HERE/'e2b-next-TRAIN25-reset-preparation-resume-20261008-v1.json';write(prep,dict(schema='held_original_FastAPI_snapshot_reset_resource_preparation_v1',default_off=True,dispatch_allowed=False,decision='Earn exact original FastAPI25 upstream base/tree and published snapshot fresh clean reset before facades/collection; selected outcomes not inspected.',source=ref(worker),prespec=ref(prespec),source_proof=ref(proof),command=['timeout','210s','taskset','-c','44','env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','python3',str(worker)],expected_reset_result=str(HERE/'e2b-next-TRAIN25-snapshot-reset-evidence-resume-20261008-v1.json'),expected_primary_response=str(HERE/'e2b-next-TRAIN25-upstream-commit-resume-20261008-v1.json'),cost_limit=dict(CPU=44,threads=1,AS_and_process_tree_RSS_bytes=512*2**20,worker_seconds=180,outer_seconds=210,temporary_folders=1,temporary_disk_bytes=4*2**30,network_requests=1,primary_URL='https://api.github.com/repos/fastapi/fastapi/git/commits/'+row['base_commit']),monitor_requirement='Root reserves CPU/RAM/network/disk and retains total process-tree+monitor512MiB RSS/210s receipt. Preparation does not reset/extract/hash payload or dispatch.'))
    future=HERE/'e2b-next-TRAIN25-collector-and-CPU-contract-preparation-resume-20261008-v1.json';write(future,dict(status='HELD_ACTUAL_RESET_AND_NEW_METADATA_FACADES_REQUIRED',default_off=True,dispatch_allowed=False,sealed_selection=ref(prespec),reset_preparation=ref(prep),task_number=25,instance_id=selected[1],generation_basis_sources=[ref(HERE/f'e2b_next_TRAIN23_{kind}_resume_20261008_v1.py') for kind in ('group','episode','collector','readout','image_alias')],proposed_GPU_contract=dict(gpus=[0],kind='diagnostic',CPU=5,worker_threads=2,RAM_GiB=64,max_GPU_MiB=30000,parent_seconds=1200,controller_seconds=1290,queue_seconds=1320,attempts=list(range(6)),seeds=prior['seeds'],optimizer_admitted=False),proposed_CPU_contract=dict(gpus=[],kind='cpu',CPU=1,worker_threads=1,RAM_GiB=2,reader_seconds=110,queue_seconds=150),original_policy_q_graph_reset_image_native_binary_grader_cleanup_limits_unchanged=True,actual_new_facades_materialized=False,required_next_step='After actual bounded reset C0, generate NEW25 metadata facades from source-closed23; retain earned target-exit guard and exact declared-plan/runtime-source-overlay reader. Prove all6 once/original variance skip and original FastAPI pin/binarypytest route before root admission.'))
    print(json.dumps(dict(prespec=ref(prespec),reset_preparation=ref(prep),proof=ref(proof),collector_CPU_contract=ref(future),CPU_seconds=time.monotonic()-start)))


if __name__=='__main__':main()
