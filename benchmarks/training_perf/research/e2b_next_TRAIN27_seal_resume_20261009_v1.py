"""Seal the next original TRAIN selection and held reset; metadata only."""
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def ref(path):return dict(path=str(Path(path).absolute()),sha256=sha(path))
def require(ok,message):
    if not ok:raise ValueError(message)
def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def main():
    start=time.monotonic()
    require(os.sched_getaffinity(0)=={45} and os.environ.get('CUDA_VISIBLE_DEVICES')=='','Allocated source CPU45/empty CUDA required')
    require(all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'One math thread required')
    resource.setrlimit(resource.RLIMIT_AS,(768*2**20,768*2**20))
    previous_spec=HERE/'e2b-next-TRAIN25-independent-selection-resume-20261008-prespec-v1.json'
    prior=json.loads(previous_spec.read_text())
    earned=HERE/'e2b-next-TRAIN25-readout-resume-20261008-result-v2.json'
    require(sha(earned)=='13bf18019174e7ecddc8c1d534d773a1e333cd79d59f858aa1917bf6e1749b42','Earned original TRAIN25 bytes changed')
    e=json.loads(earned.read_text())
    require(e['task_number']==25 and e['task_id']=='fastapi_14361' and e['all6_qualified'] is True and e['completed_indices']==list(range(6)) and e['actual_real_rewards']==[0.]*6 and e['population_reward_variance']==0 and e['original_zero_variance_skip_required'] is True and e['optimizer_updates'] is None,'Earned prior25 original genuine uniform skip required')
    cpu_job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_next_TRAIN25_CPU_readout_resume_20261008_v1'
    cpu_manifest=json.loads((cpu_job/'job.json').read_text());cpu_receipt=json.loads((cpu_job/'receipt.json').read_text())
    require(cpu_receipt['exit_code']==0 and not cpu_receipt['timed_out'] and cpu_receipt.get('reason')=='completed' and not cpu_receipt.get('resource_violation'),'Actual prior25 strict CPU C0 required')
    require(str(earned) in cpu_manifest['command'],'Actual prior25 reader output binding required')
    partition=ROOT/'grpo_workstation_lab/configs/evaluation_contract_family_partition_v3.json';index=ROOT/'benchmarks/task_ids.json';dataset=ROOT/'data/tasks.jsonl'
    for path in (partition,index,dataset):require(sha(path)==prior['sources'][str(path)],'Original frozen partition/index/task metadata changed')
    roles={t['instance_id']:label for label,clusters in json.loads(partition.read_text())['partitions'].items() for cluster in clusters for t in cluster['tasks']}
    ids=json.loads(index.read_text())
    selected=min((number,task) for number,task in enumerate(ids,1) if number>25 and roles.get(task)=='train')
    require(selected==(27,'fastapi_14306') and roles[ids[25]]=='test','Original one-based next TRAIN27; test26 excluded')
    rows=[]
    with dataset.open('rb') as stream:
        for number,line in enumerate(stream,1):
            raw=line.rstrip(b'\n');row=json.loads(raw)
            if row['instance_id']==selected[1]:rows.append((number,raw,row))
    require(len(rows)==1,'Unique original TRAIN27 task metadata required')
    number,raw,row=rows[0]
    require(row['repo']=='fastapi/fastapi' and row['base_commit']=='08b09e5236e315b6f10265ed229f130d4befb4ea','Original FastAPI27 repository/base required')
    snapshot=ROOT/'data/snapshots/fastapi_14306.tgz'
    spec=dict(schema=prior['schema'],created_utc=datetime.now(timezone.utc).isoformat(),status='HELD_EXACT_RESET_AND_ROOT_SOURCE_ADMISSION_PENDING',default_off=True,dispatch_admitted=False,task_number=27,instance_id=selected[1],selection_rule='Smallest canonical number>25 in original frozen v3 TRAIN partition; #26 fastapi_14077 test remains excluded. No selected outcomes read.',sources=prior['sources'],inherited_recipe_prespec=ref(previous_spec),previous_complete_original_group=ref(earned),previous_strict_CPU_receipt=ref(cpu_job/'receipt.json'),dataset_row=dict(path=str(dataset),line_number=number,raw_line_sha256=hashlib.sha256(raw).hexdigest(),repo=row['repo'],base_commit=row['base_commit'],created_at=row['created_at']),snapshot_stat=dict(path=str(snapshot),compressed_size_bytes=snapshot.stat().st_size),seeds=prior['seeds'],group_size=6,collection_limits=prior['collection_limits'],collection_resource_proposal=prior['collection_resource_proposal'],summary_input_protocol=prior['summary_input_protocol'],Docker_image_alias_contract=prior['Docker_image_alias_contract'],initial_policy_unchanged=True,original_strict_binary_grader_unchanged=True,reward_or_variance_assumed=False,selected_task_outcomes_read=False,GPU_HTTP_Docker_framework_snapshot_extraction_calls=0)
    prespec=HERE/'e2b-next-TRAIN27-independent-selection-resume-20261009-prespec-v1.json';write(prespec,spec)
    old_reset=HERE/'e2b_next_TRAIN25_snapshot_reset_resume_20261008_v1.py';before=old_reset.read_text()
    patches=[('TRAIN25','TRAIN27'),('fastapi_14361','fastapi_14306'),('5265c4f5cb4d8fb4fb5015bccf1a6de8f3fc6044',row['base_commit']),('e0153b40b7c16c5a4fa9a47ae04160a1d49e962eb2f3678d7c06731900ced3e4',sha(prespec)),("'task_number':25","'task_number':27"),('resume-20261008','resume-20261009'),('_TRAIN25','_TRAIN27'),('[44]','[45]'),('CPU44','CPU45')]
    after=before
    for a,b in patches:
        if a=='_TRAIN25':continue  # Already covered by the exact TRAIN identifier seam.
        require(a in after,'Original reset source metadata seam missing: '+a);after=after.replace(a,b)
    patches=[p for p in patches if p[0]!='_TRAIN25']
    recovered=after
    for a,b in reversed(patches):recovered=recovered.replace(b,a)
    require(recovered==before,'Original reset whole-source inverse required');ast.parse(after)
    reset_worker=HERE/'e2b_next_TRAIN27_snapshot_reset_resume_20261009_v1.py'
    with reset_worker.open('x') as stream:stream.write(after)
    snapshot_before=snapshot.stat()
    queue_path=ROOT/'benchmarks/results/training_perf/gpu_queue/status.json';queue=json.loads(queue_path.read_text())
    proof=HERE/'e2b-next-TRAIN27-selection-reset-source-proof-resume-20261009-v1.json'
    write(proof,dict(status='SOURCE_ONLY_NEXT_ORIGINAL_TRAIN27_RESET_READY',selected_task=ref(prespec),earned_previous25=ref(earned),previous_CPU_receipt=ref(cpu_job/'receipt.json'),original_reset_source=ref(old_reset),new_reset_source=ref(reset_worker),literal_metadata_bindings=patches,whole_source_inverse_exact=True,original_reset_caps_unchanged=True,canonical_test26_excluded=True,seeds_and_recipe_identical_to_prior=spec['seeds']==prior['seeds'] and spec['collection_limits']==prior['collection_limits'],snapshot_payload_read_hash_extract=False,snapshot_stat_unchanged=(snapshot.stat().st_size,snapshot.stat().st_mtime_ns)==(snapshot_before.st_size,snapshot_before.st_mtime_ns),GPU_HTTP_Docker_framework_calls=0,queue_snapshot=ref(queue_path),queue_snapshot_UTC=queue.get('utc'),retained_running=queue.get('running'),retained_pending=queue.get('pending'),GPU6_excluded=True,live_availability_is_not_admission=True,CPU=dict(affinity=[45],math_threads=1,seconds=time.monotonic()-start,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)))
    prep=HERE/'e2b-next-TRAIN27-reset-resume-20261009-preparation-v1.json'
    write(prep,dict(schema='held_original_FastAPI_snapshot_reset_resource_preparation_v1',default_off=True,dispatch_allowed=False,decision='Earn exact original TRAIN27 FastAPI upstream tree and published snapshot fresh clean reset before facades/collection; no selected outcomes inspected.',source=ref(reset_worker),prespec=ref(prespec),source_proof=ref(proof),command=['timeout','210s','taskset','-c','45','env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','python3',str(reset_worker)],expected_reset_result=str(HERE/'e2b-next-TRAIN27-snapshot-reset-evidence-resume-20261009-v1.json'),expected_primary_response=str(HERE/'e2b-next-TRAIN27-upstream-commit-resume-20261009-v1.json'),cost_limit=dict(CPU=45,threads=1,AS_and_process_tree_RSS_bytes=512*2**20,worker_seconds=180,outer_seconds=210,temporary_folders=1,temporary_disk_bytes=4*2**30,network_requests=1,primary_URL='https://api.github.com/repos/fastapi/fastapi/git/commits/'+row['base_commit']),monitor_requirement='Root allocates CPU45/RAM/network/disk and retains total process-tree+monitor512MiB/210s actual receipt, reset result SHA and cleanup. No reset/dispatch was performed by source preparation.'))
    future=HERE/'e2b-next-TRAIN27-collector-and-CPU-contract-resume-20261009-preparation-v1.json'
    write(future,dict(status='HELD_ACTUAL_RESET_AND_NEW_METADATA_FACADES_REQUIRED',default_off=True,dispatch_allowed=False,sealed_selection=ref(prespec),reset_preparation=ref(prep),task_number=27,instance_id=selected[1],generation_basis_sources=[ref(HERE/f'e2b_next_TRAIN25_{kind}_resume_20261008_v1.py') for kind in ('group','episode','collector','readout','image_alias')],qualified_preparation=ref(HERE/'e2b-next-TRAIN25-resume-20261008-preparation-v2.json'),proposed_GPU_contract=dict(gpus=[0],kind='diagnostic',CPU=5,worker_threads=2,RAM_GiB=64,max_GPU_MiB=30000,parent_seconds=1200,controller_seconds=1290,queue_seconds=1320,attempts=list(range(6)),seeds=prior['seeds'],optimizer_admitted=False),proposed_CPU_contract=dict(gpus=[],kind='cpu',CPU=1,worker_threads=1,RAM_GiB=2,reader_seconds=110,queue_seconds=150),original_policy_q_graph_reset_image_native_binary_grader_cleanup_limits_unchanged=True,actual_new_facades_materialized=False,resource_dependency='Root lease admission mandatory. Collector5CPU64GiB plus large21CPU144GiB reaches26CPU208GiB; no heavy CPU reader during that overlap. CPUstrictreader follows actual collector terminal; failed partial groups do not becomeK6.',required_next_step='After actual bounded reset C0 and typed reset receipt, generate NEW27 metadata facades from qualified25 and prove exact inverse, target-exit/PIDreuse/core/session rejection, FastAPI bootstrap+binarypytest route, all6 once/originalskip, originalq/graph/summary8192/denominator6 and source closure before root admission.'))
    print(json.dumps(dict(status='HELD_NEXT_ORIGINAL_TRAIN27_RESET_READY',prespec=ref(prespec),reset_preparation=ref(prep),source_proof=ref(proof),collector_CPU_contract=ref(future),CPU_seconds=time.monotonic()-start)))


if __name__=='__main__':main()
