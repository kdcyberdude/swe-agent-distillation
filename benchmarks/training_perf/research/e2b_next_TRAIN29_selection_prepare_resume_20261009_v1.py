"""Source-only next canonical TRAIN selection after strict actual TRAIN28 closure."""
from datetime import datetime, timezone
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def ref(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))
def read(path):return json.loads(Path(path).read_text())
def require(ok,message):
    if not ok:raise ValueError(message)


def write(path,data):
    with path.open('x') as stream:json.dump(data,stream,indent=2,sort_keys=True);stream.write('\n')


def main():
    started=time.monotonic();signal.alarm(90)
    require(os.sched_getaffinity(0)=={45} and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU45 and empty CUDA required')
    require(all(os.environ.get(x)=='1' for x in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'One math thread required')
    prior=HERE/'e2b-next-TRAIN28-readout-resume-20261009-result-v1.json'
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_next_TRAIN28_CPU_readout_resume_20261009_v2'
    receipt=job/'receipt.json';r,c=read(prior),read(receipt)
    require(c['exit_code']==0 and c['reason']=='completed' and not c['timed_out'] and not c.get('resource_violation')
        and c['command'][-1]==str(prior) and r['all6_qualified'] is True and r['task_number']==28 and r['task_id']=='fastapi_13537'
        and r['completed_indices']==list(range(6)) and r['actual_real_rewards']==[0.]*6 and r['population_reward_variance']==0
        and r['original_zero_variance_skip_required'] is True and r['optimizer_updates'] is None
        and r['fullcycle_or_quality_or_controlled_performance_qualified'] is False,'Actual strict original TRAIN28 uniform skip required')
    canonical=ROOT/'benchmarks/task_ids.json';partition=ROOT/'grpo_workstation_lab/configs/evaluation_contract_family_partition_v3.json';dataset=ROOT/'data/tasks.jsonl'
    index=read(canonical);split=read(partition)
    selected=min((t for groups in [split['partitions']['train']] for group in groups for t in group['tasks'] if t['task_number']>28),key=lambda t:t['task_number'])
    require(selected['task_number']==29 and selected['instance_id']==index[28]=='fastapi_13713','Next independently canonical frozen TRAIN identity differs')
    matches=[]
    with dataset.open('rb') as stream:
        for i,line in enumerate(stream,1):
            row=line.rstrip(b'\r\n');task=json.loads(row)
            if task['instance_id']==selected['instance_id']:matches.append((i,row,task))
    require(len(matches)==1,'Unique original task row required');line_number,row,task=matches[0]
    inherited=HERE/'e2b-next-TRAIN28-independent-selection-resume-20261009-prespec-v1.json';oldspec=read(inherited);spec=copy.deepcopy(oldspec)
    snapshot=ROOT/'data/snapshots'/f"{task['instance_id']}.tgz";require(snapshot.is_file(),'Original published TRAIN29 snapshot absent')
    spec.update(created_utc=datetime.now(timezone.utc).isoformat(),task_number=29,instance_id=task['instance_id'],
        selection_rule='Smallest canonical number >28 in frozen v3 TRAIN partition; no selected task outcomes read and no reward/variance task selection.',
        sources={str(p):sha(p) for p in (canonical,partition,dataset)},inherited_recipe_prespec=ref(inherited),
        previous_complete_original_group=ref(prior),previous_strict_CPU_receipt=ref(receipt),
        dataset_row=dict(path=str(dataset),line_number=line_number,raw_line_sha256=hashlib.sha256(row).hexdigest(),repo=task['repo'],base_commit=task['base_commit'],created_at=task['created_at']),
        snapshot_stat=dict(path=str(snapshot),compressed_size_bytes=snapshot.stat().st_size))
    require(spec['seeds']==oldspec['seeds'] and spec['collection_limits']==oldspec['collection_limits'] and spec['collection_resource_proposal']==oldspec['collection_resource_proposal'],'Original K6 recipe or resources changed')
    prespec=HERE/'e2b-next-TRAIN29-independent-selection-resume-20261009-prespec-v1.json';write(prespec,spec)
    original=HERE/'e2b_next_TRAIN28_snapshot_reset_resume_20261009_v1.py';before=original.read_text()
    pairs=[('TRAIN28','TRAIN29'),('fastapi_13537','fastapi_13713'),(oldspec['dataset_row']['base_commit'],task['base_commit']),
        (sha(inherited),sha(prespec)),("'task_number':28","'task_number':29")]
    after=before
    for a,b in pairs:after=after.replace(a,b)
    inverse=after
    for a,b in reversed(pairs):inverse=inverse.replace(b,a)
    require(inverse==before,'Whole original reset source metadata inverse differs');ast.parse(after)
    worker=HERE/'e2b_next_TRAIN29_snapshot_reset_resume_20261009_v1.py'
    with worker.open('x') as stream:stream.write(after)
    proof=HERE/'e2b-next-TRAIN29-selection-reset-source-proof-resume-20261009-v1.json'
    write(proof,dict(status='PASS',created_utc=datetime.now(timezone.utc).isoformat(),source=ref(__file__),canonical_task_number=29,instance_id=task['instance_id'],partition='train',
        prior_actual_strict_result=ref(prior),prior_actual_CPU_receipt=ref(receipt),prespec=ref(prespec),old_reset_source=ref(original),new_reset_source=ref(worker),metadata_bindings=pairs,
        whole_source_inverse_exact=True,original_upstream_identity_tree_clean_reset_resource_guards_unchanged=True,original_K6_limits_seeds_objective_summary_image_and_8192_guard_unchanged=True,
        selected_task_outcomes_read=False,actual_new_reset=False,actual_GPU_collection=False,GPU_Docker_HTTP_framework_calls=0,
        CPU=dict(affinity=[45],math_threads=1,seconds=time.monotonic()-started,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)))
    prep=HERE/'e2b-next-TRAIN29-reset-resume-20261009-preparation-v1.json'
    write(prep,dict(schema='e2b_next_TRAIN29_bounded_snapshot_reset_preparation_v1',default_off=True,dispatch_admitted=False,source=ref(worker),prespec=ref(prespec),source_proof=ref(proof),
        command=['/usr/bin/python3',str(worker)],expected_reset_result=str(HERE/'e2b-next-TRAIN29-snapshot-reset-evidence-resume-20261009-v1.json'),
        resources=dict(CPU_affinity=[45],CPU_threads=1,math_threads=1,RAM_GiB=.5,worker_seconds=180,controller_seconds=210,temporary_disk_GiB=4,HTTP_requests=1,HTTP_response_bytes_max=2**20,GPU=[]),
        hold_reason='Root must allocate/review bounded CPU reset before runtime facade or GPU admission. No actual TRAIN29 reset, outcomes or collection.'))
    signal.alarm(0);print(json.dumps(dict(status='TRAIN29_SELECTION_AND_BOUNDED_RESET_ROUTE_READY_GPU_HELD',prespec=ref(prespec),reset_preparation=ref(prep),source_proof=ref(proof))))


if __name__=='__main__':main()
