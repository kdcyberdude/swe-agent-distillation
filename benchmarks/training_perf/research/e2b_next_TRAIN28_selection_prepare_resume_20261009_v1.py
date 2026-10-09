"""Seal the next canonical original TRAIN selection and its bounded reset route."""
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
    started=time.monotonic();signal.alarm(120)
    require(os.sched_getaffinity(0)=={45} and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU45 and empty CUDA required')
    require(all(os.environ.get(x)=='1' for x in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'One math thread required')
    prior=HERE/'e2b-next-TRAIN27-readout-resume-20261009-result-v3.json'
    receipt=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_next_TRAIN27_CPU_readout_resume_20261009_v3/receipt.json'
    r,c=read(prior),read(receipt)
    require(c['exit_code']==0 and not c['timed_out'] and r['all6_qualified'] is True and r['task_number']==27 and r['task_id']=='fastapi_14306'
        and r['completed_indices']==list(range(6)) and r['actual_real_rewards']==[0.]*6 and r['population_reward_variance']==0
        and r['original_zero_variance_skip_required'] is True and r['optimizer_updates'] is None
        and r['fullcycle_or_quality_or_controlled_performance_qualified'] is False,'Closed strict original TRAIN27 uniform skip required')
    canonical=ROOT/'benchmarks/task_ids.json';partition=ROOT/'grpo_workstation_lab/configs/evaluation_contract_family_partition_v3.json';dataset=ROOT/'data/tasks.jsonl'
    index=read(canonical);split=read(partition)
    train=[t for group in split['partitions']['train'] for t in group['tasks']]
    selected=min((t for t in train if t['task_number']>27),key=lambda t:t['task_number'])
    require(selected['task_number']==28 and selected['instance_id']==index[27]=='fastapi_13537','Next canonical frozen TRAIN identity differs')
    rows=dataset.read_bytes().splitlines();matches=[(i+1,line,json.loads(line)) for i,line in enumerate(rows) if json.loads(line)['instance_id']==selected['instance_id']]
    require(len(matches)==1,'Unique original dataset task required');line_number,line,task=matches[0]
    inherited=HERE/'e2b-next-TRAIN27-independent-selection-resume-20261009-prespec-v1.json';spec=copy.deepcopy(read(inherited))
    snapshot=ROOT/'data/snapshots'/f"{task['instance_id']}.tgz"
    require(snapshot.is_file(),'Published original snapshot is unavailable')
    spec.update(created_utc=datetime.now(timezone.utc).isoformat(),task_number=28,instance_id=task['instance_id'],
        selection_rule='Smallest canonical number >27 in the original frozen v3 TRAIN partition. No TRAIN28 outcomes or payload tests read; selection does not depend on prior reward variance.',
        sources={str(p):sha(p) for p in (partition,canonical,dataset)},inherited_recipe_prespec=ref(inherited),
        previous_complete_original_group=ref(prior),previous_strict_CPU_receipt=ref(receipt),
        dataset_row=dict(path=str(dataset),line_number=line_number,raw_line_sha256=hashlib.sha256(line).hexdigest(),repo=task['repo'],base_commit=task['base_commit'],created_at=task['created_at']),
        snapshot_stat=dict(path=str(snapshot),compressed_size_bytes=snapshot.stat().st_size))
    require(spec['collection_limits']==read(inherited)['collection_limits'] and spec['seeds']==read(inherited)['seeds'],'Original K6 recipe changed')
    prespec=HERE/'e2b-next-TRAIN28-independent-selection-resume-20261009-prespec-v1.json';write(prespec,spec)
    old=HERE/'e2b_next_TRAIN27_snapshot_reset_resume_20261009_v1.py';before=old.read_text()
    pairs=[('TRAIN27','TRAIN28'),('fastapi_14306',task['instance_id']),('08b09e5236e315b6f10265ed229f130d4befb4ea',task['base_commit']),
        ('bec39542abdc4ac2c27937db708c3458fde35095c7f9f74252b09aeaa2cb551f',sha(prespec)),("'task_number':27","'task_number':28")]
    after=before
    for a,b in pairs:after=after.replace(a,b)
    inverse=after
    for a,b in reversed(pairs):inverse=inverse.replace(b,a)
    require(inverse==before,'Whole original reset source exact metadata inverse failed');ast.parse(after)
    worker=HERE/'e2b_next_TRAIN28_snapshot_reset_resume_20261009_v1.py'
    with worker.open('x') as stream:stream.write(after)
    result=HERE/'e2b-next-TRAIN28-snapshot-reset-evidence-resume-20261009-v1.json'
    proof=HERE/'e2b-next-TRAIN28-selection-reset-source-proof-resume-20261009-v1.json'
    write(proof,dict(status='PASS',created_utc=datetime.now(timezone.utc).isoformat(),prior_strict_result=ref(prior),prior_strict_receipt=ref(receipt),
        canonical_task_number=28,instance_id=task['instance_id'],frozen_partition='train',selected_outcomes_read=False,
        original_reset_source=ref(old),new_reset_source=ref(worker),metadata_bindings=pairs,whole_source_inverse_exact=True,
        upstream_and_fresh_clean_snapshot_reset_gates_unchanged=True,seeds_and_original_K6_limits_unchanged=True,
        actual_new_reset=False,actual_GPU_collection=False,GPU_Docker_HTTP_framework_calls=0,
        CPU=dict(affinity=[45],math_threads=1,seconds=time.monotonic()-started,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)))
    prep=HERE/'e2b-next-TRAIN28-reset-resume-20261009-preparation-v1.json'
    write(prep,dict(schema='e2b_next_TRAIN28_bounded_snapshot_reset_preparation_v1',default_off=True,dispatch_admitted=False,
        source=ref(worker),prespec=ref(prespec),source_proof=ref(proof),command=['/usr/bin/python3',str(worker)],expected_reset_result=str(result),
        resources=dict(CPU_affinity=[45],CPU_threads=1,math_threads=1,RAM_GiB=.5,worker_seconds=180,controller_seconds=210,temporary_disk_GiB=4,HTTP_requests=1,HTTP_response_bytes_max=2**20,GPU=[]),
        hold_reason='Root source/live-resource review required. Actual upstream/tree/fresh-clean reset has not run; GPU admission is held until its C0 retained receipt exists.'))
    template=read(HERE/'e2b-next-TRAIN27-resume-20261009-preparation-v3.json')
    packet=copy.deepcopy(template['packet']);packet.update(task_id=task['instance_id'],cycle_id='E2BTRAIN28_FASTAPI13537_OCT09_GROUP0')
    # No synthetic reset SHA or dispatchable manifest is manufactured.
    packet['identity']['snapshot_sha256']=None;packet['source_sha256']={}
    write(HERE/'e2b-next-TRAIN28-GPU-dependent-draft-resume-20261009-v1.json',dict(schema='held_original_TRAIN28_GPU_recipe_dependency_draft_v1',default_off=True,dispatch_admitted=False,ready=False,
        selected_task=dict(task_number=28,instance_id=task['instance_id']),prespec=ref(prespec),reset_preparation=ref(prep),packet=packet,
        resources=template['resources'],protected_recipe_fields_from=ref(HERE/'e2b-next-TRAIN27-resume-20261009-preparation-v3.json'),
        blocking_dependency='Actual bounded fresh reset C0; then materialize and verify metadata-only runtime facades, source pins and original root source-overlay reader. Draft is not queue-valid or dispatched.',
        original_K6_objective_q_seeds_grader_summary_image_and_8192_learner_guard_unchanged=True,optimizer_or_fullcycle_admitted=False))
    write(HERE/'e2b-next-TRAIN28-CPU-dependent-draft-resume-20261009-v1.json',dict(schema='held_original_TRAIN28_strict_readout_dependency_draft_v1',default_off=True,dispatch_admitted=False,ready=False,
        selected_task=dict(task_number=28,instance_id=task['instance_id']),original_reader_source=ref(HERE/'e2b_next_TRAIN27_readout_resume_20261009_v2.py'),
        original_overlay_source=ref(HERE/'e2b_next_TRAIN27_source_overlay_admission_resume_20261009_v1.py'),
        resources=dict(CPU_threads=1,math_threads=1,RAM_GiB=2,reader_seconds=110,queue_seconds=150,GPU=[]),
        blocking_dependency='Actual fresh reset, frozen collector source proof, admitted GPU plan/manifest and terminal closure; preserve exact strict source-overlay and original semantic checks.'))
    signal.alarm(0);print(json.dumps(dict(status='TRAIN28_SELECTION_AND_BOUNDED_RESET_ROUTE_READY_GPU_HELD',prespec=ref(prespec),reset_preparation=ref(prep),source_proof=ref(proof))))


if __name__=='__main__':main()
