"""Prepare the next canonical task and exact five-skip carry; no dispatch."""
from datetime import datetime,timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREFIX='baseline32k-small-grpo-task49-'

def read(path):
    path=Path(path);assert path.stat().st_size<=2**20;return json.loads(path.read_text())
def ref(path):
    path=Path(path);assert path.stat().st_size<=2**20
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size)
def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')

def main():
    assert os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    ids_path=ROOT/'benchmarks/task_ids.json';split_path=ROOT/'grpo_workstation_lab/configs/evaluation_contract_family_partition_v3.json'
    ids=read(ids_path);split=read(split_path)['partitions'];assert ids[48]=='fastapi_11355'
    roles=[role for role,clusters in split.items() for cluster in clusters for task in cluster['tasks'] if task['instance_id']==ids[48]];assert roles==['train']
    skipped=[dict(task_number=49,instance_id=ids[47],role=role,cluster_id=cluster['cluster_id']) for role,clusters in split.items() for cluster in clusters for task in cluster['tasks'] if task['instance_id']==ids[47]]
    assert len(skipped)==1 and skipped[0]['role']=='test'
    inherited=read(HERE/'baseline32k-small-grpo-task47-selection-v1.json')
    assert ref(ids_path)['sha256']==inherited['sources'][str(ids_path)] and ref(split_path)['sha256']==inherited['sources'][str(split_path)]
    with (ROOT/'data/tasks.jsonl').open('rb') as stream:
        for number,raw in enumerate(stream,1):
            assert number<=128 and len(raw)<=2**20
            row=json.loads(raw)
            if row['instance_id']=='fastapi_11355':break
        else:raise ValueError('Canonical task49 row missing')
    row_metadata={k:row[k] for k in ('instance_id','repo','base_commit','created_at')}
    row_metadata.update(line_number=number,raw_line_sha256=hashlib.sha256(raw).hexdigest())
    assert row_metadata['repo']=='fastapi/fastapi' and row_metadata['base_commit']=='811fa898752e7f5697733a2958ff79ad8dfb5276'
    snapshot=ROOT/'data/snapshots/fastapi_11355.tgz';s=snapshot.stat()
    snapshot_ref=dict(path=str(snapshot),stat_only=[s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns],payload_read=False)
    readout_path=HERE/'baseline32k-small-grpo-task47-cycle12-readout-v1.json';readout=read(readout_path)
    assert readout['operational_cycle_complete'] and readout['consumed_task_numbers']==[31,40,43,46,47] and readout['genuine_learner_updates']==0
    carry=importlib.import_module(PREFIX+'carry-state-v1');prior=carry.prior_binding()
    assert prior['consumed_groups']==readout['consumed_groups']==carry.CONSUMED and prior['optimizer_steps']==0
    original_phase,changed_phase=carry.module().phase_source()
    assert changed_phase.count('_carry_prior_skip(api, policy, optimizer, packet, args)')==1
    controls=importlib.import_module(PREFIX+'controls-v1')
    assert controls.scope['PREP']==controls.PREP and controls.scope['work'] is controls.work
    assert 'fastapi_11355' in controls.work.__code__.co_consts and controls.BOUNDS['pytest_command_seconds']==120
    default=subprocess.run([sys.executable,'-B',str(Path(controls.__file__))],capture_output=True,text=True,timeout=5)
    assert default.returncode==0 and json.loads(default.stdout)['GPU_Docker_framework_network_calls']==0
    selection_path=HERE/(PREFIX+'selection-v1.json')
    selection=dict(schema='baseline32k_small_GRPO_next_canonical_TRAIN_selection_v1',created_UTC=datetime.now(timezone.utc).isoformat(),
        task_number=49,instance_id='fastapi_11355',default_off=True,dispatch_admitted=False,
        status='HELD_ORIGINAL_RESET_REFERENCE_EMPTY_CONTROLS_REQUIRED',selection_rule='First canonical index after47 with sole unchanged TRAIN partition role; no outcome-based selection.',
        selected_partition_roles=roles,skipped_canonical_tasks=skipped,selected_task_outcomes_read=False,
        verifier_payloads_forwarded_to_actor=False,dataset_row=row_metadata,snapshot=snapshot_ref,
        sources={str(ids_path):ref(ids_path)['sha256'],str(split_path):ref(split_path)['sha256'],
            str(ROOT/'data/tasks.jsonl'):inherited['sources'][str(ROOT/'data/tasks.jsonl')]},
        dataset_full_source_hash_basis='Inherited unchanged canonical full-source digest; selected raw row independently read/hashed only.',
        consumed_task_numbers=[31,40,43,46,47],expected_prior_optimizer_steps=0,
        numerical_pilot_broader_qualification=[False,False,False],actor_rollouts=0)
    write(selection_path,selection)
    paths=[Path(__file__),Path(controls.__file__),controls.SOURCE,Path(carry.__file__),carry.TEMPLATE,
        carry.module().PHASE,selection_path,readout_path,HERE/'baseline32k-small-grpo-task47-cycle12-readout-v1.py',
        ROOT/'benchmarks/run_one.py',ids_path,split_path]
    pins={str(path):ref(path)['sha256'] for path in paths};pins.update(selection['sources'])
    receipt=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-small-grpo-TRAIN47-fullcycle-v12/receipt.json'
    pins[str(receipt)]=ref(receipt)['sha256'];pins.update({x['path']:x['sha256'] for x in prior['refs'].values()})
    output=ROOT/'benchmarks/results/training_perf/baseline32k-small-grpo-task49-controls-v1'
    prep=dict(schema='baseline32k_small_GRPO_task49_continuation_readiness_PREP_v1',created_UTC=datetime.now(timezone.utc).isoformat(),
        default_off=True,dispatch_allowed=False,canonical_selection=dict(task_number=49,instance_id='fastapi_11355',dataset_row=row_metadata,
            snapshot=snapshot_ref,source_sha256=pins),controls_source=ref(controls.__file__),prior_zero_skip=prior,
        actual_task47_readout=ref(readout_path),original_protocol=dict(seeds=list(range(731731,731737)),K=6,
            agent_requests=8,generation_tokens_per_request=512,tool_seconds=30,combined_context_cap=32768,
            learner_sequence_max=32768,collector_seconds=360,original_diagnostic_seconds=120,parent_seconds=3300,update_seconds=900,restore_seconds=180,
            actual_q_objective='Prospective actual-q clipped-token/offpolicy surrogate; original rewards/zero-skip retained, correspondence held.'),
        controls_limits=controls.BOUNDS,planned_controls_command=['env','BASELINE32K_TASK49_ROOT_PREP_ADMITTED=1','CUDA_VISIBLE_DEVICES=',
            'PYTHONDONTWRITEBYTECODE=1','OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','taskset','-c','44','timeout','245s',
            'prlimit','--as=34359738368','uv','run','--offline','--no-project','--python',str(ROOT/'benchmarks/.venv/bin/python'),
            str(Path(controls.__file__)),'--controls','--output',str(output),'--after-receipt',str(receipt),'--after-receipt-sha256',ref(receipt)['sha256']],
        expected_controls=dict(reference=dict(resolved=True,pytest_exit_code=0),empty=dict(resolved=False,pytest_exit_code=1),excluded_tests=[]),
        controls_scope='Functional readiness CPU44/one Docker CPU, original8GiB cachedimage/bridge/pullnever; no performance comparison or actor rollout.',
        source_contract=dict(literal_original_controls_source_inverse=True,native_carry_source_inverse=True,
            native_restore_insertions=1,consumed_groups=prior['consumed_groups'],actual_default_off=json.loads(default.stdout)),
        no_payload_hashing=True,framework_GPU_Docker_network_calls=0,
        blockers=['Snapshot229MB compressed: expanded/reset/reference/empty output size under512MiB cap not yet proven; root must bound this before execution.',
            'Actual clean snapshot/published baseline tree and original reference+empty grader controls not yet earned.',
            'Fresh task49 episode/binder and root packet/admission required after controls; all six actor attempts remain new.',
            'Original density correspondence held; genuine learner update/complete-cycle useful work/600s windows remain unqualified.'])
    path=HERE/(PREFIX+'continuation-readiness-PREP-v1.json');write(path,prep)
    print(json.dumps(dict(PREP=ref(path),selection=ref(selection_path),source_contract_passed=True,GPU_Docker_framework_network_calls=0)))

if __name__=='__main__':main()
