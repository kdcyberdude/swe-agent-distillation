"""Root's fresh metadata authority for one bounded original K6 baseline cycle."""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'baseline32k-small-grpo-cycle-'


def ref(path):
    raw = Path(path).read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def write(name, value):
    path = HERE/(PREFIX+name+'-v5.json')
    with path.open('x') as stream:
        json.dump(value,stream,indent=2,allow_nan=False)
        stream.write('\n')
    return ref(path)


def admit():
    import sys
    sys.path[:0]=[str(HERE),str(HERE.parent)]
    import e2b_owner_snapshot_v2 as owners
    from gpu_queue import LAB,UUIDS,sample
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    prep_path = HERE/(PREFIX+'preparation-v5.json')
    prep = json.loads(prep_path.read_text())
    review_path = HERE/(PREFIX+'review-v5.json')
    review = json.loads(review_path.read_text())
    assert review['source_review_passed'] and not review['blockers']
    assert all(review['reviewed_source_sha256'].get(k)==v for k,v in prep['source_sha256'].items())
    assert prep['baseline_binding']['collector_process_timeout_seconds']==360
    assert 'resume_epoch' not in prep['baseline_binding']
    assert prep['baseline_binding']['prior_zero_skip']['optimizer_steps']==0
    assert prep['baseline_binding']['original_diagnostic_episode_timeout_seconds']==120
    baseline = sample(LAB)
    assert not baseline['active_lab_jobs']
    allowed = []
    compute = owners.compute_snapshot()
    assert not any(row['uuid'] in UUIDS[:6] for row in compute['rows'])
    for gpu in (0,2):
        assert all(row['type']=='G' for row in baseline['gpus'][gpu]['owners'])
        for row in baseline['gpus'][gpu]['owners']:
            existing = next((value for value in allowed if value['pid']==row['pid']),None)
            if existing is None:
                existing = {**owners.process_identity(row['pid']), 'kind':'graphics_only',
                    'allowed_training_graphics_gpus':[], 'compute_uuids':[]}
                allowed.append(existing)
            existing['allowed_training_graphics_gpus'].append(gpu)
    resource = write('owners',dict(passed=True,current_boot_id=boot,allowed_external_owners=allowed,
        requested_exclusive_gpus=list(range(6)),active_recipe_gpus=[0,2],GPU6_excluded=True,
        lease_status='Not held during CPU admission; queue/runtime must verify all six inherited leases at dispatch.',
        snapshot=baseline,compute_snapshot=compute,owner_scope='Expected graphics only; queue must hold all six UUID leases.'))
    cost = write('runtime-cost',dict(passed=True,current_boot_id=boot,max_admission_processes=9,
        total_read_bytes_limit=18*2**30,additional_repeat_reads_budgeted=True,
        decision='One fresh task40 K6 actual-q cycle with a disclosed360-second external collector budget; '
            'up to3300s including controlled100ms counters; exact prior zero-skip optimizer/RNG state carried, no actor rows reused. No quality or speedup promotion.',
        current_root_content_scan=prep['content_scan'],retained_root_content_read_bytes=11063260643,
        source_read_cost=prep['source_read_cost'],
        parent_seconds=3300,queue_seconds=3600,CPU=list(range(14)),RAM_GiB=56,Docker_RAM_GiB=8))
    content = json.loads(Path(prep['current_content']['path']).read_text())
    assert content['current_boot_id']==boot
    density = write('density-reuse',dict(passed=True,current_boot_id=boot,
        unchanged_actor_and_original_head_reference_gates=True,
        original_actual_q_clipped_objective_and_skip_retained=True,
        whole_policy_candidate_numerical_qualified=False,
        evidence=prep['baseline_binding']['evidence']))
    interpreter = write('interpreter',dict(passed=True,current_boot_id=boot,
        source=prep['content_scan'],path=str(ROOT/'benchmarks/.venv/bin/python'),
        scope='Fresh actual full interpreter hash is in root content scan; executable invoked through original venv path.'))
    packet = copy.deepcopy(json.loads((HERE/'e2b-grpo-eight-request-resume-20261008-packet-v1.json').read_text()))
    packet.update(cycle_id=prep['logical_cycle_id'],task_id='rich_3468',
        learner_sequence_max=32768,parent_timeout_seconds=3300,update_timeout_seconds=900,restore_timeout_seconds=180,
        baseline_binding=prep['baseline_binding'],graphics_session=allowed,source_preparation=ref(prep_path))
    packet['rollout_budget']['parent_timeout_seconds']=3300
    packet['identity']['snapshot_sha256']='d3463cbf7de5e600c583b7ae4c4e9b69f6a53427e7657b1786503ab329804cd1'
    packet['checkpoint_identity']['stat']=content['model']['stat']
    packet['source_sha256']={**prep['source_sha256'],str(prep_path):ref(prep_path)['sha256']}
    now=time.time_ns()
    authority=dict(schema='baseline32k_small_GRPO_full_cycle_authority_v1',passed=True,
        source_review_passed=True,root_authorized_once=True,current_boot_id=boot,
        issued_wall_time_ns=now,valid_until_wall_time_ns=now+3660*10**9,
        original_packet=prep['original_packet'],source_preparation=packet['source_preparation'],
        source_sha256=packet['source_sha256'],allowed_external_owners=allowed,
        baseline_binding=prep['baseline_binding'],independent_source_review=ref(review_path),
        root_reference_read_cost=cost,current_content_join=prep['current_content'],
        current_owner_review=resource,current_density_reuse_review=density,current_interpreter_review=interpreter)
    packet['current_boot_authority']=write('authority',authority)
    entry_path=HERE/(PREFIX+'entry-v5.py')
    spec=importlib.util.spec_from_file_location('_root_admission_check',entry_path)
    entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(entry)
    helper=entry.configure().admission_module()
    helper.authority_gate(packet,authority,content,prep,helper.original_packet(),boot=boot,now_ns=time.time_ns(),initial=True)
    packet_ref=write('packet',packet)
    manifest=dict(label='baseline32k-small-grpo-TRAIN40-fullcycle-v5',kind='performance',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(HERE/(PREFIX+'launch-v5.py')),
            '--run','--packet',packet_ref['path'],'--output','{output}'],
        gpus=list(range(6)),cpu_threads=14,worker_threads=4,max_ram_gib=64,timeout_seconds=3600,
        decision='32K-cap fresh task40 K6 cycle with external collection budget360s (original diagnostic120s); collect all six original seeds and carry the exact prior zero-skip state; genuine clipped actual-q update if reward variance; '
            'honest zero skip otherwise. Two-card recipe under six-card exclusive comparison reservation. '
            'Provisional numerics/quality, no speedup qualification.',source_sha256={**packet['source_sha256'],
                **{value['path']:value['sha256'] for value in (packet_ref,packet['current_boot_authority'],
                    ref(review_path),resource,cost,density,interpreter,prep['current_content'],prep['content_scan'])}},
        max_gpu_memory_mib={str(i):30000 if i==0 else 22528 if i==2 else 512 for i in range(6)})
    manifest['external_runtime_dependencies']={k:v for k,v in manifest['source_sha256'].items() if not Path(k).is_relative_to(ROOT)}
    manifest['source_sha256']={k:v for k,v in manifest['source_sha256'].items() if Path(k).is_relative_to(ROOT)}
    result=write('manifest',manifest)
    print(json.dumps(result))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--admit',action='store_true');args=parser.parse_args()
    if args.admit:admit()
    else:print('{"default_off":true,"GPU_calls":0}')
