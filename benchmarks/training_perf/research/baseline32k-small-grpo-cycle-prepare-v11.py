"""Held paid task46 prefix continuation; no authority, payload read or dispatch."""
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREFIX='baseline32k-small-grpo-cycle-'
RECOVERY=ROOT/'benchmarks/results/training_perf/baseline32k-small-grpo-task46-prefix-v1'


def ref(path):
    path=Path(path)
    assert path.stat().st_size<=2**20, 'Compact source/metadata only'
    raw=path.read_bytes()
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def read(path):
    ref(path)
    return json.loads(Path(path).read_text())


def write(name,value):
    path=HERE/(PREFIX+name+'-v11.json')
    with path.open('x') as stream: json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')
    return ref(path)


def prepare():
    began=time.monotonic()
    assert os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    old_path=HERE/(PREFIX+'preparation-v10.json');old=read(old_path)
    old_review_path=HERE/(PREFIX+'review-v10.json');review=read(old_review_path)
    assert review['source_review_passed'] and not review['blockers']
    assert review['reviewed_source_sha256']==old['source_sha256']
    proof_path=HERE/(PREFIX+'integration-proof-v11.json');proof=read(proof_path)
    assert proof['passed'] and not proof['blockers'] and proof['prior_consumed_tasks']==[31,40,43]
    prefix_path=RECOVERY/'prefix.json';prefix=read(prefix_path)
    assert ref(prefix_path)['sha256']=='031054e1b389ae60dc49361cbdeeb2ffd1dc8e7ea82fcf4d2f86a2f1f95766ec'
    root_result_path=RECOVERY/'result.json';earned=read(root_result_path)
    assert earned['passed'] and earned['actual_density_calls_checked']==40
    assert earned['rewards']==[0.0]*5 and earned['learner_updates']==0 and earned['actor_rollouts_repeated']==0
    assert prefix['logical_cycle_id']==old['logical_cycle_id'] and prefix['completed_indices']==list(range(5))
    assert prefix['pending_indices']==[5] and prefix['old_epoch_closed_owned_cleanup_verified']
    paths=[old_path,old_review_path,proof_path,prefix_path,root_result_path]
    paths += [HERE/(PREFIX+role+'-v11.py') for role in ('entry','learner','launch','admit','prepare','integration-proof')]
    paths += [HERE/'baseline32k-small-grpo-task46-resume-epoch-v1.py',
              HERE/'baseline32k-small-grpo-task46-resume-epoch-CPUproof-v1.py',
              HERE/'baseline32k-small-grpo-task46-resume-epoch-CPUproof-v1.json',
              HERE/'baseline32k-small-grpo-task46-prefix-producer-v1.py',
              HERE/'baseline32k-small-grpo-task46-candidate-grader-v1.py',
              HERE/'baseline32k-small-grpo-task46-reward-classification-v1.py']
    fresh={str(p):ref(p)['sha256'] for p in paths}
    sources=dict(old['source_sha256'])
    for source_map in (prefix['required_source_sha256'],fresh):
        for path,digest in source_map.items():
            assert path not in sources or sources[path]==digest, 'Immutable inherited pin changed: '+path
            sources[path]=digest
    prep=copy.deepcopy(old)
    prep['baseline_binding']['resume_epoch']=dict(prefix=ref(prefix_path),retained_indices=list(range(5)),new_indices=[5])
    prep.update(source_sha256=sources,logical_cycle_id=old['logical_cycle_id'],implementation_revision=11,
        created_UTC=datetime.now(timezone.utc).isoformat(),held_predecessor=ref(old_path),
        implementation_source_proof=ref(proof_path),actual_prefix_producer=ref(root_result_path),
        source_preparation_revision='Original same-policy logicalcycle10 continuation: immutable paid0-4, original index5 only; cached per-row actual-q/epoch validator; prior31+40+43 state carried once.',
        source_read_cost=dict(bytes_read=sum(ref(p)['bytes'] for p in paths),seconds=time.monotonic()-began,
            CPU_affinity=[44],limit_bytes=16*2**20,model_payload_reads=0,resume_tensor_payload_reads=0,
            episode_density_payload_reads=0,immutable_original_pins_reused=len(old['source_sha256']),
            original_review_reuse=ref(old_review_path),
            prefix_payload_digest_reuse=ref(root_result_path),prefix_payload_original_root_checked_bytes=earned['new_source_bytes_hashed'],
            prefix_payload_original_root_density_calls=40,
            scope='Fresh compact additions only; original390 sourcepins reused, actual prefix payload/77digest pins reused from bounded earned root producer. Root complete-map review still required.'),
        default_off=True,dispatch_allowed=False,source_review_passed=False,
        resumed_cycle_time_scope=dict(current_job_only=True,whole_logical_cycle_wall_seconds=None,
            retained_failed_parent_seconds=prefix['original_failed_parent_seconds'],native_regrade_seconds=prefix['native_regrade_seconds'],
            prior_attempt4_episode_wall_seconds=None,scheduling_gap_unknown=True),
        blocking_dependencies=['Independent root complete-map review of exact source closure and actual prefix evidence.',
            'Fresh original authority minted only when all-six exclusive dispatch is ready, actual initial age<=60s.'])
    assert prep['baseline_binding']['collector_process_timeout_seconds']==360
    assert prep['baseline_binding']['original_diagnostic_episode_timeout_seconds']==120
    assert prep['parent_seconds']==3300 and prep['update_seconds']==900 and prep['restore_seconds']==180
    prep_ref=write('preparation',prep)
    packet=read(HERE/(PREFIX+'packet-HELD-v9.json'))
    assert 'current_boot_authority' not in packet
    packet.update(cycle_id=prep['logical_cycle_id'],baseline_binding=prep['baseline_binding'],source_preparation=prep_ref,
                  default_off=True,dispatch_admitted=False,status='HELD_PREFIX04_NO_FRESH_ROOT_AUTHORITY_OR_LEASE')
    packet['source_sha256']={**sources,prep_ref['path']:prep_ref['sha256']}
    assert prefix['common_policy']=={key:packet['identity'][key] for key in prefix['common_policy']}
    packet_ref=write('packet-HELD',packet)
    manifest=read(HERE/(PREFIX+'manifest-HELD-v9.json'))
    manifest.update(label='baseline32k-small-grpo-TRAIN46-fullcycle-v11',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(HERE/(PREFIX+'launch-v11.py')),
                 '--run','--packet',packet_ref['path'],'--output','{output}'],
        decision='Retain paid original task46 attempts0-4 with actual old identity/q/reward; collect only index5 seed731736 under original360/120 budgets, then genuine clipped update or original zero-variance skip. Six reserved GPUs, actual0+2 recipe; unknown whole-logical-cycle wall, numerics/quality held.',
        source_sha256={**packet['source_sha256'],packet_ref['path']:packet_ref['sha256']},
        blocking_dependencies=prep['blocking_dependencies'])
    manifest['external_runtime_dependencies']={k:v for k,v in manifest['source_sha256'].items() if not Path(k).is_relative_to(ROOT)}
    manifest['source_sha256']={k:v for k,v in manifest['source_sha256'].items() if Path(k).is_relative_to(ROOT)}
    manifest_ref=write('manifest-HELD',manifest)
    assert time.monotonic()-began<30 and prep['source_read_cost']['bytes_read']<16*2**20
    print(json.dumps(dict(preparation=prep_ref,packet=packet_ref,manifest=manifest_ref,
                         source_count=len(sources),fresh_compact_bytes=prep['source_read_cost']['bytes_read'],authority_issued=False)))


if __name__=='__main__':
    if sys.argv[1:]!=['--prepare']: print('{"default_off":true,"authority_issued":false,"GPU_calls":0}')
    else:
        resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20));signal.alarm(30)
        prepare()
