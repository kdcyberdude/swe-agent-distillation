"""Default-off fresh TRAIN49 packet with exact consumed31+40+43+46+47 carry."""
import copy
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREFIX='baseline32k-small-grpo-cycle-'

def ref(path):
    path=Path(path)
    if path.stat().st_size>2**20:raise ValueError('Compact source/metadata only')
    raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def read(path):ref(path);return json.loads(Path(path).read_text())
def write(name,value):
    path=HERE/(PREFIX+name+'-v13.json')
    with path.open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')
    return ref(path)

def prepare():
    began=time.monotonic();assert os.sched_getaffinity(0)=={42}
    previous_path=HERE/(PREFIX+'preparation-v12.json');previous=read(previous_path)
    binding_path=HERE/'baseline32k-small-grpo-task49-binding-PREP-v1.json';added=read(binding_path)
    proof_path=HERE/(PREFIX+'integration-proof-v13.json');proof=read(proof_path)
    assert previous['default_off'] and not previous['dispatch_allowed']
    assert added['default_off'] and not added['dispatch_allowed'] and added['task_number']==49
    assert proof['passed'] and proof['controller_public_interface_passed'] and proof['exact_consumed_task_numbers']==[31,40,43,46,47]
    spec=importlib.util.spec_from_file_location('_held_task49_carry',HERE/'baseline32k-small-grpo-task49-carry-state-v1.py')
    carry=importlib.util.module_from_spec(spec);spec.loader.exec_module(carry)
    prior=carry.prior_binding();assert prior==added['prior_zero_skip'] and len(prior['consumed_groups'])==5
    prep=copy.deepcopy(previous);binding=prep['baseline_binding'];binding.pop('resume_epoch',None)
    binding['prior_zero_skip']=prior
    binding['evidence']['original_task_grader']=ref(ROOT/'benchmarks/results/training_perf/baseline32k-small-grpo-task49-controls-v2/result.json')
    content=read(prep['current_content']['path'])
    assert content['current_boot_id']==Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    for name in ('model','adapter'):
        row=content[name];stat=Path(row['path']).stat()
        assert [stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns]==row['stat']
    paths=[previous_path,binding_path,proof_path]+[HERE/(PREFIX+name+'-v13.py')
        for name in ('entry','learner','launch','prepare','integration-proof')]
    extra={str(path):ref(path)['sha256'] for path in paths}
    sources=dict(previous['source_sha256'])
    additions={**added['source_sha256'],**extra};fresh_bytes=0
    for name,digest in additions.items():
        if name in sources:
            assert sources[name]==digest,'Conflicting immutable source pin: '+name
        elif name==prior['resume']['path']:
            assert digest==prior['resume']['sha256']
        else:
            path=Path(name);before=path.stat();actual=ref(path);after=path.stat()
            assert [before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns]==[after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns]
            assert actual['sha256']==digest,name;fresh_bytes+=actual['bytes']
        sources[name]=digest
    assert fresh_bytes<16*2**20 and time.monotonic()-began<30
    prep.update(source_sha256=sources,task_number=49,task_id='fastapi_11355',
        logical_cycle_id='baseline32k_small_TRAIN49_K6_20261012_v13',
        held_predecessor=ref(previous_path),held_task_binding=ref(binding_path),
        created_UTC=datetime.now(timezone.utc).isoformat(),default_off=True,dispatch_allowed=False,source_review_passed=False,
        source_preparation_revision='Fresh canonical49, exact closed47 zero-skip carry once; all six actor rows new. Original native public collector/learner routes, policy/math/quality/seeds/budgets unchanged.',
        source_read_cost=dict(bytes_read=fresh_bytes,seconds=time.monotonic()-began,CPU_affinity=[42],limit_bytes=16*2**20,
            model_payload_reads=0,resume_tensor_payload_reads=0,model_adapter_stat_join_passed=True,GPU_Docker_framework_calls=0,
            retained_full_content_authority_reused=True,immutable_old_source_pins_reused=len(previous['source_sha256']),
            old_source_payloads_freshly_rehashed=False,prior_resume_digest_basis='Actual closed47 save/native restore; no resume tensor read.'))
    prep_ref=write('preparation',prep)
    packet=copy.deepcopy(read(HERE/'e2b-grpo-eight-request-resume-20261008-packet-v1.json'))
    packet.pop('current_boot_authority',None)
    packet.update(task_id='fastapi_11355',cycle_id=prep['logical_cycle_id'],learner_sequence_max=32768,
        parent_timeout_seconds=3300,update_timeout_seconds=900,restore_timeout_seconds=180,
        baseline_binding=binding,source_preparation=prep_ref,default_off=True,dispatch_admitted=False,
        status='HELD_NO_FRESH_ROOT_AUTHORITY_OR_LEASE')
    packet['rollout_budget']['parent_timeout_seconds']=3300
    packet['identity']['snapshot_sha256']=added['snapshot_sha256']
    packet['checkpoint_identity']['stat']=content['model']['stat']
    packet['source_sha256']={**sources,prep_ref['path']:prep_ref['sha256']}
    packet_ref=write('packet-HELD',packet)
    manifest=dict(label='baseline32k-small-grpo-TRAIN49-fullcycle-v13',kind='performance',
        default_off=True,dispatch_allowed=False,root_dispatch_authority=False,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(HERE/(PREFIX+'launch-v13.py')),
            '--run','--packet',packet_ref['path'],'--output','{output}'],gpus=list(range(6)),
        cpu_threads=14,worker_threads=4,max_ram_gib=64,timeout_seconds=3600,
        max_gpu_memory_mib={str(i):30000 if i==0 else 22528 if i==2 else 512 for i in range(6)},
        source_sha256={**packet['source_sha256'],packet_ref['path']:packet_ref['sha256']},
        decision='Original TRAIN49 K6, actualGPU0 actor/GPU2 learner, all6 exclusive; fresh tasks/seeds and original actualq/rewards retained, exact consumed31+40+43+46+47 optimizer/RNG carry once. Genuine zero-variance skip remains mandatory when earned.',
        blocking_dependencies=['Root complete-map/current-content/actual-controller independent review.',
            'Fresh root authority within60s and immediate all6 exclusive dispatch; no manufactured learner/reward.'])
    manifest['external_runtime_dependencies']={k:v for k,v in manifest['source_sha256'].items() if not Path(k).is_relative_to(ROOT)}
    manifest['source_sha256']={k:v for k,v in manifest['source_sha256'].items() if Path(k).is_relative_to(ROOT)}
    manifest_ref=write('manifest-HELD',manifest)
    print(json.dumps(dict(preparation=prep_ref,packet=packet_ref,manifest=manifest_ref,source_count=len(sources),fresh_compact_read_bytes=fresh_bytes)))

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',action='store_true')
    if parser.parse_args().prepare:prepare()
    else:print('{"default_off":true,"GPU_Docker_framework_calls":0,"dispatch_allowed":false}')
