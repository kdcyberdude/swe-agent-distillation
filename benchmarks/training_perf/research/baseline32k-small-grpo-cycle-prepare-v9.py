"""Prepare a held original TRAIN46 packet and full inherited source closure.

Fresh hashes cover compact additions only. Old immutable pins and resume tensor
digests reuse earned receipts explicitly; root review/admission remains required.
No framework, model/tensor payload, authority, owner sample or GPU is executed.
"""
import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'baseline32k-small-grpo-cycle-'


def ref(path):
    path = Path(path)
    assert path.stat().st_size <= 2**20, 'Compact source/metadata only'
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def read(path):
    ref(path)
    return json.loads(Path(path).read_text())


def write(name, value):
    path = HERE/(PREFIX+name+'-v9.json')
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return ref(path)


def prepare():
    start = time.monotonic()
    assert os.sched_getaffinity(0) == {44}, 'CPU44 bounded metadata preparation'
    previous_path = HERE/(PREFIX+'preparation-v8.json')
    previous = read(previous_path)
    assert previous['default_off'] and not previous['dispatch_allowed']
    binding_prep_path = HERE/'baseline32k-small-grpo-task46-binding-PREP-v1.json'
    added = read(binding_prep_path)
    assert added['source_review_passed'] and not added['dispatch_admitted']
    carry_path = HERE/'baseline32k-small-grpo-task46-carry-state-v1.py'
    spec = importlib.util.spec_from_file_location('_held_task46_carry', carry_path)
    carry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(carry)
    prior = carry.prior_binding()
    assert prior == added['exact_prior_zero_skip'] and len(prior['consumed_groups']) == 3
    prep = copy.deepcopy(previous)
    binding = prep['baseline_binding']
    binding.pop('resume_epoch', None)
    binding['prior_zero_skip'] = prior
    binding['evidence']['original_task_grader'] = ref(ROOT/
        'benchmarks/results/training_perf/baseline32k-small-grpo-task46-grader-v1/result.json')
    content = read(prep['current_content']['path'])
    assert content['current_boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    for key in ('model', 'adapter'):
        row = content[key]
        stat = Path(row['path']).stat()
        assert [stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns] == row['stat']
    extra_paths = [previous_path, binding_prep_path]
    extra_paths += [HERE/(PREFIX+role+'-v9.py') for role in
                    ('entry','learner','launch','prepare','integration-proof')]
    extra = {str(path): ref(path)['sha256'] for path in extra_paths}
    sources = {**previous['source_sha256'], **added['sources_sha256'], **extra}
    fresh_bytes = 0
    for path, digest in {**added['sources_sha256'], **extra}.items():
        if path == prior['resume']['path']:
            assert digest == prior['resume']['sha256']
            continue
        before = Path(path).stat()
        actual = ref(path)
        after = Path(path).stat()
        assert all(getattr(before,key) == getattr(after,key) for key in
                   ('st_dev','st_ino','st_size','st_mtime_ns','st_ctime_ns'))
        assert actual['sha256'] == digest, path
        fresh_bytes += actual['bytes']
    assert fresh_bytes < 16*2**20 and time.monotonic()-start < 30
    prep.update(source_sha256=sources, task_number=46, task_id='requests_7309',
        logical_cycle_id='baseline32k_small_TRAIN46_K6_20261011_v9',
        held_predecessor=ref(previous_path), held_task_binding=ref(binding_prep_path),
        created_UTC=datetime.now(timezone.utc).isoformat(),
        source_preparation_revision='Fresh original canonical TRAIN46; public native snapshot API, prior31+40+43 zero-skip carry exactly once; original private algorithms and budgets unchanged.',
        source_read_cost=dict(bytes_read=fresh_bytes,seconds=time.monotonic()-start,
            CPU_affinity=[44],limit_bytes=16*2**20,model_payload_reads=0,
            resume_tensor_payload_reads=0,model_adapter_stat_join_passed=True,
            GPU_Docker_framework_calls=0,retained_full_content_authority_reused=True,
            immutable_old_source_pins_reused=len(previous['source_sha256']),
            old_source_payloads_freshly_rehashed=False,
            prior_resume_digest_basis='Earned exact closed task43 save/native-restore receipt; tensor not read.'),
        default_off=True,dispatch_allowed=False,source_review_passed=False)
    prep_ref = write('preparation', prep)
    packet = copy.deepcopy(read(HERE/'e2b-grpo-eight-request-resume-20261008-packet-v1.json'))
    packet.pop('current_boot_authority', None)
    packet.update(task_id='requests_7309',cycle_id=prep['logical_cycle_id'],learner_sequence_max=32768,
        parent_timeout_seconds=3300,update_timeout_seconds=900,restore_timeout_seconds=180,
        baseline_binding=binding,source_preparation=prep_ref,default_off=True,
        dispatch_admitted=False,status='HELD_NO_FRESH_ROOT_AUTHORITY_OR_LEASE')
    packet['rollout_budget']['parent_timeout_seconds'] = 3300
    packet['identity']['snapshot_sha256'] = read(HERE/
        'baseline32k-small-grpo-task46-PREP-v1.json')['controls']['snapshot_sha256']
    packet['checkpoint_identity']['stat'] = content['model']['stat']
    packet['source_sha256'] = {**sources,prep_ref['path']:prep_ref['sha256']}
    packet_ref = write('packet-HELD', packet)
    manifest = dict(label='baseline32k-small-grpo-TRAIN46-fullcycle-v9',kind='performance',
        default_off=True,dispatch_allowed=False,root_dispatch_authority=False,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(HERE/(PREFIX+'launch-v9.py')),
                 '--run','--packet',packet_ref['path'],'--output','{output}'],
        gpus=list(range(6)),cpu_threads=14,worker_threads=4,max_ram_gib=64,timeout_seconds=3600,
        max_gpu_memory_mib={str(i):30000 if i==0 else 22528 if i==2 else 512 for i in range(6)},
        source_sha256={**packet['source_sha256'],packet_ref['path']:packet_ref['sha256']},
        decision='Held original TRAIN46 K6 cycle under all-six exclusive comparison lease; actual GPU0 actor/GPU2 learner; original reward/q/zero-skip/math/seeds retained, exact prior31+40+43 state carried once. Root must publish fresh reviewed authority and current owners/leases before dispatch.',
        blocking_dependencies=['Independent root complete-map/actual-controller review.',
            'Root validates eligible immutable content reuse/fresh source pins and prior resume digest.',
            'Fresh root authority and all-six exclusive lease; controlled running cost comparison must first release.'])
    manifest['external_runtime_dependencies'] = {k:v for k,v in manifest['source_sha256'].items()
        if not Path(k).is_relative_to(ROOT)}
    manifest['source_sha256'] = {k:v for k,v in manifest['source_sha256'].items()
        if Path(k).is_relative_to(ROOT)}
    manifest_ref = write('manifest-HELD', manifest)
    print(json.dumps(dict(preparation=prep_ref,packet=packet_ref,manifest=manifest_ref,
                         source_count=len(sources),fresh_compact_read_bytes=fresh_bytes)))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    if parser.parse_args().prepare:
        resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20))
        signal.alarm(30)
        prepare()
    else:
        print('{"default_off":true,"GPU_Docker_framework_calls":0,"dispatch_allowed":false}')
