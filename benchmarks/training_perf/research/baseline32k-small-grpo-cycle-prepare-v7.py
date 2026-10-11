"""CPU-only fresh task43 source closure; retained content authority, no dispatch."""
import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
PREFIX = 'baseline32k-small-grpo-cycle-'


def ref(path):
    path = Path(path)
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(path=str(path), bytes=path.stat().st_size, sha256=digest)


def prepare():
    start = time.monotonic()
    previous_path = HERE/(PREFIX+'preparation-v5.json')
    previous = json.loads(previous_path.read_text())
    prep = copy.deepcopy(previous)
    binding = prep['baseline_binding']
    binding.pop('resume_epoch', None)
    binding['evidence']['original_task_grader'] = ref(HERE.parents[2]/
        'benchmarks/results/training_perf/baseline32k-small-grpo-task43-grader-v1/result.json')
    carry_path = HERE/'baseline32k-small-grpo-task43-carry-state-v1.py'
    spec = importlib.util.spec_from_file_location('_root_task43_carry', carry_path)
    carry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(carry)
    binding['prior_zero_skip'] = carry.prior_binding()
    content = json.loads(Path(prep['current_content']['path']).read_text())
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    assert content['current_boot_id'] == boot
    for key in ('model', 'adapter'):
        value = content[key]
        stat = Path(value['path']).stat()
        assert [stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns] == value['stat']
    links = [ref(previous_path), prep['current_content'], prep['content_scan']]
    links += list(binding['evidence'].values())
    links += list(binding['prior_zero_skip']['refs'].values())
    links += [binding['prior_zero_skip'][key] for key in ('carry_source', 'resume')]
    for name in ('entry', 'learner', 'launch', 'admit', 'prepare'):
        links.append(ref(HERE/(PREFIX+name+'-v7.py')))
    for name in ('binder-v2.py', 'carry-state-v1.py', 'selection-v1.json',
                 'binder-review-v2.json', 'binder-review-v2.py'):
        links.append(ref(HERE/('baseline32k-small-grpo-task43-'+name)))
    results = HERE.parents[2]/'benchmarks/results/training_perf'
    links += [ref(results/'baseline32k-small-grpo-task43-reset-v1'/name)
              for name in ('result.json', 'upstream-commit.json')]
    failed = results/'gpu_queue/jobs/baseline32k-small-grpo-TRAIN43-fullcycle-v6'
    failure_receipt = ref(failed/'receipt.json')
    links += [failure_receipt, ref(failed/'worker/full-cycle-parent.json'),
              ref(failed/'worker/collector0.log')]
    selection = json.loads((HERE/'baseline32k-small-grpo-task43-selection-v1.json').read_text())
    expected = {**previous['source_sha256'], **selection['sources'],
                **{link['path']:link['sha256'] for link in links}}
    checked, read_bytes = {}, 0
    for path, digest in expected.items():
        before = Path(path).stat()
        actual = ref(path)
        after = Path(path).stat()
        fields = ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns')
        assert all(getattr(before, field) == getattr(after, field) for field in fields) \
            and actual['sha256'] == digest, 'Source changed: '+path
        checked[path] = digest
        read_bytes += actual['bytes']
        assert time.monotonic()-start < 120 and read_bytes < 2**30
    for key in ('source_delta', 'preparation_v3', 'resume_source_cost'):
        prep.pop(key, None)
    prep.update(source_sha256=checked, task_number=43, task_id='rich_3675',
        logical_cycle_id='baseline32k_small_TRAIN43_K6_20261011_v7',
        held_predecessor=ref(previous_path), retained_task43_startup_failure=failure_receipt, created_UTC=datetime.now(timezone.utc).isoformat(),
        source_preparation_revision='Fresh original task43 K6 after retained metadata-only startup failure; repaired native snapshot API and exact prior zero-skip state; no earned task43 actor rows exist.',
        source_read_cost=dict(bytes_read=read_bytes,seconds=time.monotonic()-start,
            CPU_affinity=sorted(os.sched_getaffinity(0)),limit_bytes=2**30,
            model_payload_reads=0,model_adapter_stat_join_passed=True,
            GPU_Docker_framework_calls=0,retained_full_content_authority_reused=True),
        default_off=True,dispatch_allowed=False,source_review_passed=False)
    path = HERE/(PREFIX+'preparation-v7.json')
    with path.open('x') as stream:
        json.dump(prep,stream,indent=2,allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(preparation=ref(path),source_count=len(checked),read_bytes=read_bytes)))


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    if parser.parse_args().prepare:
        prepare()
    else:
        print('{"default_off":true,"GPU_calls":0}')
