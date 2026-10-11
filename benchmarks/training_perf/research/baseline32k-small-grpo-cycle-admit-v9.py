"""Root source review and fresh authority for the unchanged TRAIN46 cycle."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import time
from types import FunctionType

prior = __import__('baseline32k-small-grpo-cycle-admit-v8')
HERE, PREFIX = prior.HERE, prior.PREFIX


def write(name, value):
    path = HERE / (PREFIX + name + '-v9.json')
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return prior.ref(path)


def review():
    began = time.monotonic()
    prep_path = HERE / (PREFIX + 'preparation-v9.json')
    prep = json.loads(prep_path.read_text())
    proof_path = HERE / (PREFIX + 'integration-proof-v9.json')
    proof = json.loads(proof_path.read_text())
    assert prep['default_off'] and not prep['dispatch_allowed']
    assert proof['passed'] and proof['controller_public_interface_passed'] and not proof['blockers']
    assert proof['actual_terminal_parent_task'] == prep['task_id'] == 'requests_7309'
    assert proof['exact_consumed_task_numbers'] == [31, 40, 43]
    assert not proof['actual_worker_body_executed']
    sources = prep['source_sha256']
    assert len(sources) == 379
    cost = 0
    for path, expected in sources.items():
        path = Path(path)
        before = path.stat()
        cost += before.st_size
        assert cost <= 2**30 and time.monotonic() - began < 60
        with path.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        after = path.stat()
        assert actual == expected, str(path)
        assert all(getattr(before, key) == getattr(after, key) for key in
                   ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns'))
    assert all(sources.get(path) == digest for path, digest in
               proof['freshly_checked_compact_source_sha256'].items()
               if path not in (str(HERE / (PREFIX + 'packet-HELD-v9.json')),))
    content = json.loads(Path(prep['current_content']['path']).read_text())
    assert content['current_boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    for key in ('model', 'adapter'):
        row = content[key]
        stat = Path(row['path']).stat()
        assert [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns] == row['stat']
    return write('review', dict(source_review_passed=True, root_authorized_once=True,
        blockers=[], reviewed_source_sha256=sources, actual_controller_proof=prior.ref(proof_path),
        checked_at_UTC=datetime.now(timezone.utc).isoformat(),
        CPU_resources=dict(core=46, seconds=time.monotonic()-began,
                           read_bytes=cost, max_read_bytes=2**30, model_payload_reads=0),
        scope='Full379 source/input digests and actual native collector/child-route CPU proof; unchanged model/adapter identity joined to retained full-content evidence. Numerical and training quality remain held.'))


def routed(value):
    if not isinstance(value, str):
        return value
    return (value.replace('-v8', '-v9').replace('-v7.py', '-v9.py')
        .replace('task43', 'task46').replace('TRAIN43', 'TRAIN46')
        .replace('rich_3675', 'requests_7309')
        .replace('7cb07e8147469a56f4233136be8e10df024e102d32e4e351d14882b851b72f70',
                 'cf8f38184e2a3d4d4f89ef7028c27fe80b09e5ffe912f19f37585899d368c089'))


admit = FunctionType(prior.admit.__code__.replace(co_consts=tuple(
    routed(value) for value in prior.admit.__code__.co_consts)),
    dict(vars(prior), write=write), prior.admit.__name__)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--review', action='store_true')
    action.add_argument('--admit', action='store_true')
    args = parser.parse_args()
    if not args.review and not args.admit:
        print('{"default_off":true,"GPU_framework_calls":0}')
    else:
        assert os.sched_getaffinity(0) == {46} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        resource.setrlimit(resource.RLIMIT_AS, (512*2**20, 512*2**20))
        signal.alarm(60)
        print(json.dumps(review())) if args.review else admit()
