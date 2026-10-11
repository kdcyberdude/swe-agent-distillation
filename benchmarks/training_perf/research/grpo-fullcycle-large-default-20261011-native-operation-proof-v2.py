"""CPU45 source/admission/default-off and inherited lifecycle proof."""
import ast
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import struct
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
PREFIX = 'grpo-fullcycle-large-default-20261011-'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reject(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError('Invalid preparation admitted')


def main():
    began = time.monotonic()
    builder = load(HERE / (PREFIX + 'native-operation-build-v2.py'), 'build_source')
    worker_path = HERE / (PREFIX + 'native-operation-worker-v2.py')
    controller_path = HERE / (PREFIX + 'native-operation-controller-v2.py')
    assert worker_path.read_text() == builder.worker_source()
    assert controller_path.read_text() == builder.controller_source()
    worker = load(worker_path, 'held_worker')
    prep = json.loads(worker.PREP.read_text())
    queue = json.loads((HERE / (PREFIX + 'native-operation-queue-PREP-v2.json')).read_text())
    source_bytes = 0
    for filename, expected in prep['source_sha256'].items():
        raw = Path(filename).read_bytes()
        source_bytes += len(raw)
        assert len(raw) <= 2**20 and hashlib.sha256(raw).hexdigest() == expected
    assert source_bytes < 64*2**20
    assert queue['source_sha256'] == {**prep['source_sha256'], str(worker.PREP): worker.sha(worker.PREP)}
    assert queue['default_off'] and not queue['dispatch_allowed'] and queue['admission_required']
    assert queue['gpus'] == list(range(6)) and queue['timeout_seconds'] == 180
    assert prep['cost']['worker_seconds'] == 150 and prep['cost']['controller_seconds'] == 180
    assert set(prep['cost']['allocator_bytes'].values()) == {22*2**30}
    reject(lambda: worker.validate_plan(prep, prep))
    admitted = copy.deepcopy(prep)
    admitted.update(default_off=False, dispatch_allowed=True,
                    root_admission=dict(review={}, admitted=True, attempt_id='a'*32))
    assert worker.validate_plan(prep, admitted) is admitted
    for field in ('tokens', 'activation_storage', 'allocator', 'optimizer_steps'):
        altered = copy.deepcopy(admitted)
        altered['operation'][field] = 123
        reject(lambda: worker.validate_plan(prep, altered))
    for field in ('source_sha256', 'GPU_UUIDs', 'cost'):
        altered = copy.deepcopy(admitted)
        altered[field] = {}
        reject(lambda: worker.validate_plan(prep, altered))
    defaults = {}
    for path in (worker_path, controller_path, HERE / (PREFIX + 'native-operation-v1.py')):
        result = subprocess.run([sys.executable, str(path)], check=True, capture_output=True, text=True, timeout=10)
        defaults[path.name] = json.loads(result.stdout)
        assert defaults[path.name]['default_off'] is True
    old = ast.parse((HERE / (builder.OLD + 'worker-v1.py')).read_text())
    new = ast.parse(worker_path.read_text())
    functions = lambda tree: {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    original, candidate = functions(old), functions(new)
    for name in ('rank_leases', 'attention_binding', 'validate_plan', 'queue_sources'):
        assert ast.dump(original[name], include_attributes=False) == ast.dump(candidate[name], include_attributes=False)
    assert 'activation_storage_context' not in worker_path.read_text()
    assert 'fixture.run' not in worker_path.read_text()
    assert 'operation.run(torch, scheduler, policy' in worker_path.read_text()
    assert 'scheduler.ignored_init(original.init_policy, fully_shard, enabled=True)' in worker_path.read_text()
    header = prep['checkpoint_identity']
    path = Path(header['path'])
    info = path.stat()
    assert [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns] == header['stat']
    with path.open('rb') as stream:
        count = struct.unpack('<Q', stream.read(8))[0]
        assert 0 < count <= 2**20
        assert hashlib.sha256(stream.read(count)).hexdigest() == header['header_sha256']
    lifecycle = subprocess.run([sys.executable, str(HERE / (PREFIX + 'fullmodel-proof-v1.py'))],
                               capture_output=True, text=True, check=True, timeout=30)
    receipt = json.loads(lifecycle.stdout)
    assert receipt['passed'] and receipt['exact_last4_Function_slots'] == 14 and receipt['exact_last4_raw_gathers'] == 8
    report = dict(passed=True, schema='grpo_native_complete_group_CPU_preparation_v2',
                  worker_sha256=worker.sha(worker_path), controller_sha256=worker.sha(controller_path),
                  plan_sha256=worker.sha(worker.PREP), source_bytes=source_bytes,
                  checkpoint_header_bytes=count, checkpoint_payload_reads=0,
                  inherited_six_fake_rank_lifecycle=receipt, default_paths=defaults,
                  default_off=True, dispatch_allowed=False, GPU_calls=0,
                  source_bound_plan_negative_tests=7, native_CUDA_autograd_qualified=False,
                  memory_fit_qualified=False, numerical_qualified=False, training_quality_qualified=False,
                  fullpolicy_qualified=False, CPU_affinity=sorted(os.sched_getaffinity(0)),
                  CPU_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                  CPU_wall_seconds=time.monotonic()-began)
    assert report['CPU_affinity'] == [45] and report['CPU_peak_RSS_bytes'] < 2**30
    assert report['CPU_wall_seconds'] < 180
    print(json.dumps(report, sort_keys=True))


if __name__ == '__main__':
    main()
