"""Small admission proof for the existing six-update quality contract, without Torch."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ENTRY = HERE / 'sft31_gpu_input_layout_quality_entry_v1.py'
PLAN = HERE / 'sft31-gpu-input-layout-quality-v1-plan.json'
MANIFEST = HERE / 'sft31-gpu-input-layout-quality-v1-manifest.json'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def run():
    began = time.monotonic()
    outer = load(ENTRY, '_quality_layout_admission_check')
    base = outer.namespace()
    original = load(outer.BASE, '_original_layout_admission_check')
    plan = json.loads(PLAN.read_text())
    manifest = json.loads(MANIFEST.read_text())
    for name in ('main', 'configure', 'finish'):
        assert getattr(base, name).__code__.co_code == getattr(original, name).__code__.co_code
        assert getattr(base, name).__code__.co_consts == getattr(original, name).__code__.co_consts
    expected = original.sft_argv('{output}')
    expected[expected.index('--repeats') + 1] = '6'
    expected += ['--export-adapters', '--quality-inputs', str(outer.HOLDOUT),
                 '--quality-inputs-sha256', outer.HOLDOUT_SHA]
    assert base.sft_argv('{output}') == plan['sft_argv'] == expected
    schedule = load(base.PERF / 'varying_input.py', '_quality_layout_schedule_check').BatchSchedule(
        json.loads(base.INPUTS.read_text()))
    assert [schedule.index(i) for i in range(7)] == [0, 0, 1, 2, 3, 4, 5]
    assert schedule.totals(6) == {'global_input_tokens': 58910, 'global_target_tokens': 2365}
    env = {'WORLD_SIZE': '6', 'LOCAL_RANK': '0', 'CUDA_VISIBLE_DEVICES': ','.join(plan['uuids'])}
    with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, env), patch.object(
            sys, 'argv', [str(ENTRY), '--layout', 'gpu', '--output', directory]):
        assert base.preflight() == plan
        witness = json.loads((Path(directory) / 'gpu-layout-quality-wrapper-rank0.json').read_text())
        assert witness['actual_original_SFT_argv'] == base.sft_argv(directory)
        assert witness['shared_entry_sha256'] == outer.BASE_SHA
        assert witness['outer_entry_sha256'] == base.sha(ENTRY)
        with patch.object(sys, 'argv', [str(ENTRY), '--layout', 'cpu', '--output', directory]):
            try:
                base.preflight()
            except RuntimeError as error:
                assert 'Only the selected candidate' in str(error)
            else:
                raise AssertionError('Automatic fresh control was not rejected')
    queue = load(base.PERF / 'gpu_queue.py', '_quality_layout_queue_check')
    assert queue.validate(manifest) == manifest
    assert manifest['gpus'] == list(range(6)) and manifest['cpu_threads'] == 24
    assert manifest['worker_threads'] == 4 and manifest['max_ram_gib'] == 208
    assert manifest['timeout_seconds'] == 1200
    assert 'torch' not in sys.modules and 'numpy' not in sys.modules
    paths = (ENTRY, PLAN, MANIFEST, Path(__file__))
    return {'schema': 'sft31_gpu_input_layout_quality_preparation_v1',
        'status': 'PASS_source_admission_only_runtime_unmeasured',
        'elapsed_seconds': time.monotonic() - began,
        'CPU_affinity': sorted(os.sched_getaffinity(0)),
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'source_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
        'verified_source_pin_count': len(plan['source_sha256']),
        'verified_manifest_pin_count': len(manifest['source_sha256']),
        'checks': ['Original shared main/configure/finish code and constants unchanged',
            'Only repeats6 plus original heldout and adapter-export flags added',
            'Warmup0 then six continuous batches0..5; 58910 input and2365 supervised tokens',
            'Actual preflight validates source pins and bounded checkpoint stat/header before Torch',
            'Outer/shared source lineage and actual SFT argv recorded',
            'Unselected CPU quality run rejected', 'Candidate manifest passes static queue admission',
            'No Torch, NumPy, model, GPU, HTTP or Docker execution'],
        'reused_reference_job': plan['reference']['job'],
        'quality_reference_reuse': 'Same frozen runtime/fixture/initial state already verified; historical timing separate',
        'full_model_gradient_exactness': False, 'training_quality_result': None,
        'candidate_runtime_started_by_this_check': False}


if __name__ == '__main__':
    result = run()
    path = HERE / 'sft31-gpu-input-layout-quality-v1-preparation.json'
    with path.open('x') as file:
        json.dump(result, file, indent=2)
        file.write('\n')
    print(json.dumps({'status': result['status'], 'elapsed_seconds': result['elapsed_seconds'],
                      'peak_RSS_bytes': result['peak_RSS_bytes'], 'path': str(path)}))
