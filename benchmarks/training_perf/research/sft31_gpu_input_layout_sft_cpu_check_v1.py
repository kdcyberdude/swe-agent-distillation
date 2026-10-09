"""Bounded stdlib-only admission/callback proof; no Torch/model/GPU execution."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import types
from unittest.mock import patch

RESEARCH = Path(__file__).resolve().parent
ENTRY = RESEARCH / 'sft31_gpu_input_layout_sft_entry_v1.py'
PLAN = RESEARCH / 'sft31-gpu-input-layout-sft-v1-plan.json'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rejects(callback):
    try:
        callback()
    except RuntimeError:
        return True
    raise AssertionError('Required rejection did not occur')


def fake_native():
    native = types.SimpleNamespace(_CPU_PREPARED_MIRROR_ENABLED=False,
        _CPU_INPUT_LAYOUT_CACHE_ENABLED=False, _CPU_CACHE={}, _GPU_CACHE={},
        _METRICS={'native_forward_calls': 0})
    metrics = {'native_forward_calls': 0, 'CPU_prepared_bytes': 0, 'GPU_current_layer_bytes': 0,
        'CPU_input_layout_bytes': 0, 'CPU_projection_entries': 0, 'GPU_projection_entries': 0,
        'CPU_input_layout_entries': 0}
    def enable():
        native._CPU_INPUT_LAYOUT_CACHE_ENABLED = True
    def clear():
        metrics.update({key: 0 for key in metrics})
    native.enable_native_marlin_cpu_input_layout_cache = enable
    native.clear_native_marlin_caches = clear
    native.clear_native_marlin_gpu_cache = lambda: None
    native.select_native_marlin_base = lambda: None
    native.cache_readout = lambda: dict(metrics)
    def values(device):
        return tuple(types.SimpleNamespace(dtype=dtype, device=types.SimpleNamespace(type=device))
                     for dtype in ('torch.int32', 'torch.bfloat16'))
    native._cpu_input_layout = lambda spec: values('cpu')
    return native, metrics, values


def run():
    began = time.monotonic()
    entry = load(ENTRY, '_sft31_entry_check')
    assert 'torch' not in sys.modules
    plan = json.loads(PLAN.read_text())
    env = {'WORLD_SIZE': '6', 'LOCAL_RANK': '0', 'CUDA_VISIBLE_DEVICES': ','.join(plan['uuids'])}
    with patch.dict(os.environ, env):
        assert entry.preflight() == plan
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': ','.join(plan['uuids'][::-1])}):
            assert rejects(entry.preflight)
    schedule_module = load(entry.PERF / 'varying_input.py', '_sft31_schedule_check')
    fixture = json.loads(entry.INPUTS.read_text())
    schedule = schedule_module.BatchSchedule(fixture)
    assert [schedule.index(i) for i in (0, 1)] == [0, 0]
    assert schedule.hashes[0] == plan['contract']['batch0_sha256']
    assert schedule.totals(1) == {'global_input_tokens': 9581, 'global_target_tokens': 417}
    assert entry.sft_argv('{output}') == plan['sft_argv']
    assert all(flag not in plan['sft_argv'] for flag in ('--export-adapters', '--quality-inputs', '--profile', '--capture-attention'))
    source = entry.SFT.read_text()
    tree = ast.parse(source)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    assert any(isinstance(n.func, ast.Name) and n.func.id == 'export_training_state' for n in calls)
    assert 'gather_adapters=args.export_adapters' in source
    entry_tree = ast.parse(ENTRY.read_text())
    assert any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
        and isinstance(n.func.value, ast.Name) and n.func.value.id == 'worker'
        and n.func.attr == 'main' for n in ast.walk(entry_tree))
    assert 'NATIVE.read_text()' in ENTRY.read_text() and 'exec(compile' in ENTRY.read_text()
    assert not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
        and n.func.attr in ('replace', 'sub') for n in ast.walk(entry_tree))
    observations = []
    for mode in ('cpu', 'gpu'):
        native, metrics, values = fake_native()
        norm = types.SimpleNamespace(clear_native_marlin_gpu_cache=native.clear_native_marlin_gpu_cache)
        selector = types.SimpleNamespace(select_native_marlin_base=native.select_native_marlin_base)
        aliases = {'qat_actor_eager_native_norm_forward_v2': norm, 'qat_bf16_recomputed_policy_v22': selector}
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, aliases), patch.dict(os.environ, env):
            output = Path(directory)
            state = entry.configure(native, mode, output, plan)
            native.enable_native_marlin_cpu_input_layout_cache()
            assert state['selected'] and native._CPU_INPUT_LAYOUT_CACHE_ENABLED
            assert rejects(native.enable_native_marlin_cpu_input_layout_cache)
            expected = dict(metrics)
            assert {k: native.cache_readout()[k] for k in expected} == expected
            if mode == 'gpu':
                # Exercise the callback/return/lifetime seam with fake arrays;
                # the sealed actual handler math already passed the GPU operation gate.
                handler = state['handler']
                with patch.object(type(handler), '__call__', lambda self, spec: values('cuda')):
                    for layer in range(60):
                        native._cpu_input_layout({'layer': layer})
                handler.rows['example'] = ('fake_cpu_q', 'fake_cpu_scales')
                handler.bytes = 32
                handler.layer = 59
                assert native.cache_readout()['input_layout_stage_observation']['rowmajor_cache']['host_rowmajor_bytes'] == 32
                assert native.cache_readout()['CPU_input_layout_bytes'] == 0
            else:
                for layer in range(60):
                    native._cpu_input_layout({'layer': layer})
            assert state['layers'] == set(range(60)) and state['calls'] == 60
            entry.finish(native, state, mode, output)
            completion = json.loads((output / 'gpu-layout-completed-rank0.json').read_text())
            assert completion['full_clear_complete'] and completion['all60_layers_staged']
            if mode == 'gpu':
                assert completion['after_full_clear']['input_layout_stage_observation']['rowmajor_cache']['host_rowmajor_bytes'] == 0
            observations.append({'mode': mode, 'all60_fake_stages': True, 'preserved_native_fields': True,
                'dtype_device_return_gate': True, 'separate_candidate_row_cache': True, 'full_clear': True})
    native, _, _ = fake_native()
    wrong = {'qat_actor_eager_native_norm_forward_v2': types.SimpleNamespace(clear_native_marlin_gpu_cache=lambda: None),
        'qat_bf16_recomputed_policy_v22': types.SimpleNamespace(select_native_marlin_base=native.select_native_marlin_base)}
    with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, wrong), patch.dict(os.environ, env):
        entry.configure(native, 'cpu', Path(directory), plan)
        assert rejects(native.enable_native_marlin_cpu_input_layout_cache)
    queue = load(entry.PERF / 'gpu_queue.py', '_sft31_queue_static_check')
    manifests = {}
    for mode, name in [('cpu', 'control'), ('gpu', 'candidate')]:
        path = RESEARCH / f'sft31-gpu-input-layout-sft-{name}-v1-manifest.json'
        job = queue.validate(json.loads(path.read_text()))
        assert job['layout_mode'] == mode and job['gpus'] == list(range(6))
        assert job['cpu_threads'] == 26 and job['worker_threads'] == 4
        assert job['max_ram_gib'] == 209 and job['timeout_seconds'] == 600
        manifests[str(path)] = entry.sha(path)
    a = json.loads(Path(next(iter(manifests))).read_text())
    b = json.loads(Path(list(manifests)[1]).read_text())
    for key in a:
        if key not in ('label', 'layout_mode', 'command'):
            assert a[key] == b[key], key
    assert a['command'][:-3] == b['command'][:-3]
    assert 'torch' not in sys.modules
    result = {'schema': 'sft31_gpu_input_layout_sft_CPU_proof_v1', 'status': 'PASS_source_admission_callbacks_only',
        'elapsed_seconds': time.monotonic() - began, 'CPU_affinity': sorted(os.sched_getaffinity(0)),
        'source_sha256': {str(ENTRY): entry.sha(ENTRY), str(PLAN): entry.sha(PLAN), str(Path(__file__)): entry.sha(__file__)},
        'manifest_sha256': manifests, 'checks': ['source hashes and checkpoint stat/header pass before Torch import',
            'reversed UUID selection rejected', 'original batch0 reset-prefix schedule and implicit state export preserved',
            'exact original SFT direct main invocation without source substitutions',
            'common original-enable then candidate-install callback plus original selector/GPU-clear aliases',
            'duplicate selection rejected', 'original cache fields retained plus distinct row cache metadata',
            'both dtype/device return and all60 fake layer coverage', 'explicit original/row cache fullclear',
            'incorrect clear alias rejected', 'both manifests pass static queue validation; only arm identity differs'],
        'fake_seam_observations': observations, 'Torch_imports': 0, 'GPU_contexts': 0, 'model_loads': 0,
        'limits': 'Stdlib mock/source proof only, not actual full60 CUDA/math/capacity/quality qualification. Actual layout math uses retained independent operation proof.'}
    target = RESEARCH / 'sft31-gpu-input-layout-sft-cpu-proof-v1.json'
    with target.open('x') as file:
        json.dump(result, file, indent=2)
        file.write('\n')
    print(json.dumps({'status': result['status'], 'elapsed_seconds': result['elapsed_seconds'],
                      'proof': str(target), 'sha256': entry.sha(target)}))


if __name__ == '__main__':
    run()
