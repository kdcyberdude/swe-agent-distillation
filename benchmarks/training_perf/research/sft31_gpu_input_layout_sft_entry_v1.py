"""Isolated original-native control / CUDA input-layout SFT prefix screen.

The original SFT main, factory, math, schedule and exports execute unchanged.
Only the candidate's input-layout staging seam is selected before native use.
"""
import argparse
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[3]
PERF = ROOT / 'benchmarks/training_perf'
ADAPTERS = ROOT / 'grpo_workstation_lab/adapters'
NATIVE = ADAPTERS / 'qat_actor_native_marlin_linear_v4.py'
LAYOUT = Path(__file__).with_name('sft31_gpu_input_layout_v1.py')
PLAN = Path(__file__).with_name('sft31-gpu-input-layout-sft-v1-plan.json')
SFT = PERF / 'sft.py'
INPUTS = Path(__file__).parent / 'sft-quality-preparation-v1/sft_31b_short_varying_quality_v1.json'
NAME = 'qat_actor_native_marlin_linear_v4'
PINS = {NATIVE: '0c8dd417974f434467fdd6ef72d4b881bc07c7757a3fe17b2854aa47d05506e8',
        LAYOUT: 'e60cd159bce3ef3f70ce7f59d1067009eac2522c0e9e8c23432a1b3bfabc1876',
        SFT: 'cf3e42bef594938fd104645cf31c4993a28a2aea435dcdf9073bbbf36ea53746',
        INPUTS: '0c72e3f0ea50e61c16c287a0b56c7e040c8c24eca0844ebed61496d8c2747fa8'}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with Path(path).open('x') as file:
        json.dump(value, file, indent=2)
        file.write('\n')


def sft_argv(output):
    return [str(SFT), '--model', '31b', '--inputs', str(INPUTS), '--output', str(output),
        '--attention', 'eager', '--softmax', 'torch', '--activation-storage', 'cpu',
        '--assignment', 'original', '--checkpoint-cache', 'none', '--repeats', '1',
        '--native-prepared-cache', 'gpu_only', '--native-host-input-cache', 'layer', '--trajectory']


def preflight():
    """Read small source/fixture files and checkpoint stat/header, before Torch."""
    plan = json.loads(PLAN.read_text())
    require(plan['schema'] == 'sft31_gpu_input_layout_sft_plan_v1', 'Unexpected sealed plan')
    sources = plan['source_sha256']
    for path, expected in {**sources, **{str(p): v for p, v in PINS.items()}}.items():
        require(sha(path) == expected, 'Sealed source/input changed: ' + path)
    require(sources[str(Path(__file__).resolve())] == sha(__file__), 'Entry source not admitted')
    require(int(os.environ.get('WORLD_SIZE', 0)) == 6
        and int(os.environ.get('LOCAL_RANK', -1)) in range(6)
        and os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') == plan['uuids'],
        'Six original ordered UUID ranks0–5 are required; GPU6 is excluded')
    require(plan['sft_argv'] == sft_argv('{output}'), 'Original fixed prefix argv changed')
    identity = plan['checkpoint_identity']
    path = Path(identity['path'])
    stat = path.stat()
    require([stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns] == identity['stat'],
        'Immutable checkpoint stat changed')
    with path.open('rb') as file:
        size = int.from_bytes(file.read(8), 'little')
        require(0 < size <= 16 * 1024 * 1024, 'Bounded checkpoint header required')
        require(hashlib.sha256(file.read(size)).hexdigest() == identity['header_sha256'],
            'Immutable checkpoint header changed')
    proof = json.loads(Path(plan['operation_readout']).read_text())
    require(proof['status'] == 'actual_operation_bytes_resources_timing_verified'
        and proof['queue_exit_code'] == 0 and not proof['early_stopped_not_faster'],
        'Successful retained operation gate is required')
    return plan


def configure(native, mode, output, provenance):
    """The common callback executes at SFT's existing host-cache selection."""
    require(mode in ('cpu', 'gpu'), 'Declared input-layout arm required')
    original_enable, original_readout = (native.enable_native_marlin_cpu_input_layout_cache,
                                        native.cache_readout)
    state = {'selected': False, 'calls': 0, 'layers': set(), 'last_types': None, 'handler': None}

    def readout():
        result = original_readout()
        result['input_layout_stage_observation'] = {'mode': mode,
            'origin': 'original_CPU_transposed_layout' if mode == 'cpu' else 'checkpoint_CPU_rowmajor_to_CUDA_layout',
            'staging_calls': state['calls'], 'staged_layers': sorted(state['layers']),
            'last_returned_types': state['last_types'],
            'rowmajor_cache': state['handler'].readout() if state['handler'] else None,
            'bytes_scope': 'Logical checkpoint/staging bytes; not PCIe wire bytes'}
        return result

    def enable_and_select_layout():
        require(not state['selected'], 'Select exactly once before native use')
        original_enable()
        if mode == 'gpu':
            spec = importlib.util.spec_from_file_location('_sft31_gpu_layout', LAYOUT)
            helper = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(helper)
            state['handler'] = helper.install(native)
        original_layout = native._cpu_input_layout

        def stage(spec):
            result = original_layout(spec)
            types_seen = [[str(t.dtype), t.device.type] for t in result]
            expected_device = 'cpu' if mode == 'cpu' else 'cuda'
            require(types_seen == [['torch.int32', expected_device], ['torch.bfloat16', expected_device]],
                'Original packed/scales dtype or selected layout device changed')
            state['calls'] += 1
            state['layers'].add(spec['layer'])
            state['last_types'] = types_seen
            return result

        native._cpu_input_layout = stage
        norm = sys.modules['qat_actor_eager_native_norm_forward_v2']
        selector = sys.modules['qat_bf16_recomputed_policy_v22']
        require(norm.clear_native_marlin_gpu_cache is native.clear_native_marlin_gpu_cache
            and selector.select_native_marlin_base is native.select_native_marlin_base,
            'Original factory/norm aliases changed')
        require(original_readout()['native_forward_calls'] == 0, 'Select before native use')
        state['selected'] = True
        output.mkdir(parents=True, exist_ok=True)
        write(output / ('gpu-layout-entry-rank' + os.environ['LOCAL_RANK'] + '.json'),
            {'schema': 'sft31_gpu_input_layout_sft_admission_v1', 'rank': int(os.environ['LOCAL_RANK']),
             'mode': mode, 'canonical_native': NAME, 'executed_native_path': str(NATIVE),
             'entry_sha256': sha(__file__), 'plan_sha256': sha(PLAN),
             'source_sha256': provenance['source_sha256'], 'factory_selector_alias_exact': True,
             'norm_GPU_clear_alias_exact': True, 'selected_before_native_use': True,
             'cache_at_admission': readout(), 'scope': provenance['measurement_scope']})

    native.cache_readout = readout
    native.enable_native_marlin_cpu_input_layout_cache = enable_and_select_layout
    return state


def finish(native, state, mode, output):
    require(state['selected'] and state['layers'] == set(range(60)), 'All60 layers must stage in the original model')
    before = native.cache_readout()
    native.clear_native_marlin_caches()
    after = native.cache_readout()
    require(after['CPU_prepared_bytes'] == after['GPU_current_layer_bytes']
        == after['CPU_input_layout_bytes'] == 0 and after['CPU_projection_entries']
        == after['GPU_projection_entries'] == after['CPU_input_layout_entries'] == 0,
        'Explicit full clear did not release original caches')
    if state['handler']:
        rows = state['handler'].readout()
        require(rows['host_rowmajor_bytes'] == rows['host_stem_entries'] == 0
            and rows['current_layer'] is None and not rows['cache_contains_CUDA_tensors'],
            'Explicit full clear did not release immutable host row cache')
    write(output / ('gpu-layout-completed-rank' + os.environ['LOCAL_RANK'] + '.json'),
        {'schema': 'sft31_gpu_input_layout_sft_completion_v1', 'rank': int(os.environ['LOCAL_RANK']),
         'mode': mode, 'entry_sha256': sha(__file__), 'NCCL_destroyed': True,
         'all60_layers_staged': True, 'last_returned_types': state['last_types'],
         'before_full_clear': before, 'after_full_clear': after, 'full_clear_complete': True,
         'scope': 'Post original SFT publication/state exports; outside measured training time/energy'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--layout', choices=['cpu', 'gpu'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = preflight()
    require(NAME not in sys.modules and 'sft' not in sys.modules, 'Fresh original native/SFT modules required')
    sys.path[:0] = [str(PERF), str(ADAPTERS)]
    native = types.ModuleType(NAME)
    native.__file__ = str(NATIVE)
    sys.modules[NAME] = native
    exec(compile(NATIVE.read_text(), str(NATIVE), 'exec'), native.__dict__)
    state = configure(native, args.layout, args.output, plan)
    sys.argv = sft_argv(args.output)
    worker = importlib.import_module('sft')
    require(Path(worker.__file__).resolve() == SFT, 'Unexpected original SFT module')
    worker.main()
    import torch.distributed as dist
    require(not dist.is_initialized(), 'Original SFT NCCL group must be destroyed')
    finish(native, state, args.layout, args.output)


if __name__ == '__main__':
    main()
