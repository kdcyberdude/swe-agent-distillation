"""Isolated, default-off gate/up reuse entry for one existing 31B SFT update."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[3]
PERF = ROOT / 'benchmarks/training_perf'
ADAPTERS = ROOT / 'grpo_workstation_lab/adapters'
NATIVE = ADAPTERS / 'qat_actor_native_marlin_linear_v4.py'
DRAFT = Path(__file__).with_name('sft31-gate-up-output-reuse-v1.draft.py')
SFT = PERF / 'sft.py'
INPUTS = ROOT / 'benchmarks/results/training_perf/inputs/sft_31b.json'
PINS = {NATIVE: '0c8dd417974f434467fdd6ef72d4b881bc07c7757a3fe17b2854aa47d05506e8',
        DRAFT: 'be0f88826884ea4174c4bb07be11cf33f05d15f04949ef8f7a310dacfeaee1f7',
        SFT: 'cf3e42bef594938fd104645cf31c4993a28a2aea435dcdf9073bbbf36ea53746',
        INPUTS: 'bbb2cbdba1263f1f64b5172f62d17a607340a3ba435914b7ad814026b2b54702'}
NAME = 'qat_actor_native_marlin_linear_v4'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def install(mode, output):
    """Install before factory imports, preserving aliases to the cell-aware clear."""
    if mode not in ('none', 'gate_up') or NAME in sys.modules:
        raise RuntimeError('Fresh canonical native module and declared reuse mode required')
    for path, expected in PINS.items():
        if sha(path) != expected:
            raise RuntimeError('Sealed source/input changed: ' + str(path))
    sys.path[:0] = [str(PERF), str(ADAPTERS)]
    native = types.ModuleType(NAME)
    # Preserve the original ROOT/checkpoint resolution in the unchanged draft.
    native.__file__ = str(NATIVE)
    sys.modules[NAME] = native
    exec(compile(DRAFT.read_text(), str(DRAFT), 'exec'), native.__dict__)
    original_enable = native.enable_native_marlin_cpu_input_layout_cache
    selected = []

    def enable_host_layout_and_select_reuse():
        original_enable()
        if mode == 'gate_up':
            native.enable_native_marlin_gate_up_output_reuse()
        norm = sys.modules['qat_actor_eager_native_norm_forward_v2']
        selector = sys.modules['qat_bf16_recomputed_policy_v22']
        if (norm.clear_native_marlin_gpu_cache is not native.clear_native_marlin_gpu_cache
                or selector.select_native_marlin_base is not native.select_native_marlin_base
                or selected):
            raise RuntimeError('Factory/norm aliases or single admission differ')
        selected.append(True)
        output.mkdir(parents=True, exist_ok=True)
        metadata = {'mode': mode, 'rank': int(os.environ.get('LOCAL_RANK', 0)),
            'canonical_native': NAME, 'logical_native_path': str(NATIVE),
            'executed_native_draft': str(DRAFT), 'executed_native_sha256': sha(DRAFT),
            'entry_sha256': sha(__file__), 'SFT_sha256': sha(SFT),
            'source_sha256': {str(p): v for p, v in PINS.items()},
            'norm_clear_alias_exact': True, 'factory_selector_alias_exact': True,
            'selected_before_native_use': native.cache_readout()['native_forward_calls'] == 0,
            'cache_at_admission': native.cache_readout(),
            'scope': 'One warmup plus one fixed reset-update; original SFT main unchanged; no held-out quality or trajectory.'}
        with (output / f'gate-up-entry-rank{metadata["rank"]}.json').open('x') as f:
            json.dump(metadata, f, indent=2); f.write('\n')

    native.enable_native_marlin_cpu_input_layout_cache = enable_host_layout_and_select_reuse
    return native, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reuse', choices=['none', 'gate_up'], default='none')
    parser.add_argument('--inputs', type=Path, default=INPUTS)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.inputs.resolve() != INPUTS or int(os.environ.get('WORLD_SIZE', 0)) != 6:
        raise RuntimeError('This sealed short screen requires the fixed fixture and six fresh torchrun ranks')
    native, selected = install(args.reuse, args.output)
    sys.argv = [str(SFT), '--model', '31b', '--inputs', str(INPUTS), '--output', str(args.output),
        '--attention', 'eager', '--softmax', 'torch', '--activation-storage', 'cpu',
        '--assignment', 'original', '--checkpoint-cache', 'none', '--repeats', '1',
        '--native-prepared-cache', 'gpu_only', '--native-host-input-cache', 'layer']
    worker = importlib.import_module('sft')
    if Path(worker.__file__).resolve() != SFT:
        raise RuntimeError('Unexpected SFT entry module')
    worker.main()
    import torch.distributed as dist
    if selected != [True] or dist.is_initialized():
        raise RuntimeError('Missing single admission or NCCL group was not destroyed')
    rank = int(os.environ['LOCAL_RANK'])
    if rank == 0:
        result_path = args.output / 'result.json'
        original_result = result_path.read_text()
        with (args.output / 'result.sft-original.json').open('x') as f:
            f.write(original_result)
        result = json.loads(original_result)
        result['gate_up_output_reuse'] = {'mode': args.reuse, 'entry_sha256': sha(__file__),
            'native_draft_sha256': sha(DRAFT), 'norm_clear_alias_exact': True,
            'scope': 'Short cache-ownership screen; training quality unmeasured'}
        if args.reuse == 'gate_up':
            for report in result['per_rank']:
                arithmetic = report['arithmetic']
                keys = ['observed_matrix_flops_by_phase', 'observed_native_group_gemm_calls',
                        'executed_covered_matrix_flops']
                arithmetic['pre_reuse_requested_work_diagnostic'] = {k: arithmetic[k] for k in keys}
                for key in keys:
                    arithmetic[key] = None
                arithmetic['assumptions'].append('Native observer counts requests before output-cache lookup; candidate executed work is unmeasured. Requested useful-work estimate is retained.')
        result_path.write_text(json.dumps(result, indent=2) + '\n')
    with (args.output / f'gate-up-completed-rank{rank}.json').open('x') as f:
        json.dump({'rank': rank, 'mode': args.reuse, 'NCCL_destroyed': True,
            'entry_sha256': sha(__file__), 'final_cache': native.cache_readout()}, f, indent=2)
        f.write('\n')


if __name__ == '__main__':
    main()
