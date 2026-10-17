"""Exact retained-rollout and final training-state check for launch-only changes."""
import argparse
import json
from pathlib import Path


def differences(torch, left, right, path='root'):
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        return [] if left.dtype == right.dtype and torch.equal(left, right) else [path]
    if type(left) is not type(right):
        return [path + ':type']
    if isinstance(left, dict):
        if left.keys() != right.keys():
            return [path + ':keys']
        return [p for key in left for p in differences(torch, left[key], right[key], f'{path}.{key}')]
    if isinstance(left, (tuple, list)):
        if len(left) != len(right):
            return [path + ':length']
        return [p for i, (a, b) in enumerate(zip(left, right, strict=True))
                for p in differences(torch, a, b, f'{path}[{i}]')]
    return [] if left == right else [path]


def compare(control, candidate):
    import torch
    from safetensors.torch import load_file
    jobs = [Path(control), Path(candidate)]
    records = []
    for job in jobs:
        receipt = json.loads((job / 'receipt.json').read_text())
        controller = json.loads((job / 'worker/controller.json').read_text())
        if receipt['exit_code'] != 0 or not controller['passed'] or not controller['closed']:
            raise ValueError('Both jobs must have successful closed receipts')
        ranks = [json.loads((job / f'worker/consumer/run/rank{i}/result.json').read_text()) for i in range(6)]
        if any(not r['passed'] or not r['closed'] or r['objective'] != 'GSPO' for r in ranks):
            raise ValueError('Both jobs require six successful actual GSPO ranks')
        records.append(ranks)
    failures, checked_groups = [], 0
    for rank in range(6):
        a, b = (ranks[rank] for ranks in records)
        for key in ('effective_config', 'original_group_assignment', 'rollout_seed', 'active_lora_parameters'):
            # Output directories differ by design; every effective training argument remains checked.
            first, second = a[key], b[key]
            if key == 'effective_config':
                first = {k: v for k, v in first.items() if k not in ('output_dir', 'logging_dir', 'run_name')}
                second = {k: v for k, v in second.items() if k not in ('output_dir', 'logging_dir', 'run_name')}
            failures += differences(torch, first, second, f'rank{rank}.{key}')
        if len(a['steps']) != len(b['steps']):
            raise ValueError('Compare the same number of optimizer updates')
        for step in range(len(a['steps'])):
            paths = [job / f'worker/consumer/run/rank{rank}/behavior-group-{step}.pt' for job in jobs]
            states = [torch.load(p, map_location='cpu', weights_only=True) for p in paths]
            failures += differences(torch, *states, f'rank{rank}.behavior{step}')
            checked_groups += 1
        failures += differences(torch, a['reward_groups'], b['reward_groups'], f'rank{rank}.rewards')
    adapter_paths = [job / 'worker/consumer/run/rank0/final-adapter/adapter_model.safetensors' for job in jobs]
    failures += differences(torch, *(load_file(str(p)) for p in adapter_paths), 'final_adapter')
    optimizer_paths = [job / 'worker/consumer/run/rank0/optimizer-rng.pt' for job in jobs]
    failures += differences(torch, *(torch.load(p, map_location='cpu', weights_only=True)
                                    for p in optimizer_paths), 'optimizer_scheduler_rng')
    return dict(control=str(control), candidate=str(candidate), passed=not failures,
        tolerance='Exact represented tensors and scalar state, declared before candidate evaluation',
        checked_behavior_groups=checked_groups, differences=failures,
        scope='Matched sampled tokens/densities, rewards, final adapters, optimizer, schedule and RNG; bounded launch-change equivalence',
        sustained_mfu_qualified=False, heldout_quality_evaluation=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(compare(args.control, args.candidate), indent=2) + '\n')
