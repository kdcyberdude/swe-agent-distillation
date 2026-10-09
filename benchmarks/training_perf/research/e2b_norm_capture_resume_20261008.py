"""Default-off actual RMSNorm operands from the selected E2B SFT path.

Only four module outputs acquire passive gradient observers on rank2/update1.
Original arithmetic, dense backward, optimizer and checkpoint policy are kept.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import types

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from e2b_compact_sft_resume_20261008 import load, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'Torch_imports': 0,
                          'GPU_calls': 0, 'automatic_promotion': False}))
        return
    if not plan['dispatch_admitted']:
        raise ValueError('The capture needs root admission')
    for path, digest in plan['source_sha256'].items():
        if sha(path) != digest:
            raise ValueError('Capture source changed: ' + path)
    if (os.environ.get('WORLD_SIZE') != '6'
            or os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') != plan['uuids']):
        raise ValueError('The six ordered training UUIDs must be leased')
    import torch
    from safetensors.torch import save_file
    from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
    rank = int(os.environ['LOCAL_RANK'])
    original_forward = Gemma4RMSNorm.forward
    selected, tensors, records, enabled = {}, {}, {}, False

    def begin(policy, repetition, worker_args):
        nonlocal enabled
        enabled = rank == 2 and repetition == 1
        if enabled:
            selected.update({id(module): name for name, module in policy.named_modules()
                             if name in plan['modules']})
            if len(selected) != len(plan['modules']):
                raise ValueError('All four original module names must be present')

    def observed(module, value):
        output = original_forward(module, value)
        name = selected.get(id(module))
        if not enabled or name is None or name in records:
            return output
        if (value.dtype != torch.bfloat16 or not output.requires_grad
                or (module.with_scale and module.weight.requires_grad)):
            raise ValueError('Only BF16 inputs with frozen norm weights are admitted')
        record = {'shape': list(value.shape), 'stride': list(value.stride()),
                  'dtype': str(value.dtype), 'device': str(value.device),
                  'eps': module.eps, 'with_scale': module.with_scale,
                  'weight_requires_grad': False, 'incoming_observations': 0}
        records[name] = record
        tensors[name + '.X'] = value.detach().cpu().contiguous()
        tensors[name + '.Y'] = output.detach().cpu().contiguous()
        if module.with_scale:
            tensors[name + '.W'] = module.weight.detach().cpu().contiguous()

        def incoming(gradient):
            record['incoming_observations'] += 1
            if record['incoming_observations'] != 1 or gradient.dtype != torch.bfloat16:
                raise ValueError('Each original norm output needs one BF16 incoming gradient')
            record['incoming_stride'] = list(gradient.stride())
            tensors[name + '.gY'] = gradient.detach().cpu().contiguous()
            # Returning None preserves the original gradient object and values.

        output.register_hook(incoming)
        return output

    pointer = load(plan['pointer_wrapper'], '_e2b_norm_capture_pointer')
    original_load = pointer.load
    original_source = Path(plan['sft_worker']).read_text()
    patch = plan['observer_patch']
    if original_source.count(patch['old']) != 1:
        raise ValueError('The observer seam must occur exactly once')
    fork = original_source.replace(patch['old'], patch['new'], 1)
    if hashlib.sha256(fork.encode()).hexdigest() != plan['executed_source_fork_sha256']:
        raise ValueError('The explicit source fork differs')

    def fork_load(path, name):
        if str(path) != plan['sft_worker']:
            return original_load(path, name)
        module = types.ModuleType(name)
        module.__file__ = plan['sft_worker']
        module.__dict__['_e2b_norm_capture_begin'] = begin
        sys.modules[name] = module
        exec(compile(fork, plan['sft_worker'], 'exec'), module.__dict__)
        return module

    pointer.load = fork_load
    Gemma4RMSNorm.forward = observed
    sys.argv = [plan['pointer_wrapper'], '--plan', str(args.plan), '--output',
                str(args.output), '--arm', 'pointer', '--run']
    completed = False
    try:
        pointer.main()
        if rank == 2:
            if set(records) != set(plan['modules']) or any(
                    record['incoming_observations'] != 1 for record in records.values()):
                raise ValueError('Incomplete actual forward/incoming-gradient capture')
            if not all(bool(torch.isfinite(value).all()) for value in tensors.values()):
                raise ValueError('Nonfinite retained norm fixture')
            save_file(tensors, str(args.output / 'rank2.norm-cases.safetensors'))
        completed = True
    finally:
        Gemma4RMSNorm.forward = original_forward
        pointer.load = original_load
        args.output.mkdir(parents=True, exist_ok=True)
        witness = {'schema': 'e2b_actual_norm_capture_runtime_v1', 'rank': rank,
                   'completed': completed, 'plan_sha256': sha(args.plan),
                   'entry_source_sha256': sha(__file__),
                   'executed_source_fork_sha256': plan['executed_source_fork_sha256'],
                   'original_forward_method_restored': Gemma4RMSNorm.forward is original_forward,
                   'observer_gradient_replacements': 0, 'modules': records,
                   'automatic_promotion': False, 'diagnostic_only': True}
        if rank == 2 and completed:
            fixture = args.output / 'rank2.norm-cases.safetensors'
            witness['fixture'] = {'path': str(fixture), 'sha256': sha(fixture)}
        (args.output / f'norm-capture-runtime-rank{rank}.json').write_text(
            json.dumps(witness, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
