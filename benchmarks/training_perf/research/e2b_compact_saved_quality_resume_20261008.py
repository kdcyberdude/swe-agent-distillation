"""Default-off saved-adapter native evaluation through a declared SFT source fork.

Only one source seam is inserted before setup synchronization and every training
loop. The original factory, DDP, rank-32 LoRA and native scorer remain executed.
Both final adapter sets are scored consecutively on the fixed combined66 fixture.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[1])]
SEAM = '    torch.cuda.synchronize()\n    setup_energy = energy.interval(setup_start, energy.snapshot())\n'
INSERTION = '''    _saved_evaluation_seam(policy, evaluate_quality, args, torch, dist, rank, world, device, uuids)
    return
'''


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def fork_source(source):
    if source.count(SEAM) != 1:
        raise ValueError('The sole admitted SFT evaluation seam changed')
    return source.replace(SEAM, INSERTION + SEAM, 1)


def tensor_sha(value, torch):
    return hashlib.sha256(value.detach().cpu().contiguous().reshape(-1)
                          .view(torch.uint8).numpy().tobytes()).hexdigest()


def load_saved_adapters(policy, item, torch):
    from safetensors.torch import load_file
    if sha(item['path']) != item['sha256']:
        raise ValueError('Saved final adapter file changed')
    named = {name: p for name, p in policy.named_parameters() if p.requires_grad}
    saved = load_file(item['path'], device='cpu')
    if not named or set(named) != set(saved) or any('lora_' not in name for name in named):
        raise ValueError('Saved adapters must cover exact original trainable names')
    if any(p.grad is not None for p in named.values()):
        raise ValueError('Evaluation-only parameters must have no gradients')
    specifications, digest = [], hashlib.sha256()
    with torch.no_grad():
        for name, p in named.items():
            value = saved[name]
            if value.shape != p.shape or value.dtype != p.dtype or not bool(torch.isfinite(value).all()):
                raise ValueError('Saved adapter shape/dtype/finite contract failed: ' + name)
            expected = tensor_sha(value, torch)
            p.copy_(value)
            actual = tensor_sha(p, torch)
            if actual != expected:
                raise ValueError('Loaded adapter represented bytes differ: ' + name)
            digest.update(value.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
            specifications.append({'name': name, 'shape': list(p.shape), 'dtype': str(p.dtype),
                                   'expected_sha256': expected, 'actual_sha256': actual,
                                   'finite': True, 'copy_bytes_equal': True})
    return {'path': item['path'], 'file_sha256': item['sha256'], 'parameter_count': len(named),
            'exact_trainable_names': True, 'all_shape_dtype_finite_copy_checks': True,
            'adapter_bytes_sha256': digest.hexdigest(), 'parameters': specifications}


def rng_digest(torch, device):
    import random
    digest = hashlib.sha256(pickle.dumps(random.getstate(), protocol=4))
    digest.update(torch.get_rng_state().numpy().tobytes())
    if device.type == 'cuda':
        digest.update(torch.cuda.get_rng_state(device).cpu().numpy().tobytes())
    return digest.hexdigest()


def evaluate_saved(plan, witness, output, policy, evaluate_quality, args, torch, dist,
                   rank, world, device, uuids):
    from research import sft_quality_nll_v1 as scorer
    if (args.model != 'e2b' or args.attention != 'eager' or args.softmax != 'torch'
            or args.checkpoint_cache != 'none' or world != 6):
        raise ValueError('Saved evaluation must use the original native E2B factory/scorer')
    witness.update(rank=rank, world_size=world, GPU_uuid=uuids[rank], completed=False,
                   NCCL_closed=False, optimizer_constructions=0, backward_calls=0,
                   actual_SFT_factory_argv=sys.argv[1:], loaded_adapters={}, evaluations={})
    originals = (torch.autograd.backward, torch.Tensor.backward, torch.optim.Optimizer.__init__)
    original_score = scorer.score_local
    current = None

    def forbidden_backward(*arguments, **keywords):
        witness['backward_calls'] += 1
        raise RuntimeError('Backward is forbidden in saved-adapter evaluation')

    def forbidden_optimizer(*arguments, **keywords):
        witness['optimizer_constructions'] += 1
        raise RuntimeError('Optimizer construction is forbidden in saved-adapter evaluation')

    def observed_score(*arguments, **keywords):
        if keywords.get('optimizer') is not None:
            raise ValueError('Saved-adapter scoring cannot receive an optimizer')
        state_before, rng_before = scorer.state_digest(policy), rng_digest(torch, device)
        records = original_score(*arguments, **keywords)
        state_after, rng_after = scorer.state_digest(policy), rng_digest(torch, device)
        if state_before != state_after or rng_before != rng_after:
            raise ValueError('Native scoring did not preserve adapter/gradient/RNG state')
        witness['evaluations'][current] = {
            'state_before_sha256': state_before, 'state_after_sha256': state_after,
            'rng_before_sha256': rng_before, 'rng_after_sha256': rng_after,
            'state_preserved': True, 'rng_preserved': True, 'optimizer_is_None': True,
            'physical_forward_calls': len(records), 'real_examples': sum(not r['padding'] for r in records),
            'padding_forward_calls': sum(r['padding'] for r in records),
            'target_tokens': sum(r['target_tokens'] for r in records),
            'evaluation_indices': [r['evaluation_index'] for r in records],
            'records_sha256': hashlib.sha256(json.dumps(records, sort_keys=True,
                separators=(',', ':'), allow_nan=False).encode()).hexdigest()}
        return records

    torch.autograd.backward = forbidden_backward
    torch.Tensor.backward = forbidden_backward
    torch.optim.Optimizer.__init__ = forbidden_optimizer
    scorer.score_local = observed_score
    try:
        for current in ('selected_saved', 'compact_saved'):
            witness['loaded_adapters'][current] = load_saved_adapters(policy, plan['saved_adapters'][current], torch)
            evaluate_quality(current, None)
            observed = witness['evaluations'][current]
            if observed['physical_forward_calls'] != 11 or observed['real_examples'] != 11 or observed['padding_forward_calls']:
                raise ValueError('Combined66 must perform eleven actual native forwards per rank')
        dist.barrier()
        torch.cuda.synchronize()
        witness['completed'] = True
    finally:
        scorer.score_local = original_score
        torch.autograd.backward, torch.Tensor.backward, torch.optim.Optimizer.__init__ = originals
        if dist.is_initialized():
            dist.destroy_process_group()
        witness['NCCL_closed'] = not dist.is_initialized()
        output.mkdir(parents=True, exist_ok=True)
        (output / f'saved-adapter-runtime-rank{rank}.json').write_text(
            json.dumps(witness, indent=2, allow_nan=False) + '\n')
    if rank == 0:
        (output / 'evaluation-result.json').write_text(json.dumps({
            'status': 'SAVED_ADAPTER_NATIVE_EVALUATION_COMPLETED', 'labels': ['selected_saved', 'compact_saved'],
            'world_size': world, 'training_updates': 0, 'optimizer_constructions': 0, 'backward_calls': 0,
            'plan_sha256': witness['plan_sha256'], 'executed_source_fork_sha256': witness['executed_source_fork_sha256'],
            'scope': 'New additional-cohort evidence; original44 exact restoration required by offline reader'}, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'GPU_calls': 0, 'models_loaded': 0,
                          'decision': plan['decision']}))
        return
    if not plan['dispatch_admitted']:
        raise ValueError('Evaluation preparation has no GPU dispatch admission')
    if (os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') != plan['uuids']
            or os.environ.get('WORLD_SIZE') != '6' or len(set(plan['uuids'])) != 6):
        raise ValueError('Saved evaluation requires the ordered six leased GPU UUIDs')
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Saved evaluation output must be fresh')
    for path, expected in plan['source_sha256'].items():
        if sha(path) != expected:
            raise ValueError('Pinned evaluation source/input changed: ' + path)
    source = Path(plan['sft_worker']).read_text()
    fork = fork_source(source)
    fork_sha = hashlib.sha256(fork.encode()).hexdigest()
    if fork_sha != plan['executed_source_fork_sha256']:
        raise ValueError('The declared evaluation-only source fork changed')
    witness = {'schema': 'e2b_compact_saved_quality_runtime_v1', 'plan_sha256': sha(args.plan),
               'entry_source_sha256': sha(Path(__file__)), 'original_SFT_source_sha256': sha(plan['sft_worker']),
               'executed_source_fork_sha256': fork_sha, 'training_updates': 0,
               'factory_and_scorer': 'Sealed original SFT through one explicit pre-training source seam',
               'candidate_attention_installed': False, 'quality_inputs_sha256': plan['quality_inputs_sha256']}
    namespace = {'__name__': '_e2b_saved_quality_source_fork', '__file__': plan['sft_worker'],
                 '_saved_evaluation_seam': lambda *values: evaluate_saved(plan, witness, args.output, *values)}
    exec(compile(fork, plan['sft_worker'] + ':saved_evaluation_fork', 'exec'), namespace)
    sys.argv = [plan['sft_worker'], *[str(args.output) if item == '{output}' else item
                                    for item in plan['sft_arguments']]]
    namespace['main']()


if __name__ == '__main__':
    main()
