"""Fresh-resume continuity against the actual next update of the live control."""
import argparse
import json
from pathlib import Path

from protocol import sha, write


def verify(control, restored, output):
    import torch
    from safetensors.torch import load_file
    left = json.loads((control / 'result.json').read_text())
    right = json.loads((restored / 'result.json').read_text())
    if not right['passed'] or not right['closed']:
        raise ValueError('Fresh resume did not finish a real optimizer update')
    a = next(row for row in left['generation_events'] if row['step'] == 1)
    b = next(row for row in right['generation_events'] if row['step'] == 1)
    random = {key: a[key] == b[key] for key in
        ('cuda_rng_sha256', 'cpu_rng_sha256', 'numpy_rng_sha256', 'input_ids_sha256')}
    read = lambda path: [json.loads(row) for row in path.read_text().splitlines()]
    original = next(row for row in read(control / 'rollouts.jsonl') if row['step'] == 1)
    replay = next(row for row in read(restored / 'rollouts.jsonl') if row['step'] == 1)
    responses = original['completions'] == replay['completions']
    rewards = original['strategy_reward'] == replay['strategy_reward']
    native = control / 'resume-control-step2.safetensors'
    resumed = restored / 'trainer/checkpoint-2/adapter_model.safetensors'
    x, y = load_file(str(native)), load_file(str(resumed))
    if set(x) != set(y):
        raise ValueError('Resume changed the adapter inventory')
    numerator = denominator = 0.
    unequal = []
    for name in x:
        if not torch.equal(x[name], y[name]):
            unequal.append(name)
        numerator += float((x[name].double()-y[name].double()).square().sum())
        denominator += float(x[name].double().square().sum())
    state = right.get('restored_state', {})
    result = dict(passed=all(random.values()) and responses and rewards and not unequal,
        continuation_state_valid=state.get('exact', False) and all(random.values()) and responses and rewards,
        restored_state=state,
        scope='Implementation resume repeatability; not a gradient accuracy or convergence proof',
        rng_and_inputs_exact=random, sampled_responses_exact=responses, rewards_exact=rewards,
        post_update_adapter_exact=not unequal, adapter_relative_l2=(numerator/max(denominator, 1e-30))**.5,
        unequal_tensors=unequal, original_sha256=sha(native), restored_sha256=sha(resumed))
    write(output, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--restored', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.control, args.restored, args.output)
    raise SystemExit(0 if result['passed'] else 1)
