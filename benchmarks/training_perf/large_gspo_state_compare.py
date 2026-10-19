"""Matched first-update adapter/Adam comparison; not a training-quality gate."""
import argparse
import hashlib
import json
from pathlib import Path


def source_digest(manifest, path):
    wanted = Path(path).resolve()
    matches = [digest for name, digest in manifest['source_sha256'].items() if Path(name).resolve() == wanted]
    if len(matches) != 1:
        raise ValueError('Exactly one retained source identity required: '+str(path))
    return matches[0]


def error(torch, actual, expected):
    actual, expected = actual.double(), expected.double()
    difference = actual - expected
    norm = float(expected.norm())
    relative = float(difference.norm()) / max(norm, 1e-30)
    finite = bool(torch.isfinite(actual).all() and torch.isfinite(expected).all())
    exact = bool(torch.equal(actual, expected))
    return dict(relative_l2=relative, maximum_absolute=float(difference.abs().max()),
        reference_norm=norm, exact=exact,
        relative_l2_limit=.02, passed=finite and (relative <= .02 if norm else exact))


def assemble(torch, shards, shape):
    if any(tuple(t.shape[1:]) != tuple(shape[1:]) for t in shards):
        raise ValueError('Original FSDP dimension-zero shards required')
    value = torch.cat(shards, dim=0)
    if tuple(value.shape) != tuple(shape):
        raise ValueError('FSDP shards must exactly cover the candidate tensor')
    return value


def compare(control, candidate):
    import torch
    torch.set_num_threads(2)
    control, candidate = Path(control), Path(candidate)
    plans, manifests = [], []
    for job in (control, candidate):
        manifest = json.loads((job/'job.json').read_text())
        manifests.append(manifest)
        command = manifest['command']
        path = command[command.index('--plan')+1]
        digest = source_digest(manifest, path)
        data = (job/'sources'/digest).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError('Retained plan snapshot changed')
        plans.append(json.loads(data))
    for field in ('model_path', 'model_config_sha256', 'checkpoint_stat', 'dataset_sha256',
                  'context_cap', 'lora_rank', 'group_size', 'epsilon_low', 'epsilon_high', 'learning_rate', 'beta', 'reward'):
        if plans[0][field] != plans[1][field]:
            raise ValueError('Matched initial recipe required: '+field)
    rank_paths = lambda job: [job / f'worker/consumer/run/rank{i}' for i in range(6)]
    old, new = rank_paths(control), rank_paths(candidate)
    results = [[json.loads((p/'result.json').read_text()) for p in paths] for paths in (old, new)]
    for ranks in results:
        if any(not r['closed'] or not r['passed'] or len(r['steps']) != 1 or not r['steps'][0]['useful_update']
                or r['objective'] != 'GSPO' for r in ranks):
            raise ValueError('Closed matched first nonzero GSPO updates required')
    for a, b in zip(old, new, strict=True):
        if json.loads((a/'retained-group-0.json').read_text()) != json.loads((b/'retained-group-0.json').read_text()):
            raise ValueError('Complete sampled groups, behavior probabilities and rewards must match')
    load = lambda p: torch.load(p, map_location='cpu', weights_only=True)
    native_weights = [load(p/'final_adapter_shard.pt') for p in old]
    candidate_weights = load(new[0]/'final_adapter_shard.pt')
    names = list(candidate_weights)
    if len(names) != 220 or any(list(w) != names for w in native_weights):
        raise ValueError('Exact ordered220 adapter names required')
    native_adam = [load(p/'optimizer.pt') for p in old]
    candidate_adam = load(new[0]/'optimizer.pt')
    group = candidate_adam['param_groups']
    if len(group) != 1 or len(group[0]['params']) != 220:
        raise ValueError('Original single AdamW parameter group required')
    contract = {k: v for k, v in group[0].items() if k != 'params'}
    if any({k: v for k, v in a['param_groups'][0].items() if k != 'params'} != contract for a in native_adam):
        raise ValueError('AdamW hyperparameters changed')
    rows = []
    for index, name in enumerate(names):
        target = candidate_weights[name]
        reference = assemble(torch, [w[name] for w in native_weights], target.shape)
        row = dict(name=name, adapter=error(torch, target, reference), adam={})
        key = group[0]['params'][index]
        state = candidate_adam['state'][key]
        old_states = [a['state'][a['param_groups'][0]['params'][index]] for a in native_adam]
        if any(float(s['step']) != float(state['step']) or float(s['step']) != 1 for s in old_states):
            raise ValueError('Matched first Adam step required')
        for field in ('exp_avg', 'exp_avg_sq'):
            reference = assemble(torch, [s[field] for s in old_states], state[field].shape)
            row['adam'][field] = error(torch, state[field], reference)
        rows.append(row)
    repeatability = []
    for rank, path in enumerate(new[1:], 1):
        weights = load(path/'final_adapter_shard.pt')
        repeatability.append(dict(rank=rank, adapters_exact=all(torch.equal(weights[n], candidate_weights[n]) for n in names)))
    return dict(control=str(control), candidate=str(candidate), scope='Matched first-update adapter and Adam moments',
        model_config_sha256=plans[0]['model_config_sha256'], checkpoint_stat=plans[0]['checkpoint_stat'],
        candidate_configuration={k: plans[1][k] for k in ('learner_attention', 'resident_learner', 'reuse_mlp')},
        candidate_source_sha256={Path(path).name: digest for path, digest in plans[1]['sources'].items()
            if Path(path).name != 'large_gspo_prepare.py'},
        candidate_dependency_sha256={path: digest for path, digest in manifests[1]['source_sha256'].items()
            if path.endswith('.py') and ('/grpo_workstation_lab/adapters/' in path
                or '/benchmarks/training_perf/research/' in path
                or '/benchmarks/training_perf/large_sft_' in path or path.endswith('/benchmarks/resum_training.py'))},
        tolerance='Predeclared2% relative-L2 per tensor; zeros must remain zero',
        passed=all(row['adapter']['passed'] and all(r['passed'] for r in row['adam'].values()) for row in rows),
        parameters=rows, replicated_adapter_repeatability=repeatability,
        training_quality_qualified=False, whole_cycle_MFU_qualified=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', required=True, type=Path)
    parser.add_argument('--candidate', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(compare(args.control, args.candidate), indent=2, allow_nan=False)+'\n')
