"""Exact resident GSPO replay comparison, including gradients and all replicas.

This gate is for execution-only changes. It does not replace the original
native FP64/2% numerical admission or establish held-out training quality.
"""
import argparse
import hashlib
import json
from pathlib import Path

from large_gspo_state_compare import error, source_digest


def read(path):
    return json.loads(Path(path).read_text())


def sources(manifest):
    result = {}
    for path, digest in manifest['source_sha256'].items():
        if not path.endswith('.py'):
            continue
        name = Path(path).name
        # Imported adapter packages legitimately contain distinct files named
        # sitecustomize.py. Preserve their package paths in both retained runs.
        marker = '/grpo_workstation_lab/adapters/'
        if marker in path:
            name = 'adapters/' + path.split(marker, 1)[1]
        if name in result and result[name] != digest:
            raise ValueError('Ambiguous source basename: '+name)
        result[name] = digest
    return result


def source_comparison(control, candidate):
    old, new = map(sources, (control, candidate))
    changed = sorted(name for name in old.keys() & new.keys() if old[name] != new[name])
    missing = sorted(old.keys()-new.keys())
    added = sorted(new.keys()-old.keys())
    protocols = {
        ('large_gspo_saved_tail.py', 'large_sft_tail_checkpoint.py'): 'saved_tail',
        ('large_gspo_qv_reuse.py', 'large_sft_qv_reuse.py'): 'qv_reuse',
        ('large_gspo_group1.py',): 'group1',
    }
    if (missing or any(name != 'large_gspo_prepare.py' for name in changed)
            or tuple(added) not in protocols):
        raise ValueError('Unexpected runtime change in execution-only replay')
    return dict(changed_common=changed, added=added, missing=missing, protocol=protocols[tuple(added)])


def execution_receipts(result, protocol):
    if protocol == 'saved_tail':
        tails = result.get('gspo_saved_tail', [])
        if len(tails) != 2 or any(not t['restored'] or t['saved_tail_entries'] != 15 for t in tails):
            raise ValueError('Two complete responses and30 restored tail graphs required per rank')
    elif protocol == 'qv_reuse':
        reuse = result.get('gspo_qv_reuse', [])
        if len(reuse) != 2 or any(not r['restored'] or not r['hits']
                or r['hits'] != r['captured_tiles'] or r['missed_tiles']
                or r['maximum_bytes'] > 256*2**20 or r['arithmetic_changed'] for r in reuse):
            raise ValueError('Two complete bounded native Q/V reuse receipts required per rank')
    else:
        groups = result.get('gspo_group1', [])
        passes = result.get('resident_passes', [])
        if len(groups) != 2 or any(not r['restored'] or r['group_size'] != 1
                or r['saved_decoder_entries'] != 60 or r['arithmetic_changed'] for r in groups):
            raise ValueError('Two complete60-decoder single-layer receipts required per rank')
        if len(passes) != 2 or any(not r['full60'] or r['groups'] != 60 or r['windows'] != 120 for r in passes):
            raise ValueError('Two complete120-window single-layer passes required per rank')


def compare(control, candidate):
    import torch
    torch.set_num_threads(2)
    control, candidate = Path(control), Path(candidate)
    manifests = [read(path/'job.json') for path in (control, candidate)]
    source_proof = source_comparison(*manifests)
    plans = []
    for job, manifest in zip((control, candidate), manifests):
        for digest in set(manifest['source_sha256'].values()):
            if hashlib.sha256((job/'sources'/digest).read_bytes()).hexdigest() != digest:
                raise ValueError('Retained source bytes changed')
        command = manifest['command']
        plans.append(read(job/'sources'/source_digest(manifest, command[command.index('--plan')+1])))
    for field in ('model_path', 'model_config_sha256', 'checkpoint_stat', 'dataset_sha256',
                  'context_cap', 'lora_rank', 'group_size', 'epsilon_low', 'epsilon_high',
                  'learning_rate', 'beta', 'reward', 'learner_attention', 'reuse_mlp', 'resident_learner'):
        if plans[0][field] != plans[1][field]:
            raise ValueError('Mismatched replay recipe: '+field)
    if not all(p['resident_learner'] and p['replay_groups'] and p['pilot_updates'] == 1 for p in plans):
        raise ValueError('One-update retained resident controls required')
    rows, timings = [], []
    load = lambda path: torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    for rank in range(6):
        old, new = [job/f'worker/consumer/run/rank{rank}' for job in (control, candidate)]
        results = [read(p/'result.json') for p in (old, new)]
        if any(not r['closed'] or not r['passed'] or len(r['steps']) != 1
               or not r['steps'][0]['useful_update'] or r['objective'] != 'GSPO' for r in results):
            raise ValueError('Closed nonzero first GSPO updates required on all six ranks')
        if read(old/'retained-group-0.json') != read(new/'retained-group-0.json'):
            raise ValueError('Complete sampled groups changed')
        step_differences = {key: [r['steps'][0][key] for r in results]
            for key in ('gradient_norm', 'parameter_delta_l2', 'rewards', 'zero_variance_group', 'learning_rate')
            if results[0]['steps'][0][key] != results[1]['steps'][0][key]}
        likelihoods_exact = results[0]['sequence_objective_inputs'] == results[1]['sequence_objective_inputs']
        execution_receipts(results[1], source_proof['protocol'])
        weights = [load(p/'final_adapter_shard.pt') for p in (old, new)]
        gradients = [load(p/'step1-before-clip-gradients.pt') for p in (old, new)]
        states = [load(p/'optimizer.pt') for p in (old, new)]
        names = list(weights[0])
        if len(names) != 220 or any(list(x) != names for x in [weights[1], *gradients]):
            raise ValueError('Exactly220 ordered adapters and raw gradients required')
        if states[0]['param_groups'] != states[1]['param_groups']:
            raise ValueError('Optimizer configuration or parameter order changed')
        ids = states[0]['param_groups'][0]['params']
        if len(ids) != 220 or any(set(s['state']) != set(ids) for s in states):
            raise ValueError('All220 Adam states required')
        for index, name in enumerate(names):
            entries = dict(adapter=(weights[1][name], weights[0][name]),
                           gradient=(gradients[1][name], gradients[0][name]))
            a, b = [s['state'][ids[index]] for s in states]
            if set(a) != {'step', 'exp_avg', 'exp_avg_sq'} or set(b) != set(a):
                raise ValueError('Original Adam state fields required')
            if float(a['step']) != 1 or float(b['step']) != 1:
                raise ValueError('Original first Adam step required')
            entries.update({key: (b[key], a[key]) for key in a})
            metrics = {}
            for key, (actual, expected) in entries.items():
                if actual.shape != expected.shape or actual.dtype != expected.dtype:
                    raise ValueError('Tensor geometry/dtype changed: '+name+'/'+key)
                exact = torch.equal(actual, expected)
                finite = bool(torch.isfinite(actual).all())
                metrics[key] = dict(exact=exact, finite=finite)
                if not exact and finite:
                    metrics[key]['numerical_diagnostic'] = error(torch, actual, expected)
            rows.append(dict(rank=rank, name=name, metrics=metrics,
                             passed=all(m['exact'] and m['finite'] for m in metrics.values())))
        timings.append(dict(rank=rank, likelihoods_exact=likelihoods_exact,
            step_metric_differences=step_differences,
            **{label: sum(e['end']-e['start'] for e in result['events']
            if e['phase'] == 'learner') for label, result in zip(('control_seconds', 'candidate_seconds'), results)}))
    return dict(control=str(control), candidate=str(candidate), passed=all(r['passed'] for r in rows)
        and all(t['likelihoods_exact'] and not t['step_metric_differences'] for t in timings),
        scope='Exact common-input first-update execution comparison on every resident replica',
        source_comparison=source_proof, compared_tensors=len(rows)*5, parameters=rows, learner_times=timings,
        training_quality_qualified=False, whole_cycle_MFU_qualified=False,
        interpretation='Exact equality qualifies execution repeatability only. Differences require numerical diagnosis; they do not alone prove inaccuracy.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.control, args.candidate)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    raise SystemExit(0 if result['passed'] else 1)
