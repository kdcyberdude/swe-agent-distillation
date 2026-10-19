"""Paired checkpoint quality, bootstrapped by generation seed rather than puzzles."""
import argparse
import json
from pathlib import Path

from protocol import EVAL_SEEDS, QUALITY_MARGIN, write

REWARD_MARGIN = 1.5  # .05 of the original30-point solve bonus; declared before candidate results.
REWARD_RANGE = (-22., 32.)  # Invalid function-2 plus import penalty-20; valid solve1+1+30.


def board_seeds(value):
    return tuple(value.get('evaluation_board_seeds', EVAL_SEEDS))


def load_blocks(paths):
    combined = None
    for path in paths:
        value = json.loads(path.read_text())
        if not value['passed'] or not value['closed']:
            raise ValueError('Failed/open evaluation block: ' + str(path))
        if combined is None:
            combined = value
            combined['evaluation_sources'] = [str(path)]
        else:
            if board_seeds(combined) != board_seeds(value):
                raise ValueError('Evaluation blocks use different held-out boards')
            for field in ('arm', 'model_sha256', 'initial_adapter_sha256', 'prompt_token_ids',
                    'generation_configuration', 'evaluation_checkpoint_sha256', 'training_updates', 'evaluation_batch_groups'):
                if combined[field] != value[field]:
                    raise ValueError('Evaluation block contract differs: ' + field)
            combined['evaluation_samples'].extend(value['evaluation_samples'])
            combined['evaluation_sources'].append(str(path))
    return combined


def compare(control, candidate):
    import numpy as np
    if not all(value['passed'] and value['closed'] for value in (control, candidate)):
        raise ValueError('Failed/open evaluation cannot qualify quality')
    if board_seeds(control) != board_seeds(candidate):
        raise ValueError('Fresh evaluation uses different held-out boards')
    for field in ('model_sha256', 'initial_adapter_sha256', 'prompt_token_ids', 'generation_configuration', 'evaluation_batch_groups'):
        if control[field] != candidate[field]:
            raise ValueError('Fresh evaluation contract differs: ' + field)
    if any(value['training_updates'] != 0 for value in (control, candidate)):
        raise ValueError('Fresh evaluation must not perform learner updates')
    left = {(row['seed'], row['sample']): row for row in control['evaluation_samples']}
    right = {(row['seed'], row['sample']): row for row in candidate['evaluation_samples']}
    if len(left) != len(control['evaluation_samples']) or len(right) != len(candidate['evaluation_samples']):
        raise ValueError('Duplicate strategy sampling seeds')
    if set(left) != set(right) or len(left) < 128:
        raise ValueError('At least128 matched fresh strategy samples required')
    seeds = sorted({seed for seed, _ in left})
    differences = []
    for seed in seeds:
        keys = [key for key in left if key[0] == seed]
        differences.append([sum((right[key]['heldout']['success_rate']-left[key]['heldout']['success_rate'])
            for key in keys)/len(keys), sum(right[key]['heldout_reward']-left[key]['heldout_reward']
            for key in keys)/len(keys)])
    delta = np.asarray(differences)
    random = np.random.default_rng(3407)
    resampled = delta[random.integers(len(seeds), size=(10000, len(seeds)))].mean(axis=1)
    result = dict(scope='One paired training seed3407; uncertainty conditional on these checkpoint policies and fixed64-board cohort',
        paired_strategy_samples=len(left), bootstrap_units='G2 generation seeds; never treat64 puzzles as independent samples',
        heldout_reward_range=list(REWARD_RANGE),
        evaluation_board_seeds=list(board_seeds(control)),
        fields={}, pilot_noninferior=True)
    for index, (field, margin) in enumerate((('heldout_success_rate', QUALITY_MARGIN), ('heldout_reward', REWARD_MARGIN))):
        interval = np.quantile(resampled[:, index], [.025, .975]).tolist()
        if bool(np.all(delta[:, index] == delta[0, index])):
            # An empirical bootstrap of identical differences has zero width.
            # For any atom with mass<=q, P(all n observations equal that atom)
            # summed over such atoms is <=q**(n-1). Thus this bound covers an
            # observed constant selected after sampling, with G2 seeds as n.
            unseen = 1-.025**(1/(len(seeds)-1))
            center = float(delta[0, index])
            bound = 1. if index == 0 else REWARD_RANGE[1]-REWARD_RANGE[0]
            interval = [min(interval[0], center-(bound+center)*unseen),
                max(interval[1], center+(bound-center)*unseen)]
        passed = interval[0] >= -margin
        value = lambda row: row['heldout']['success_rate'] if index == 0 else row['heldout_reward']
        result['fields'][field] = dict(candidate_minus_control=float(delta[:, index].mean()),
            control_mean=sum(value(row) for row in left.values())/len(left),
            candidate_mean=sum(value(row) for row in right.values())/len(right),
            confidence_95=interval, noninferiority_margin=margin, passed=bool(passed))
        result['pilot_noninferior'] &= bool(passed)
    result['joint_confidence_rule'] = 'Each lower bound is97.5% one-sided; two-field Bonferroni control at95%'
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--control', type=Path, nargs='+', required=True)
    parser.add_argument('--candidate', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = compare(load_blocks(args.control), load_blocks(args.candidate))
    write(args.output, result)
