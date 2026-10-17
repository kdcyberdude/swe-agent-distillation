"""Closed trajectory evidence; elapsed training time and update count both matter."""
import argparse
import csv
import json
from pathlib import Path

from protocol import write


def validate_intervals(stages, steps):
    if not steps or [row['step'] for row in steps] != list(range(1, steps[-1]['step']+1)):
        raise ValueError('Missing optimizer updates; a resumed tail is not a complete study')
    times = [row['elapsed_seconds'] for row in steps]
    if times != sorted(times):
        raise ValueError('Training clock moved backwards')
    prior = 0.
    for stage in sorted(stages, key=lambda row: row['first_step']):
        if stage['prior_training_seconds'] != prior:
            raise ValueError('Stage prior time lacks its matching closed predecessor')
        prior = stage['training_seconds']


def energy(directory, worker):
    rows = list(csv.DictReader((directory / 'telemetry.csv').open()))
    samples = [(float(row['monotonic_seconds']), int(row['energy_millijoules']))
        for row in rows if row['energy_millijoules']]
    if not samples:
        return dict(training_joules_bounds=None, observed_job_joules=None)
    start = worker['training_start_monotonic']
    end = start + worker['training_seconds'] - worker.get('prior_training_seconds', 0.)
    before = [row for row in samples if row[0] <= start]
    after = [row for row in samples if row[0] >= end]
    inside = [row for row in samples if start <= row[0] <= end]
    bounds = None
    if before and after and len(inside) >= 2:
        bounds = [(inside[-1][1]-inside[0][1])/1000, (after[0][1]-before[-1][1])/1000]
        if bounds[0] < 0 or bounds[1] < bounds[0]:
            raise ValueError('GPU cumulative energy counter reset')
    return dict(training_joules_bounds=bounds,
        observed_job_joules=(samples[-1][1]-samples[0][1])/1000,
        observed_job_seconds=samples[-1][0]-samples[0][0],
        scope='Active GPU1 board only; includes waits; other reserved boards and host energy unmeasured')


def collect(directories):
    arms = {}
    for directory in directories:
        control = json.loads((directory / 'controller.json').read_text())
        worker = json.loads((directory / 'consumer/run/result.json').read_text())
        if not control['passed'] or not control['closed'] or not worker['passed'] or not worker['closed']:
            raise ValueError('Failed/open stage cannot enter a completed comparison: ' + str(directory))
        arm = arms.setdefault(worker['arm'], dict(steps=[], logs=[], rollouts=[], checkpoints=[], sources=[], stages=[]))
        identity = {key: worker[key] for key in ('initial_adapter_sha256', 'prompt_token_ids', 'generation_configuration', 'dataset_rows')}
        if 'identity' in arm and identity != arm['identity']:
            raise ValueError('Initialization, prompt or generation contract changed between stages')
        arm['identity'] = identity
        arm['stages'].append(dict(directory=str(directory), controller_seconds=control['wall_seconds'],
            first_step=worker['steps'][0]['step'], training_seconds=worker['training_seconds'],
            prior_training_seconds=worker.get('prior_training_seconds', 0.),
            train_call_seconds=worker['train_call_seconds'], energy=energy(directory, worker),
            restored_state=worker.get('restored_state')))
        arm['sources'].append(str(directory))
        arm['steps'].extend(worker['steps'])
        arm['logs'].extend(worker.get('logs', []))
        arm['checkpoints'].extend(worker.get('checkpoints', []))
        arm['configuration'] = worker['effective_configuration']
        arm['gpu_uuid'] = worker['gpu_uuid']
        path = directory / 'consumer/run/rollouts.jsonl'
        if path.exists():
            arm['rollouts'].extend(json.loads(line) for line in path.read_text().splitlines())
    for value in arms.values():
        steps = sorted(value['steps'], key=lambda row: row['step'])
        if len({row['step'] for row in steps}) != len(steps):
            raise ValueError('Duplicate/resubmitted steps are not additional training')
        validate_intervals(value['stages'], steps)
        value['training_seconds'] = max(row['elapsed_seconds'] for row in steps)
        value['two_hours_complete'] = value['training_seconds'] >= 7200
        value['completed_updates'] = len(steps)
        value['updates_with_new_gradients'] = sum(row['new_gradient_update'] for row in steps)
        value['zero_reward_variance_groups'] = sum(row['zero_variance_group'] for row in value['rollouts'])
        value['sampled_groups'] = len(value['rollouts'])
        value['generated_completion_tokens'] = sum(row.get('completions/mean_length', 0)*value['configuration']['num_generations']
            for row in value['logs'])
        value['truncated_completions'] = sum(row.get('completions/clipped_ratio', 0)*value['configuration']['num_generations']
            for row in value['logs'])
        value['controller_seconds'] = sum(row['controller_seconds'] for row in value['stages'])
        energies = [row['energy']['training_joules_bounds'] for row in value['stages']]
        value['training_gpu1_joules_bounds'] = [sum(row[i] for row in energies) for i in range(2)] if all(energies) else None
        ends = {row['step']: row['elapsed_seconds'] for row in steps}
        for rollout in value['rollouts']:
            rollout['update_elapsed_seconds'] = ends.get(rollout['step']+1, rollout['elapsed_seconds'])
        value['bins'] = []
        for boundary in range(600, 7201, 600):
            if boundary > value['training_seconds']:
                break
            rows = [row for row in value['logs'] if boundary-600 < row['elapsed_seconds'] <= boundary]
            strategies = [row for row in value['rollouts'] if boundary-600 < row['update_elapsed_seconds'] <= boundary]
            rewards = [score for row in strategies for score in row['strategy_reward']]
            value['bins'].append(dict(seconds=boundary,
                completed_updates=sum(row['elapsed_seconds'] <= boundary for row in steps),
                strategy_samples=len(rewards), strategy_reward_mean=sum(rewards)/len(rewards) if rewards else None,
                metrics={key:sum(row[key] for row in rows if key in row)/sum(key in row for row in rows)
                    for key in ('reward', 'reward_std', 'entropy', 'frac_reward_zero_std', 'kl',
                        'completions/mean_length', 'completions/clipped_ratio')
                    if any(key in row for row in rows)}))
    if len(arms) == 2:
        control, candidate = arms['unsloth'], arms['native']
        if control['gpu_uuid'] != candidate['gpu_uuid']:
            raise ValueError('Matched hardware allocation changed')
        if control['identity'] != candidate['identity']:
            raise ValueError('Matched initialization, prompt or sampling configuration changed')
        for field in ('learning_rate', 'weight_decay', 'warmup_ratio', 'warmup_steps', 'lr_scheduler_type',
                'optim', 'per_device_train_batch_size', 'gradient_accumulation_steps', 'num_generations',
                'max_completion_length', 'max_steps', 'seed', 'temperature', 'top_p', 'top_k',
                'beta', 'epsilon', 'epsilon_high', 'delta', 'loss_type', 'mask_truncated_completions'):
            if control['configuration'][field] != candidate['configuration'][field]:
                raise ValueError('Effective notebook contract differs: ' + field)
    return arms


def attach_quality(arms, paths):
    for path in paths:
        quality = json.loads(path.read_text())
        if not quality['passed']:
            raise ValueError('Failed held-out evaluation: ' + str(path))
        for row in quality['evaluations']:
            if row['samples']:
                rows = arms[row['arm']].setdefault('heldout_rollout_quality', [])
                if any(item['seconds'] == row['seconds'] for item in rows):
                    raise ValueError('Duplicate held-out window would count strategies twice')
                rows.append(dict(source=str(path), **row))


def plots(arms, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for name, arm in arms.items():
        rows = [row for row in arm['bins'] if row['strategy_reward_mean'] is not None]
        axes[0].plot([row['seconds']/60 for row in rows], [row['strategy_reward_mean'] for row in rows], marker='o', label=name)
        axes[1].plot([row['completed_updates'] for row in rows], [row['strategy_reward_mean'] for row in rows], marker='o', label=name)
        axes[2].plot([row['seconds']/60 for row in arm['bins']], [row['completed_updates'] for row in arm['bins']], label=name)
    for axis in axes:
        axis.grid(alpha=.25); axis.legend()
    axes[0].set(xlabel='Post-warmup training minutes', ylabel='Mean strategy reward')
    axes[1].set(xlabel='Completed optimizer updates', ylabel='Mean strategy reward')
    axes[2].set(xlabel='Post-warmup training minutes', ylabel='Completed optimizer updates')
    figure.savefig(output / 'trajectories.png', dpi=180, bbox_inches='tight')
    plt.close(figure)
    if any(arm.get('heldout_rollout_quality') for arm in arms.values()):
        figure, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        for name, arm in arms.items():
            rows = sorted(arm.get('heldout_rollout_quality', []), key=lambda row: row['seconds'])
            ends = {row['seconds']: row['completed_updates'] for row in arm['bins']}
            for axis, x in zip(axes, ([row['seconds']/60 for row in rows], [ends[row['seconds']] for row in rows])):
                axis.plot(x, [100*row['success_rate'] for row in rows], marker='o', label=name)
                axis.grid(alpha=.25); axis.legend(); axis.set_ylabel('Held-out Sudoku solve rate (%)')
        axes[0].set_xlabel('Post-warmup training minutes')
        axes[1].set_xlabel('Completed optimizer updates')
        figure.suptitle('Up to 8 strategies/window, 64 fresh boards/strategy; descriptive pilot estimates', fontsize=10)
        figure.savefig(output / 'heldout-trajectories.png', dpi=180, bbox_inches='tight')
        plt.close(figure)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plot', action='store_true')
    parser.add_argument('--quality', type=Path, nargs='*', default=[])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    arms = collect(args.runs)
    attach_quality(arms, args.quality)
    write(args.output / 'trajectories.json', arms)
    if args.plot:
        plots(arms, args.output)
