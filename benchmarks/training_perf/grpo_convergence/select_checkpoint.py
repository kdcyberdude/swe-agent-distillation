"""Select retained policies using original training rewards, never test boards."""
import argparse
import json
from pathlib import Path

from protocol import sha, write
from readout import collect


def choose(checkpoints, rollouts):
    candidates = []
    for checkpoint in checkpoints:
        groups = sorted((row for row in rollouts if row['step']+1 <= checkpoint['step']), key=lambda row: row['step'])[-10:]
        if len(groups) < 10:
            continue
        rewards = [value for row in groups for value in row['total_reward']]
        if len(rewards) != 20:
            raise ValueError('Selection requires ten complete original G2 groups')
        candidates.append(dict(**checkpoint, training_reward_mean=sum(rewards)/20,
            selection_groups=[row['step'] for row in groups]))
    if not candidates:
        raise ValueError('No exported checkpoint has ten completed training groups')
    selected = min(candidates, key=lambda row: (-row['training_reward_mean'], row['elapsed_seconds']))
    return dict(selected=selected, candidates=candidates,
        rule='Maximize original total reward over last10G2; retain all outcomes; earliest elapsed time breaks ties')


def select(directories):
    arms = collect(directories)
    result = {}
    for name, arm in arms.items():
        if not arm['two_hours_complete']:
            raise ValueError('Checkpoint selection requires the complete two-hour trajectory')
        checkpoints = []
        for source in arm['sources']:
            run = Path(source) / 'consumer/run'
            worker = json.loads((run / 'result.json').read_text())
            for row in worker['checkpoints']:
                path = run / Path(row['path']).relative_to('/output/run')
                checkpoints.append(dict(row, path=str(path)))
        choice = choose(checkpoints, arm['rollouts'])
        choice['selected']['adapter_sha256'] = sha(Path(choice['selected']['path']) / 'adapter_model.safetensors')
        result[name] = choice
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write(args.output, select(args.runs))
