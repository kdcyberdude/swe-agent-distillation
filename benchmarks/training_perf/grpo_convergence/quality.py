"""CPU-only held-out puzzle evaluation of actual generated strategy bytes."""
import argparse
from contextlib import redirect_stdout
import importlib.util
import io
import json
import linecache
from pathlib import Path

from protocol import CELLS, heldout, namespace, notebook, sha, write


def scope_for(plan):
    helper = Path(plan['runtime']) / 'venv/lib/python3.12/site-packages/unsloth_zoo/rl_environments.py'
    if sha(helper) != plan['helper_sha256']:
        raise ValueError('Pinned original executor changed')
    spec = importlib.util.spec_from_file_location('official_cpu_executor', helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    upstream = notebook(plan['notebook_path'])
    for index in CELLS:
        text = ''.join(upstream['cells'][index]['source'])
        filename = f'{plan["notebook_path"]}:cell{index}'
        linecache.cache[filename] = (len(text), None, text.splitlines(True), filename)
    return namespace(plan['notebook_path'], {name: getattr(module, name) for name in
        ('execute_with_time_limit', 'check_python_modules', 'create_locked_down_function')})


def score(plan, trajectories, output):
    scope = scope_for(plan)
    result = dict(passed=True, evaluations=[], units='sampled strategies; fixed64 fresh puzzles per strategy',
        scope='Held-out boards on generated training strategies, not fresh checkpoint samples')
    for arm, data in trajectories.items():
        for boundary in range(600, 7201, 600):
            rows = [row for row in data['rollouts'] if boundary-600 < row['update_elapsed_seconds'] <= boundary]
            # Select by time, never by reward/function validity. Retain invalid
            # strategies as real zero scores. At most8 samples per10min bin.
            selected = [item for row in rows[-4:] for item in row['completions']]
            with redirect_stdout(io.StringIO()):
                values = heldout(scope, selected)
            result['evaluations'].append(dict(arm=arm, seconds=boundary, samples=values,
                success_rate=sum(row['success_rate'] for row in values)/len(values) if values else None))
            write(output / 'quality.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--trajectories', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    score(json.loads(args.plan.read_text()), json.loads(args.trajectories.read_text()), args.output)
