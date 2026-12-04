"""Use the same residual/RMS binding in FP32 verification and matched17 producers."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import runpy
import sys

import small_sft62_sustained_worker as shared
import small_sft62_residual_observed_worker as recipe
import small_sft_residual_rms_binding as rms


@contextmanager
def activation():
    original_source, original_binding = shared.recipe_source, rms.binding
    if original_source is not recipe._original_source:
        raise RuntimeError('Original recipe owner required')
    states = []
    @contextmanager
    def binding(*args, **kwargs):
        with original_binding(*args, **kwargs) as state:
            states.append(state)
            yield state
    shared.recipe_source, rms.binding = recipe.recipe_source, binding
    try:
        yield states
    finally:
        if shared.recipe_source is not recipe.recipe_source or rms.binding is not binding:
            raise RuntimeError('Owned residual recipe binding changed')
        shared.recipe_source, rms.binding = original_source, original_binding


def main():
    i = sys.argv.index('--task')
    task = sys.argv[i+1]
    del sys.argv[i:i+2]
    entries = dict(verify='small_sft62_verify_worker.py', pair='small_sft62_pair_worker.py')
    if task not in entries:
        raise ValueError('One explicit original verify or pair producer required')
    expected = 0 if task == 'pair' and sys.argv[sys.argv.index('--mode')+1] == 'native' else 1
    output = Path(sys.argv[sys.argv.index('--output')+1])
    states = []
    try:
        with activation() as states:
            runpy.run_path(str(Path(__file__).with_name(entries[task])), run_name='__main__')
        if len(states) != expected or any(not state['restored'] for state in states):
            raise ValueError('Actual source-only RMS recipe selection/restoration required')
    finally:
        output.mkdir(parents=True, exist_ok=True)
        (output/f'rank{os.environ["LOCAL_RANK"]}.residual-rms.json').write_text(json.dumps(
            dict(task=task, bindings=states, expected_bindings=expected, owner_restored=True), indent=2)+'\n')


if __name__ == '__main__':
    main()
