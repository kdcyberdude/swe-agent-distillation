"""Queue-owned state-storage CPU checks and device-hidden target compilation."""
import inspect
from pathlib import Path

import small_sft_layer_rows_cpu as parent


def main():
    source = inspect.getsource(parent.main)
    edits = [('test_small_sft_layer_rows.py', 'test_small_sft_forward_state.py'),
             ('small_sft_layer_rows_run.py', 'small_sft_forward_state_probe.py'),
             ('    rows = []', "    commands.append([str(root/'benchmarks/.venv/bin/python'), str(Path(_offline))])\n    rows = []")]
    changed = source
    for before, after in edits:
        if changed.count(before) != 1:
            raise ValueError('Exact bounded CPU runner required')
        changed = changed.replace(before, after, 1)
    scope = {**vars(parent), '__doc__': __doc__,
             '_offline': '/alex/gemma_swe_artifacts/small_sft70_20261016/offline_forward_state_v1.py'}
    exec(compile(changed, __file__+':CPU', 'exec'), scope)
    scope['main']()


if __name__ == '__main__':
    main()
