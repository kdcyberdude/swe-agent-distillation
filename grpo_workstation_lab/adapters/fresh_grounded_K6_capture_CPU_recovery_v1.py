"""Restore omitted FunctionType keyword defaults for saved completed episodes.

Never modify the running collector, original terminal errors or actual captures.
This is CPU recovery of the same six prespecified attempts, not new rollouts.
"""
import argparse
import ast
import inspect
import json
from pathlib import Path

import fresh_grounded_K6_group_entry_v1 as original

_tree = ast.parse(inspect.getsource(original.validate_episode))
_tree.body[0].name = 'validate_episode'
_insertions = 0
for index, node in enumerate(_tree.body[0].body):
    if (isinstance(node, ast.Assign) and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'prepare'):
        _tree.body[0].body.insert(index + 1, ast.parse(
            'prepare.__kwdefaults__ = frozen_prepare.segments_from_capture.__kwdefaults__').body[0])
        _insertions += 1
        break
if _insertions != 1:
    raise ValueError('Pinned preparation-function clone shape changed')
_scope = dict(original.__dict__)
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), _scope)
validate_episode = _scope['validate_episode']


def recover(manifest_path, index):
    manifest_path = Path(manifest_path).resolve()
    manifest = original.c.load(manifest_path)
    original.c.require(0 <= index < 6 and len(manifest['episodes']) == 6,
                       'Original prespecified six-attempt manifest required')
    expected = manifest['source_sha256'][str(Path(original.__file__).relative_to(original.c.ROOT))]
    original.c.require(original.c.sha(original.__file__) == expected, 'Original sealed collector source changed')
    row = manifest['episodes'][index]
    run = Path(row['output_directory'])
    original_error = original.c.load(run / 'collection_attempt_result_v1.json')
    original.c.require(original_error['status'] == 'error'
        and original_error['error'] == "segments_from_capture() missing 2 required keyword-only arguments: 'task_id' and 'rollout_id'"
        and original_error['Docker_cleanup_verified'] is True
        and original.c.load(run / 'result.json')['status'] == 'complete',
        'Only this demonstrated CPU wrapper error on a completed graded rollout may be recovered')
    value = validate_episode(row, run, manifest)
    value['original_collection_error_preserved'] = {'path': str(run / 'collection_attempt_result_v1.json'),
        'sha256': original.c.sha(run / 'collection_attempt_result_v1.json'), 'original_failure_counted': True}
    value['CPU_recovery'] = {'source_path': str(Path(__file__)), 'source_sha256': original.c.sha(__file__),
        'new_HTTP_requests': 0, 'new_rollouts': 0, 'new_optimizer_steps': 0,
        'repair': 'restore original segments_from_capture keyword-only defaults after FunctionType clone'}
    return value


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--attempt-index', type=int, choices=range(6), required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = recover(args.manifest, args.attempt_index)
    if args.output is not None:
        with args.output.open('x') as stream:
            json.dump(result, stream, allow_nan=False)
            stream.write('\n')
    print(json.dumps({key: result[key] for key in ('status', 'rollout_index', 'reward',
        'all_agent_calls', 'all_agent_actions', 'actual_compactions')}))
