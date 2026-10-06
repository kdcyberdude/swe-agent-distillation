"""Two balanced TEST waves; original full-call native verification and cleanup."""
import ast
import inspect

import paired_internal_validation_entry_v2 as original
import paired_internal_validation_entry_v1 as source_entry
import paired_internal_TEST84_common_v1 as v
from paired_internal_TEST84_cleanup_v1 import AttemptDockerCleanup

c, parent, source = original.c, original.parent, original.source
argparse, ThreadPoolExecutor, Path, time, FunctionType = (original.argparse,
    original.ThreadPoolExecutor, original.Path, original.time, original.FunctionType)
receipt_index = original.receipt_index
_validate_episode = v.clone(original.validate_episode, v=v)


def validate_episode(row, run, manifest):
    result = _validate_episode(row, run, manifest)
    return {**result, 'validation_only': False, 'test_only': True}


def run_attempt(row, manifest, deadline):
    attempt = v.clone(original.run_attempt, validate_episode=validate_episode,
        AttemptDockerCleanup=lambda: AttemptDockerCleanup(manifest))
    return attempt(row, manifest, deadline)


run_waves = v.clone(original.run_waves, v=v)
run_waves.__defaults__ = (run_attempt,)
for _name in ('paired_summary', 'main'):
    _tree = ast.parse(inspect.getsource(getattr(source_entry, _name)))
    _counts = {'eight': 0, 'kind': 0, 'flag': 0, 'incidents': 0}
    for _node in ast.walk(_tree):
        if isinstance(_node, ast.Constant):
            if type(_node.value) is int and _node.value == 8:
                _node.value = 4; _counts['eight'] += 1
            elif _node.value == 'paired_internal_validation_v1':
                _node.value = v.KIND; _counts['kind'] += 1
            elif _node.value == 'validation_only':
                _node.value = 'test_only'; _counts['flag'] += 1
        if isinstance(_node, ast.Dict):
            for _key, _value in zip(_node.keys, _node.values):
                if isinstance(_key, ast.Constant) and _key.value == 'incident_cluster_count':
                    assert isinstance(_value, ast.Constant) and _value.value == 2
                    _value.value = 1; _counts['incidents'] += 1
    assert _counts == ({'eight': 1, 'kind': 0, 'flag': 0, 'incidents': 1}
        if _name == 'paired_summary' else {'eight': 1, 'kind': 1, 'flag': 1, 'incidents': 0})
    exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), globals())

if __name__ == '__main__': main()
