"""ROOT-only exact BOOT3B natural closure; preserve all eight and original failure."""
from types import FunctionType
import root_close_actual_final_paired_internal_v1 as _paired_closure_source
globals().update({name: value for name, value in vars(_paired_closure_source).items() if not name.startswith('__')})
OUT = LAB / 'experiments/PAIRINTERNALFINALBOOT3B'
OWNER_SHA = '23b3eb0bd8107975429d5835d9fe605b7ea033810101b95b7b879a46074b534c'
MANIFEST_SHA = '95c0dc3daf369d8eda9f3b640baa59302ed327c315c5da560fce45e3c4f56d82'
EPOCH = (863235, 9851025, '68fca77c8c5e4aa3a85ac15f38db6a46')
_paths = {'adapters/paired_internal_validation_entry_v2.py':
    'adapters/paired_internal_validation_continuation_entry_v2.py',
    'grpo-lab-pairinternalfinalboot3a.service': 'grpo-lab-pairinternalfinalboot3b.service'}
_function = _paired_closure_source.immutable_inputs
assert sum(value in _paths for value in _function.__code__.co_consts if isinstance(value, str)) == 2
immutable_inputs = FunctionType(_function.__code__.replace(co_consts=tuple(_paths.get(value, value)
    if isinstance(value, str) else value for value in _function.__code__.co_consts)), globals())
_original_interpret = FunctionType(_paired_closure_source.interpret.__code__, globals())
RECOVERY = {'path': str(LAB / 'experiments/PAIRINTERNALFINALBOOT3A/root_recovered_saved_attempts_0_2_v1.json'),
    'sha256': '74fafca56b9a6c1f4159213c02acb607f9470d9389ad17c4e97f05e758891eae'}


def checked(spec):
    path = Path(spec['path']); require(path.is_relative_to(LAB) and owned.sha(path) == spec['sha256'],
        'Exact original saved evaluation proof required')
    return load(path)


def interpret(report, manifest):
    summary = _original_interpret(report, manifest)
    require(report['saved_attempt_recovery'] == manifest['saved_attempt_recovery'] == RECOVERY
        and report['saved_attempts'] == [0, 2] and report['new_attempts'] == [1, 3, 4, 5, 6, 7]
        and report['continuation_budget_amendment'] == manifest['continuation_budget_amendment'],
        'Exact eight-attempt continuation and preserved saved0/2 required')
    recovered = checked(RECOVERY)
    require(report['original_collector_failure'] == recovered['original_collector_failure']
        and checked(report['original_collector_failure'])['returncode'] == 0,
        'Original failed collector and exact successful retirement must remain linked')
    saved = {row['attempt_index']: checked(row['result']) for row in recovered['saved_attempts']}
    for expected, actual in zip(manifest['episodes'], report['episodes']):
        run = Path(expected['output_directory']); index = expected['attempt_index']
        require(actual == (saved[index] if index in saved else load(run / 'collection_attempt_result_v1.json')),
            'Every original saved or new attempt publication must occur exactly once')
        if actual['status'] != 'complete': continue
        for path, digest in actual['raw_source_sha256'].items():
            require(Path(path).is_relative_to(run) and owned.sha(Path(path)) == digest,
                'All original complete-attempt raw source bytes must remain unchanged')
    return summary


close = FunctionType(_paired_closure_source.close.__code__, globals())
main = FunctionType(_paired_closure_source.main.__code__, globals())
if __name__ == '__main__': main()
