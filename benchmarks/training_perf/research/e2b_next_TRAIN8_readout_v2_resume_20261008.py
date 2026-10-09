"""Strict original task8 readout with a typed source-proven syntax-grade check."""
import ast
from pathlib import Path
import types

import e2b_next_TRAIN8_collector_v2_resume_20261008 as worker
import e2b_next_TRAIN8_episode_v2_resume_20261008 as episode
import e2b_next_TRAIN8_readout_resume_20261008 as original
import e2b_next_TRAIN8_syntax_grade_resume_20261008 as grade


def bind_grade_gate(basis):
    require = worker.require
    require(worker.sha(basis.__file__) == '418bd1b2cf8c1c3cd10ebd84eec799e3f5be27fb0d90a7e61df2a6345650968f', 'Original native episode reader changed')
    source = Path(basis.__file__).read_text()
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'episode')
    source = ast.get_source_segment(source, node)
    before = "grader.get('pytest_exit_code') == 1"
    after = "(grader.get('pytest_exit_code') == 1 or qualified_syntax_grade(grader, record))"
    require(source.count(before) == 1, 'Unique original grader restriction changed')
    changed = source.replace(before, after)
    require(changed.replace(after, before) == source, 'Whole original native episode readout inverse differs')
    scope = {**vars(basis), 'qualified_syntax_grade': grade.qualified_grade}
    exec(compile(changed, basis.__file__+':qualified-source-syntax-only', 'exec'), scope)
    basis.episode = scope['episode']
    return {'before': before, 'after': after, 'whole_original_episode_inverse': True}


def actual_task_coverage(directory):
    fn = types.FunctionType(original.actual_task_coverage.__code__, {**original.actual_task_coverage.__globals__, 'episode': episode})
    return fn(directory)


def module_source():
    worker.require(worker.sha(original.__file__) == 'eb960842ef5eb7dc8902def8068a1913182a96eb1b3ed17f5127b2351ed414e7', 'Original strict task8 readout changed')
    source = original.module_source()[0]
    seams = [
        ('e2b_next_TRAIN8_collector_resume_20261008.py', Path(worker.__file__).name),
        ('original_episode=basis.episode;graph_calls=[];steps=[]', 'bind_grade_gate(basis);original_episode=basis.episode;graph_calls=[];steps=[]'),
    ]
    changed = source
    for before, after in seams:
        worker.require(changed.count(before) == 1, 'Unique source-syntax reader seam changed')
        changed = changed.replace(before, after)
    recovered = changed
    for before, after in reversed(seams):
        worker.require(recovered.count(after) == 1, 'Ambiguous source-syntax reader inverse')
        recovered = recovered.replace(after, before)
    worker.require(recovered == source, 'Original all6/q/graph/step/cleanup readout inverse differs')
    return changed, seams


def prepared():
    scope = {'__name__': '_TRAIN8_source_syntax_independent_reader', '__file__': str(Path(__file__).resolve()),
        'actual_task_coverage': actual_task_coverage, 'summary_protocol_gate': worker.summary_protocol_gate,
        'bind_grade_gate': bind_grade_gate}
    exec(compile(module_source()[0], original.__file__+':source-qualified-syntax', 'exec'), scope)
    return types.SimpleNamespace(**scope)


if __name__ == '__main__':
    prepared().main()
