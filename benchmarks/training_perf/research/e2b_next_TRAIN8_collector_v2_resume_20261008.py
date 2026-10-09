"""Held original TRAIN8 collector with a narrowly explicit agent-syntax grade guard."""
from pathlib import Path
import types

import e2b_next_TRAIN8_collector_resume_20261008 as original
import e2b_next_TRAIN8_syntax_grade_resume_20261008 as grade
from e2b_next_TRAIN8_group_resume_20261008 import require, sha


def module_source():
    require(sha(original.__file__) == 'ac97b03854560499876866a0aaa9636e9d2e7b63a843ae598f19d6efd63ad5bb', 'Original task8 worker changed')
    source = original.module_source()[0]
    seams = [
        ("EPISODE=HERE/'e2b_next_TRAIN8_episode_resume_20261008.py'", "EPISODE=HERE/'e2b_next_TRAIN8_episode_v2_resume_20261008.py'"),
        ("plan['schema']=='e2b_next_TRAIN8_projected_summary_K6_preparation_v1'", "plan['schema']=='e2b_next_TRAIN8_source_syntax_K6_preparation_v2'"),
    ]
    changed = source
    for before, after in seams:
        require(changed.count(before) == 1, 'Unique task8 syntax worker seam changed')
        changed = changed.replace(before, after)
    recovered = changed
    for before, after in reversed(seams):
        require(recovered.count(after) == 1, 'Ambiguous syntax worker source inverse')
        recovered = recovered.replace(after, before)
    require(recovered == source, 'Original six-collector source inverse differs')
    return changed, seams


def summary_protocol_gate(plan, packet):
    original.summary_protocol_gate(plan, packet)
    require(plan.get('agent_syntax_grade_contract') == packet.get('agent_syntax_grade_contract') == grade.CONTRACT,
        'Explicit original binary-grade classification admission required')
    require(all(packet['source_sha256'].get(str(path)) == sha(path) for path in
        (Path(__file__), Path(grade.__file__), grade.BASELINE, grade.CLEANUP)), 'Actual syntax guard/baseline sources missing')
    grade.baseline_gate()


def prepared():
    scope = {'__name__': '_TRAIN8_source_syntax_collector', '__file__': str(Path(__file__).resolve()),
        'summary_bind_runner': grade.bind_runner, 'summary_protocol_gate': summary_protocol_gate,
        'SUMMARY_INPUT_PROTOCOL': original.projection.CONTRACT}
    exec(compile(module_source()[0], original.__file__+':source-qualified-syntax', 'exec'), scope)
    return types.SimpleNamespace(**scope)


if __name__ == '__main__':
    prepared().main()
