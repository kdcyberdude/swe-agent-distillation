"""Same strict v2 readout plus the actual original-alias/digest receipt."""
import json
from pathlib import Path
import types

import e2b_next_TRAIN8_collector_v3_resume_20261008 as worker
import e2b_next_TRAIN8_episode_v3_resume_20261008 as episode
import e2b_next_TRAIN8_readout_v2_resume_20261008 as original
import e2b_next_TRAIN8_image_alias_resume_20261008 as image

bind_grade_gate = original.bind_grade_gate


def actual_task_coverage(directory):
    fn = original.original.actual_task_coverage
    rebound = types.FunctionType(fn.__code__, {**fn.__globals__, 'episode': episode})
    reports = rebound(directory)
    for path in sorted(directory.glob('attempt*/e2b-episode.json')):
        image.qualified_evidence(json.loads(path.read_text()))
    return reports


def module_source():
    worker.require(worker.sha(original.__file__) == '0b635f183beb2be3bb44f5e49880dc0909ae59e9c74aedeb43ab7acf30ff6fec', 'Frozen v2 reader changed')
    source = original.module_source()[0]
    before, after = 'e2b_next_TRAIN8_collector_v2_resume_20261008.py', Path(worker.__file__).name
    worker.require(source.count(before) == 1, 'Unique v3 reader path seam changed')
    changed = source.replace(before, after)
    worker.require(changed.replace(after, before) == source, 'Whole strict v2 readout inverse differs')
    return changed, [(before, after)]


def prepared():
    scope = {'__name__': '_TRAIN8_image_alias_independent_reader', '__file__': str(Path(__file__).resolve()),
        'actual_task_coverage': actual_task_coverage, 'summary_protocol_gate': worker.summary_protocol_gate,
        'bind_grade_gate': bind_grade_gate}
    exec(compile(module_source()[0], original.__file__+':original-image-alias-receipt', 'exec'), scope)
    return types.SimpleNamespace(**scope)


if __name__ == '__main__':
    prepared().main()
