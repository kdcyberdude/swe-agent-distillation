"""Held strict all6 task8 q, graph, step, reward, reset and summary readout."""
import json
from pathlib import Path
import types

import e2b_next_TRAIN8_collector_resume_20261008 as worker
import e2b_next_TRAIN8_episode_resume_20261008 as episode
import e2b_next_TRAIN_summary_projection_seed1_readout_resume_20261008 as coverage

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE / 'e2b_next_TRAIN_collector_readout_v2_resume_20261008.py'
ORIGINAL_SHA = 'a85e5c02279acc9268edfbae8d42ebad0cc0a4ee0a7b48032422399c6e9a4466'
COVERAGE_SHA = '293d8eb6426cdd527e86258b35cf956cb8bd5f6ff5c4f410699946ee92a5d3da'


def actual_task_coverage(directory):
    worker.require(worker.sha(coverage.__file__) == COVERAGE_SHA, 'Qualified summary coverage reader changed')
    for path in sorted(directory.glob('attempt*/e2b-episode.json')):
        record = json.loads(path.read_text())
        reset = json.loads(path.with_name('environment-reset.json').read_text())
        worker.require(reset['schema'] == 'published_fast_import_snapshot_reset_v2'
            and reset['base_commit'] == episode.BASE and reset['snapshot_head'] == episode.HEAD
            and reset['snapshot_tree'] == reset['upstream_tree'] == episode.TREE
            and reset['upstream_commit_source'] == {'path': str(episode.UPSTREAM), 'sha256': episode.UPSTREAM_SHA}
            and reset['fresh_index_worktree_clean'] is True
            and record['direct_source_sha256'].get(str(episode.UPSTREAM)) == episode.UPSTREAM_SHA
            and record['direct_source_sha256'].get(str(Path(episode.__file__))) == worker.sha(episode.__file__),
            'Actual task8 original base/upstream tree/reset source differs')
    return coverage.summary_coverage(directory)


def module_source():
    worker.require(worker.sha(ORIGINAL) == ORIGINAL_SHA, 'Original strict six-record readout changed')
    source = ORIGINAL.read_text()
    seams = [
        ('from e2b_next_TRAIN_group_resume_20261008 import', 'from e2b_next_TRAIN8_group_resume_20261008 import'),
        ('e2b_next_TRAIN_collector_v2_resume_20261008.py', Path(worker.__file__).name),
        ("'task_number':7", "'task_number':8"),
        ("'protocol':packet['optimization_protocol']", "'protocol':packet['optimization_protocol'],'summary_input_protocol':packet['summary_input_protocol'],'summary_coverage':actual_task_coverage(directory)"),
        ("packet=read(job/'worker/prepared-packet.json');task_gate(packet)", "packet=read(job/'worker/prepared-packet.json');task_gate(packet);summary_protocol_gate(executed, packet)"),
    ]
    changed = source
    for before, after in seams:
        worker.require(changed.count(before) == 1, 'Unique task8 readout seam changed: ' + before[:80])
        changed = changed.replace(before, after)
    recovered = changed
    for before, after in reversed(seams):
        worker.require(recovered.count(after) == 1, 'Ambiguous task8 readout source inverse')
        recovered = recovered.replace(after, before)
    worker.require(recovered == source, 'Whole original q/graph/step/grader/lease readout inverse differs')
    return changed, seams


def prepared():
    scope = {'__name__': '_e2b_next_TRAIN8_independent_reader', '__file__': str(Path(__file__).resolve()),
        'actual_task_coverage': actual_task_coverage, 'summary_protocol_gate': worker.summary_protocol_gate}
    exec(compile(module_source()[0], str(ORIGINAL) + ':task8-summary-reset-readout', 'exec'), scope)
    return types.SimpleNamespace(**scope)


if __name__ == '__main__':
    prepared().main()
