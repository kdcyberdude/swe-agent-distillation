"""Held fresh TRAIN8 K6 using the original collector and qualified summary input."""
from pathlib import Path
import types

from e2b_next_TRAIN8_group_resume_20261008 import require, sha
import e2b_summary_visible_projection_resume_20261008 as projection

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE / 'e2b_next_TRAIN_collector_v2_resume_20261008.py'
ORIGINAL_SHA = '0d529c3c7ea3965e0b80b03c5ac9d364de5aebf6a7932a6bd3e7130ef156563d'


def module_source():
    require(sha(ORIGINAL) == ORIGINAL_SHA, 'Original six-collector source changed')
    source = ORIGINAL.read_text()
    seams = [
        ('from e2b_next_TRAIN_group_resume_20261008 import', 'from e2b_next_TRAIN8_group_resume_20261008 import'),
        ("EPISODE=HERE/'e2b_next_TRAIN_episode_resume_20261008.py'", "EPISODE=HERE/'e2b_next_TRAIN8_episode_resume_20261008.py'"),
        ("+'-fastapi_13786'", "+'-requests_7505'"),
        ("cycle_id.startswith('E2BTRAIN7_')", "cycle_id.startswith('E2BTRAIN8_')"),
        ('e2b-next-TRAIN-group-resume-20261008-snapshot-reset-evidence-v1.json', 'e2b-next-TRAIN8-snapshot-reset-evidence-resume-20261008-v1.json'),
        ("        'install_capture':install_capture,'resource_task_collector':resource_task_collector,", "        'install_capture':install_capture,'resource_task_collector':resource_task_collector,'bind_runner':summary_bind_runner,"),
        ("plan['schema']=='e2b_next_TRAIN_resident_K6_collector_preparation_v1'", "plan['schema']=='e2b_next_TRAIN8_projected_summary_K6_preparation_v1'"),
        ("    packet=copy.deepcopy(plan['packet']);task_gate(packet)\n", "    packet=copy.deepcopy(plan['packet']);task_gate(packet)\n    summary_protocol_gate(plan, packet)\n"),
        ("    task_gate(packet)\n    require(packet['rollout_budget']==eight.BUDGET", "    task_gate(packet)\n    require(packet.get('summary_input_protocol') == SUMMARY_INPUT_PROTOCOL, 'Qualified auxiliary summary protocol required')\n    require(packet['rollout_budget']==eight.BUDGET"),
    ]
    changed = source
    for before, after in seams:
        require(changed.count(before) == 1, 'Unique task8 collector seam changed: ' + before[:80])
        changed = changed.replace(before, after)
    recovered = changed
    for before, after in reversed(seams):
        require(recovered.count(after) == 1, 'Ambiguous task8 collector source inverse')
        recovered = recovered.replace(after, before)
    require(recovered == source, 'Whole original collector inverse differs')
    return changed, seams


def summary_protocol_gate(plan, packet):
    require(plan['summary_input_protocol'] == packet['summary_input_protocol'] == projection.CONTRACT
        and plan['planned_indices'] == list(range(6)) and plan['all6_new_actual_epoch_required'] is True
        and plan['no_prior_records_as_new_group'] is True and plan['collector_only'] is True
        and plan['optimizer_or_fullcycle_or_quality_admitted'] is False,
        'Fresh original all6 collection with qualified summary must be explicit')
    require(all(packet['source_sha256'].get(str(p)) == sha(p)
        for p in (Path(__file__), Path(projection.__file__), *projection.HELPERS)),
        'Qualified summary worker/helper sources are not pinned')


def prepared():
    scope = {'__name__': '_e2b_next_TRAIN8_projected_summary_collector', '__file__': str(Path(__file__).resolve()),
        'summary_bind_runner': projection.bind_runner, 'summary_protocol_gate': summary_protocol_gate,
        'SUMMARY_INPUT_PROTOCOL': projection.CONTRACT}
    exec(compile(module_source()[0], str(ORIGINAL) + ':task8-qualified-summary', 'exec'), scope)
    return types.SimpleNamespace(**scope)


if __name__ == '__main__':
    prepared().main()
