"""Held original full-six task23 collector with qualified summary and original image recipe."""
from pathlib import Path
import types

from e2b_next_TRAIN23_group_resume_20261008_v1 import require, sha
import e2b_next_TRAIN23_image_alias_resume_20261008_v1 as image

HERE = Path(__file__).resolve().parent
TARGET_EXIT_SHA = '86269db3d8b1ebc547805ec6c87399242101d3f7bb3a201b4e844a7c8fcfc885'
ORIGINAL = HERE/'e2b_next_TRAIN_collector_v2_resume_20261008.py'
ORIGINAL_SHA = '0d529c3c7ea3965e0b80b03c5ac9d364de5aebf6a7932a6bd3e7130ef156563d'


def module_source():
    require(sha(ORIGINAL) == ORIGINAL_SHA, 'Original qualified full-six collector changed')
    source = ORIGINAL.read_text()
    seams = [
        ('from e2b_next_TRAIN_group_resume_20261008 import', 'from e2b_next_TRAIN23_group_resume_20261008_v1 import'),
        ("EPISODE=HERE/'e2b_next_TRAIN_episode_resume_20261008.py'", "EPISODE=HERE/'e2b_next_TRAIN23_episode_resume_20261008_v1.py'"),
        ("+'-fastapi_13786'", "+'-fastapi_15023'"),
        ("cycle_id.startswith('E2BTRAIN7_')", "cycle_id.startswith('E2BTRAIN23_')"),
        ('e2b-next-TRAIN-group-resume-20261008-snapshot-reset-evidence-v1.json', 'e2b-next-TRAIN23-snapshot-reset-evidence-resume-20261008-v1.json'),
        ("        'install_capture':install_capture,'resource_task_collector':resource_task_collector,", "        'install_capture':install_capture,'resource_task_collector':resource_task_collector,'bind_runner':summary_bind_runner,"),
        ("plan['schema']=='e2b_next_TRAIN_resident_K6_collector_preparation_v1'", "plan['schema']=='e2b_next_TRAIN23_resident_K6_preparation_v1'"),
        ("    packet=copy.deepcopy(plan['packet']);task_gate(packet)\n", "    packet=copy.deepcopy(plan['packet']);task_gate(packet)\n    summary_protocol_gate(plan, packet)\n    image_admission()\n"),
        ("    task_gate(packet)\n    require(packet['rollout_budget']==eight.BUDGET", "    task_gate(packet)\n    require(packet.get('summary_input_protocol') == SUMMARY_INPUT_PROTOCOL, 'Qualified summary input required')\n    require(packet['rollout_budget']==eight.BUDGET"),
    ]
    changed = source
    for before, after in seams:
        require(changed.count(before) == 1, 'Unique task23 collector seam changed')
        changed = changed.replace(before, after)
    recovered = changed
    for before, after in reversed(seams):
        require(recovered.count(after) == 1, 'Ambiguous task23 collector inverse')
        recovered = recovered.replace(after, before)
    require(recovered == source, 'Whole original q/limits/K6/ownership collector inverse differs')
    return changed, seams


def summary_protocol_gate(plan, packet):
    require(plan['summary_input_protocol'] == packet['summary_input_protocol'] == image.projection.CONTRACT
        and plan['planned_indices'] == list(range(6)) and plan['all6_new_actual_epoch_required'] is True
        and plan['no_prior_records_as_new_group'] is True and plan['collector_only'] is True
        and plan['optimizer_or_fullcycle_or_quality_admitted'] is False
        and plan['Docker_image_alias_contract'] == packet['Docker_image_alias_contract'] == image.CONTRACT
        and 'agent_syntax_grade_contract' not in packet, 'Original task23 collection/summary/image contract differs')
    require(all(packet['source_sha256'].get(str(path)) == sha(path) for path in
        (Path(__file__), Path(image.__file__), image.IDENTITY, Path(image.projection.__file__), *image.projection.HELPERS)),
        'Actual task23 summary/image sources are not pinned')


def prepared():
    scope = {'__name__': '_TRAIN23_resident_original_collector', '__file__': str(Path(__file__).resolve()),
        'summary_bind_runner': image.bind_runner, 'image_admission': image.image_gate,
        'summary_protocol_gate': summary_protocol_gate, 'SUMMARY_INPUT_PROTOCOL': image.projection.CONTRACT}
    exec(compile(module_source()[0], str(ORIGINAL)+':task23-qualified-summary-original-image', 'exec'), scope)
    import e2b_next_TRAIN20_parent_session_target_exit_resume_20261008_v1 as target_exit
    require(sha(target_exit.__file__) == TARGET_EXIT_SHA, 'Earned target-exit guard source changed')
    parent_factory=scope['prepared']
    def guarded_parent():
        runtime=parent_factory();namespace=runtime.main.__globals__
        require(runtime.Parent.gate.__globals__ is namespace and '_resume_check_thread' in namespace
            and '_resume_bind_roles' in namespace, 'Original private phase/thread role namespace changed')
        namespace['_resume_bind_roles']=target_exit.bind_roles
        return runtime
    scope['prepared']=guarded_parent
    return types.SimpleNamespace(**scope)


if __name__ == '__main__':
    prepared().main()
