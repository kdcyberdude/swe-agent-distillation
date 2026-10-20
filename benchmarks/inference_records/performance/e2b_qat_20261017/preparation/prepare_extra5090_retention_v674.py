"""Prepare unchanged byte-complete retention for either816-lane terminal verdict."""
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREP=HERE/'native_MTP2_extra5090_144_128_fd_v668'


if __name__=='__main__':
    spec=importlib.util.spec_from_file_location('derive',HERE/'query3_M32_v502_cache/prepare.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    original=HERE/'retain_failed_profile_v613.py';source=original.read_text()
    begin=source.index('    for version,label,code in [');end=source.index('        source=QUEUE/label;',begin)
    success_loop="    for version,label,code in [('670','adk-e2b-qat-MTP2-extra5090-144-128-closure-CPU-20261020-v670',0)]:\n"
    failure_loop="""    for version,label,code in [('670','adk-e2b-qat-MTP2-extra5090-144-128-closure-CPU-20261020-v670',1),
                               ('671','adk-e2b-qat-MTP2-extra5090-144-128-failure-CPU-20261020-v671',0)]:
"""
    common=[('native_current_graphnode_nsys5_fd_v597','native_MTP2_extra5090_144_128_fd_v668'),
            ('        assert target.is_dir()','        target.mkdir()')]
    begin_state=source.index("    failure=read(PREP/'closed_failure_v599.json')")
    end_state=source.index('    snapshots=',begin_state)
    success_state="""    closed=read(PREP/'closed_audit_v668.json')
    assert closed['valid_short_screen'] and not closed['sustained_600seconds']
    assert closed['actual_actor_batches']==[144,144,128,128,128,144]
    assert closed['prefix_cache']['APC_enabled_all_six'] and not closed['paired_quality_passed']
    run=Path(closed['run'])
    records=[BASE/'runs_native_MTP2_extra5090_144_128_fd_v668'/run.name]
    indices=[read(record/'episode_evidence_index.json') for record in records]
    attempts=indices[0]['attempts']
"""
    old_scope="""scope='Every completed/partial failed-profile inference payload and ordered chunk verified by SHA256/length; '
              'original strict timing rejection and complete CPU sources/logs retained. No repaired window, '
              'positive profile qualification, performance or quality claim. Raw traces stay on Alex.'"""
    success=helper.derive(original,HERE/'retain_extra5090_payload_v674.py',[
        (source[begin_state:end_state],success_state),*common,(source[begin:end],success_loop),
        ("attempts=failure['retained_attempts']",'attempts=attempts'),
        ('complete_evidence_file_manifest_v613.json','complete_evidence_file_manifest_v674.json'),
        (old_scope,"""scope='Every completed/partial additional5090 inference payload and ordered chunk verified by SHA256/length; '
              'original valid short-screen audit and complete CPU sources/logs retained. Additional offered '
              'load is explicit; no equivalent-work speedup, sustained-performance or quality claim.'""")])
    failure=helper.derive(original,HERE/'retain_extra5090_failure_payload_v675.py',common+[
        (source[begin:end],failure_loop),('closed_failure_v599.json','closed_failure_v671.json'),
        ('complete_evidence_file_manifest_v613.json','complete_evidence_file_manifest_v675.json'),
        (old_scope,"""scope='Every completed/partial rejected additional5090 inference payload and ordered chunk verified by SHA256/length; '
              'original strict rejection and complete CPU sources/logs retained. No repaired work, '
              'qualified MFU, sustained-performance or quality claim. Raw artifacts stay on Alex.'""")])
    helper.write(PREP/'retention_preparation_v674.json',dict(prepared=True,success=success,failure=failure,
        original_snapshot_payload_length_SHA_task_number_guards_unchanged=True,
        success_requires_terminal_strict_CPU670_exit0=True,
        failure_requires_terminal_strict_CPU670_exit1_and_forensic_CPU671_exit0=True,
        execute_generated_scripts_by_absolute_path=True,GPU_enqueued_by_this_script=False))
    print(json.dumps(dict(prepared=True,branches=2,execute_only_after_original_terminal_guards=True)))
