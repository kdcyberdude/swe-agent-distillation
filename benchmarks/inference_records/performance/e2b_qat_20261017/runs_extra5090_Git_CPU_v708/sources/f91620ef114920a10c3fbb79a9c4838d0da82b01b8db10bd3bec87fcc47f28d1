"""Retain original670capacity rejection alongside the corrected686terminal verdict."""
import importlib.util
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREP=HERE/'native_MTP2_extra5090_144_128_fd_v668'


if __name__=='__main__':
    spec=importlib.util.spec_from_file_location('derive',HERE/'query3_M32_v502_cache/prepare.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    success=helper.derive(HERE/'retain_extra5090_payload_v674.py',HERE/'retain_extra5090_payload_v689.py',[
        ("    for version,label,code in [('670','adk-e2b-qat-MTP2-extra5090-144-128-closure-CPU-20261020-v670',0)]:",
         "    for version,label,code in [('670','adk-e2b-qat-MTP2-extra5090-144-128-closure-CPU-20261020-v670',1),\n                               ('686','adk-e2b-qat-MTP2-extra5090-144-128-closure-CPU-20261020-v686',0)]:"),
        ('complete_evidence_file_manifest_v674.json','complete_evidence_file_manifest_v689.json'),
        ('original valid short-screen audit and complete CPU sources/logs retained.',
         'original failed768capacity assertion, corrected exact816audit and complete CPU sources/logs retained.')])
    failure=helper.derive(HERE/'retain_extra5090_failure_payload_v675.py',HERE/'retain_extra5090_failure_payload_v690.py',[
        ("                               ('671','adk-e2b-qat-MTP2-extra5090-144-128-failure-CPU-20261020-v671',0)",
         "                               ('686','adk-e2b-qat-MTP2-extra5090-144-128-closure-CPU-20261020-v686',1),\n                               ('671','adk-e2b-qat-MTP2-extra5090-144-128-failure-CPU-20261020-v671',0)"),
        ('complete_evidence_file_manifest_v675.json','complete_evidence_file_manifest_v690.json')])
    commit=helper.derive(HERE/'commit_extra5090_v676.py',HERE/'commit_extra5090_v691.py',[
        ('complete_evidence_file_manifest_v674.json','complete_evidence_file_manifest_v689.json'),
        ('complete_evidence_file_manifest_v675.json','complete_evidence_file_manifest_v690.json'),
        ("'retain_extra5090_failure_payload_v675.py','prepare_extra5090_git_retention_v676.py',Path(__file__).name",
         "'retain_extra5090_failure_payload_v675.py','prepare_extra5090_git_retention_v676.py',\n        'prepare_extra5090_corrected_retention_v689.py','retain_extra5090_payload_v689.py',\n        'retain_extra5090_failure_payload_v690.py',Path(__file__).name"),
        ('evidence_git_v676','evidence_git_v691'),
        ('complete_evidence_git_verification_v676.json','complete_evidence_git_verification_v691.json')])
    helper.write(PREP/'corrected_retention_preparation_v689.json',dict(prepared=True,
        success_derivation=success,failure_derivation=failure,Git_derivation=commit,
        original_CPU670_capacity_failure_always_retained=True,
        corrected_CPU686_terminal_required=True,all_snapshot_chunk_SHA_length_task_number_guards_unchanged=True,
        execute_generated_payload_scripts_by_absolute_path=True,no_retention_executed=True))
    print('Prepared complete original-failure plus corrected-verdict payload and Git retention.')
