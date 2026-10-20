"""Prepare byte-complete archival of the strict RAM201 rejection and CPU failures."""
import importlib.util
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREP=HERE/'native_MTP2_P32768_CG640_mem97_wm3_RAM201_fd_v649'


if __name__=='__main__':
    spec=importlib.util.spec_from_file_location('derive',HERE/'query3_M32_v502_cache/prepare.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    original=HERE/'retain_failed_profile_v613.py';text=original.read_text()
    begin=text.index('    for version,label,code in [');end=text.index('        source=QUEUE/label;',begin)
    loop="""    assert read(QUEUE/'adk-e2b-qat-MTP2-hostRAM201-failure-CPU-20261020-v661'/'receipt.json')['exit_code']==0
    for version,label,code in [('650','adk-e2b-qat-MTP2-hostRAM201-closure-CPU-20261020-v650',1),
                               ('660','adk-e2b-qat-MTP2-hostRAM201-closure-CPU-20261020-v660',1),
                               ('661','adk-e2b-qat-MTP2-hostRAM201-failure-CPU-20261020-v661',0)]:
"""
    folders="""        folders=['sources','worker']
        if not (source/'worker').exists():
            assert version=='650' and code==1
            assert 'Require an explicitly pinned audit in this QAT cohort' in (source/'log.txt').read_text()
            folders=['sources']
            with (target/'worker_output_absence.json').open('x') as stream:
                stream.write(json.dumps(dict(expected=True,reason='Original entrypoint naming guard rejected before output creation'))+'\\n')
        for name in folders:shutil.copytree(source/name,target/name)
"""
    payload=HERE/'retain_RAM201_failure_payload_v664.py'
    proof=helper.derive(original,payload,[
        (text[begin:end],loop),
        ('native_current_graphnode_nsys5_fd_v597','native_MTP2_P32768_CG640_mem97_wm3_RAM201_fd_v649'),
        ('        assert target.is_dir()','        target.mkdir()'),
        ("        for name in ('sources','worker'):shutil.copytree(source/name,target/name)\n",folders),
        ('closed_failure_v599.json','closed_failure_v651.json'),
        ('complete_evidence_file_manifest_v613.json','complete_evidence_file_manifest_v664.json'),
        ("scope='Every completed/partial failed-profile inference payload and ordered chunk verified by SHA256/length; '\n              'original strict timing rejection and complete CPU sources/logs retained. No repaired window, '\n              'positive profile qualification, performance or quality claim. Raw traces stay on Alex.'",
         "scope='Every completed/partial rejected-RAM201 inference payload and ordered chunk verified by SHA256/length; '\n              'original CPU naming failure, strict context/task rejection and independent forensic retention '\n              'plus complete sources/logs remain. No repaired work, qualified MFU or quality claim. Raw artifacts stay on Alex.'")])
    original=HERE/'commit_corrected_profile_v620.py';text=original.read_text()
    begin=text.index('    prefixes=');end=text.index('    snapshots=',begin)
    files="""    prefixes=[PREP,*records]
    files=set(manifest['files'])
    for directory in prefixes:
        files.update(str(path.relative_to(ROOT)) for path in directory.rglob('*') if path.is_file())
    files.update(str((BASE/'preparation'/name).relative_to(ROOT)) for name in (
        'prepare_RAM201_failure_retention_v664.py','retain_RAM201_failure_payload_v664.py',
        'classify_RAM201_context_failure_v662.py','retain_RAM201_runner_diagnostics_v663.py',Path(__file__).name))
"""
    commit=HERE/'commit_RAM201_failure_v665.py'
    gitproof=helper.derive(original,commit,[
        ('native_MTP2_graphnode_nsys5_fd_v608','native_MTP2_P32768_CG640_mem97_wm3_RAM201_fd_v649'),
        ('evidence_git_v620','evidence_git_v665'),
        ('complete_evidence_file_manifest_v618.json','complete_evidence_file_manifest_v664.json'),
        (text[begin:end],files),
        ('Retain validated MTP2 node profile and APC-enabled serving evidence',
         'Retain rejected RAM201 context failure, strict audits and every inference attempt'),
        ('complete_evidence_git_verification_v620.json','complete_evidence_git_verification_v665.json'),
        ('Every corrected-profile inference payload/source/CPU receipt and APC-enabled native-counter ',
         'Every rejected-RAM201 inference payload/source/CPU receipt and original failed-audit '),
        ('Diagnostic qualification stays separate from performance, sustained MFU and quality.',
         'Strict rejection remains; no qualified MFU, sustained-performance or quality promotion.')])
    helper.write(PREP/'failure_retention_preparation_v664.json',dict(prepared=True,
        payload_derivation=proof,Git_derivation=gitproof,strict_guard_unchanged=True,
        execute_after_forensic_CPU661_terminal_success=True,
        expected_CPU_verdicts={'650':'naming guard failure','660':'strict context/task guard rejection',
                               '661':'forensic retention completed, no qualification'},
        scope='Original byte and task-number conservation retained. A missing worker output is '
              'permitted only for the original650naming guard with exact rejection log evidence. '
              'All other source/worker folders and original failure records remain mandatory.'))
    print(__import__('json').dumps(dict(prepared=True,performance_qualified=False)))
