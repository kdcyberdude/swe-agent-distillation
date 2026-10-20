"""Prepare complete payload retention and exact Git verification after strict CPU closure."""
import importlib.util
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREP=HERE/'native_MTP2_P32768_CG640_mem97_wm3_RAM201_fd_v649'


if __name__=='__main__':
    spec=importlib.util.spec_from_file_location('derive',HERE/'query3_M32_v502_cache/prepare.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    original=HERE/'retain_failed_profile_v613.py';text=original.read_text()
    begin=text.index('    for version,label,code in [');end=text.index('        source=QUEUE/label;',begin)
    old_loop=text[begin:end]
    begin=text.index("    failure=read(PREP/'closed_failure_v599.json')")
    end=text.index('    snapshots=',begin)
    selection='''    closed=read(PREP/'closed_audit_v649.json')
    assert closed['valid_short_screen'] and not closed['sustained_600seconds']
    assert closed['metrics']['batch_per_gpu']==128 and closed['actual_Docker_memory_GiB']==201
    assert not closed['paired_quality_passed'] and closed['prefix_cache']['APC_enabled_all_six']
    run=Path(closed['run'])
    records=[BASE/'runs_native_MTP2_P32768_CG640_mem97_wm3_RAM201_fd_v649'/run.name]
    indices=[read(record/'episode_evidence_index.json') for record in records]
    attempts=indices[0]['attempts']
'''
    payload=HERE/'retain_RAM201_payload_v654.py'
    proof=helper.derive(original,payload,[
        (text[begin:end],selection),
        ('native_current_graphnode_nsys5_fd_v597','native_MTP2_P32768_CG640_mem97_wm3_RAM201_fd_v649'),
        (old_loop,"    for version,label,code in [('650','adk-e2b-qat-MTP2-hostRAM201-closure-CPU-20261020-v650',0)]:\n"),
        ('        assert target.is_dir()','        target.mkdir()'),
        ("attempts=failure['retained_attempts']",'attempts=attempts'),
        ('complete_evidence_file_manifest_v613.json','complete_evidence_file_manifest_v654.json'),
        ("scope='Every completed/partial failed-profile inference payload and ordered chunk verified by SHA256/length; '\n              'original strict timing rejection and complete CPU sources/logs retained. No repaired window, '\n              'positive profile qualification, performance or quality claim. Raw traces stay on Alex.'",
         "scope='Every completed/partial RAM201 inference payload and ordered chunk verified by SHA256/length; '\n              'original successful strict CPU/source/work/actual memory/APC audit retained. '\n              'A short screen is not sustained MFU or final quality qualification. Runtime artifacts stay on Alex.'")])
    original=HERE/'commit_corrected_profile_v620.py';text=original.read_text()
    begin=text.index('    prefixes=');end=text.index('    snapshots=',begin)
    replacement='''    prefixes=[PREP,*records]
    files=set(manifest['files'])
    for directory in prefixes:
        files.update(str(path.relative_to(ROOT)) for path in directory.rglob('*') if path.is_file())
    files.update(str((BASE/'preparation'/name).relative_to(ROOT)) for name in (
        'prepare_RAM201_retention_v654.py','retain_RAM201_payload_v654.py',Path(__file__).name))
'''
    commit=HERE/'commit_RAM201_v655.py'
    git_proof=helper.derive(original,commit,[
        ('native_MTP2_graphnode_nsys5_fd_v608','native_MTP2_P32768_CG640_mem97_wm3_RAM201_fd_v649'),
        ('evidence_git_v620','evidence_git_v655'),
        ('complete_evidence_file_manifest_v618.json','complete_evidence_file_manifest_v654.json'),
        (text[begin:end],replacement),
        ('Retain validated MTP2 node profile and APC-enabled serving evidence',
         'Retain the independently closed memory-only MTP2 screen and every inference attempt'),
        ('complete_evidence_git_verification_v620.json','complete_evidence_git_verification_v655.json'),
        ('Every corrected-profile inference payload/source/CPU receipt and APC-enabled native-counter ',
         'Every RAM201 inference payload/source/CPU receipt and APC-enabled native-counter '),
        ('Diagnostic qualification stays separate from performance, sustained MFU and quality.',
         'Short-screen results stay separate from sustained MFU and final quality.')])
    helper.write(PREP/'retention_preparation_v654.json',dict(prepared=True,payload_derivation=proof,
        Git_derivation=git_proof,execute_only_after_terminal_strict_CPU_success=True,
        success_CPU_label='adk-e2b-qat-MTP2-hostRAM201-closure-CPU-20261020-v650',
        failure_CPU_label='adk-e2b-qat-MTP2-hostRAM201-failure-CPU-20261020-v651',
        scope='Preparation only. Strict CPU exit0 is required before success retention or '
              'per-GPU conservation. On any failure use the prepared independent forensic '
              'path instead. Complete/partial CLI/model/patch/stderr evidence remains mandatory.'))
    print(__import__('json').dumps(dict(prepared=True,GPU_state_unchanged=True)))
