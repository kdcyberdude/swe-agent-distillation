"""Prepare exact-manifest Git verification for the one original terminal verdict."""
import importlib.util
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREP=HERE/'native_MTP2_extra5090_144_128_fd_v668'


if __name__=='__main__':
    spec=importlib.util.spec_from_file_location('derive',HERE/'query3_M32_v502_cache/prepare.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    source=HERE/'commit_RAM201_failure_v665.py';text=source.read_text()
    begin=text.index('    prefixes=');end=text.index('    snapshots=',begin)
    files="""    prefixes=[PREP,BASE/'preparation/extra5090_retention_preparation_failure_v677',*records]
    files=set(manifest['files'])
    for directory in prefixes:
        files.update(str(path.relative_to(ROOT)) for path in directory.rglob('*') if path.is_file())
    files.update(str((BASE/'preparation'/name).relative_to(ROOT)) for name in (
        'prepare_extra5090_retention_v674.py','retain_extra5090_payload_v674.py',
        'retain_extra5090_failure_payload_v675.py','prepare_extra5090_git_retention_v676.py',Path(__file__).name))
"""
    manifest="""    candidates=[path for name in ('complete_evidence_file_manifest_v674.json','complete_evidence_file_manifest_v675.json')
                if (path:=PREP/name).exists()]
    assert len(candidates)==1,'Require exactly one original terminal verdict manifest'
    manifest=json.loads(candidates[0].read_text())
"""
    proof=helper.derive(source,HERE/'commit_extra5090_v676.py',[
        (text[begin:end],files),
        ("    manifest=json.loads((PREP/'complete_evidence_file_manifest_v664.json').read_text())\n",manifest),
        ('native_MTP2_P32768_CG640_mem97_wm3_RAM201_fd_v649','native_MTP2_extra5090_144_128_fd_v668'),
        ('evidence_git_v665','evidence_git_v676'),
        ('Retain rejected RAM201 context failure, strict audits and every inference attempt',
         'Retain original additional5090 MTP2 verdict, audits and every inference attempt'),
        ('complete_evidence_git_verification_v665.json','complete_evidence_git_verification_v676.json'),
        ('Every rejected-RAM201 inference payload/source/CPU receipt and original failed-audit ',
         'Every additional5090 inference payload/source/CPU receipt and original terminal-verdict '),
        ('Strict rejection remains; no qualified MFU, sustained-performance or quality promotion.',
         'Original terminal verdict remains; no sustained-performance or quality promotion.')])
    helper.write(PREP/'Git_retention_preparation_v676.json',dict(prepared=True,derivation=proof,
        execute_after_exactly_one_terminal_payload_manifest=True,shared_staging_preserved=True))
    print('Prepared exact-manifest terminal Git verification; no retention executed.')
