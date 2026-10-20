"""Derive the established raw-blob proof for the completed unequal-lane screen."""
import importlib.util
from pathlib import Path

HERE=Path(__file__).resolve().parent


if __name__=='__main__':
    spec=importlib.util.spec_from_file_location('derive',HERE/'query3_M32_v502_cache/prepare.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    original=HERE/'commit_corrected_profile_v620.py'
    text=original.read_text()
    begin=text.index('    prefixes=');end=text.index('    snapshots=',begin)
    replacement='''    prefixes=[PREP,*records,BASE/'preparation/quality_gate_ceiling_v630',
        BASE/'preparation/quality_benchmark_nonregression_v631']
    files=set(manifest['files'])
    for directory in prefixes:
        files.update(str(path.relative_to(ROOT)) for path in directory.rglob('*') if path.is_file())
    files.update(str((BASE/'preparation'/name).relative_to(ROOT)) for name in (
        'retain_balanced_payload_v632.py','retain_balanced_payload_generated_v632.py',
        'record_quality_decision_v631.py','prepare_balanced_commit_v633.py',Path(__file__).name))
    files.update('benchmarks/training_perf/'+name for name in (
        'inference_adk_qat_quality_benchmark_gate.py','test_inference_adk_qat_quality_benchmark_gate.py'))
'''
    proof=helper.derive(original,HERE/'commit_balanced_v633.py',[
        ('native_MTP2_graphnode_nsys5_fd_v608','native_MTP2_balanced144_112_fd_v622'),
        ('evidence_git_v620','evidence_git_v633'),
        ('complete_evidence_file_manifest_v618.json','complete_evidence_file_manifest_v632.json'),
        (text[begin:end],replacement),
        ('Retain validated MTP2 node profile and APC-enabled serving evidence',
         'Retain unequal-lane inference evidence and the approved prospective quality gate'),
        ('complete_evidence_git_verification_v620.json','complete_evidence_git_verification_v633.json'),
        ('Every corrected-profile inference payload/source/CPU receipt and APC-enabled native-counter ',
         'Every unequal-lane inference payload/source/CPU receipt and prospective quality-decision '),
        ('Diagnostic qualification stays separate from performance, sustained MFU and quality.',
         'The valid negative screen remains separate from sustained MFU and final quality.')])
    helper.write(HERE/'native_MTP2_balanced144_112_fd_v622/commit_derivation_v633.json',dict(passed=True,derivation=proof))
