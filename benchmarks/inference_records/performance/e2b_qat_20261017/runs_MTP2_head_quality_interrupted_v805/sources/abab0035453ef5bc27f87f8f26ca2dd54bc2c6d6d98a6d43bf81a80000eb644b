"""Close the original full quality audit plus actual head scope and board energy."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import runpy
import shutil

from inference_adk_qat_head_startup import readback, sha

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT/'benchmarks/inference_records/performance/e2b_qat_20261017/preparation'
PREP = HERE/'quality_MTP2_head_FP32_mem96_v801'
ORIGINAL = ROOT/'benchmarks/training_perf/inference_adk_qat_quality_v2_audit.py'
ORIGINAL_SHA = '464d7e3351962f5aa7a1a943796daa51a3a5da37b8ff68e1201c07a4e7fec0cf'


def read(path):
    return json.loads(Path(path).read_text())


def derive():
    if sha(ORIGINAL) != ORIGINAL_SHA:
        raise ValueError('Original independent audit source changed')
    original = ORIGINAL.read_text(); source = original
    changes = [
        ('from inference_adk_qat_mtp2_quality_v2 import validate as validate_mtp2',
         'from inference_adk_qat_mtp2_head_quality import validate as validate_mtp2\n'
         'from inference_adk_qat_mtp2_head_quality_audit import extra_checks'),
        ("prep.name in ('quality_native_AA_v693','quality_MTP2_native_control_v692')",
         "prep.name == 'quality_MTP2_head_FP32_mem96_v801'"),
        ("        result.update(matching_MTP2_input_and_joint_witness_verified=True,actual_startup_headers=policies,",
         "        result['head_and_energy'] = extra_checks(spec, run_dir, record, job, native)\n"
         "        result.update(matching_MTP2_input_and_joint_witness_verified=True,actual_startup_headers=policies,"),
        ("'closed_audit_v705.json'", "'closed_audit_v801.json'")]
    counts = []
    for before, after in changes:
        count = source.count(before)
        if count != (2 if before == "'closed_audit_v705.json'" else 1):
            raise ValueError('Original audit replacement site changed')
        source = source.replace(before, after); counts.append(count)
    inverse = source
    for before, after in reversed(changes):
        inverse = inverse.replace(after, before)
    if inverse != original:
        raise ValueError('Undeclared independent audit change')
    ast.parse(source)
    return source, dict(original=str(ORIGINAL), original_sha256=ORIGINAL_SHA,
        exact_source_inverse=True, replacements=[dict(before=a,after=b,count=n)
        for (a,b),n in zip(changes,counts)], full_original_corpus_and_source_checks_preserved=True)


def extra_checks(spec, run_dir, record, job, native):
    from gpu_queue import UUIDS
    from inference_adk_quality_energy import bounds
    actual = read(record/'server_config.json'); command = actual['server_command']
    assert command.count('--hf-overrides') == command.count('--gpu-memory-utilization') == 1
    assert json.loads(command[command.index('--hf-overrides')+1]) == dict(
        head_dtype='float32',text_config=dict(head_dtype='float32'))
    assert actual['gpu_memory_utilization'] == float(command[command.index('--gpu-memory-utilization')+1]) == .96
    observer_sha = spec['prepared_sources_sha256']['inference_adk_qat_head_startup.py']
    final = readback(native.read_text(), observer_sha)
    startup = readback((run_dir/'performance/head_native_startup.log').read_text(), observer_sha)
    assert final == startup == read(run_dir/'performance/head_startup_readback.json')
    energy_dir = job/'whole_job_energy'; energy = read(energy_dir/'energy.json')
    raw = [json.loads(line) for line in (energy_dir/'counter_samples.jsonl').read_text().splitlines()]
    assert raw == energy['samples'] and energy['controller_completed'] is True and energy['error_type'] is None
    manifest = read(job/'job.json')
    assert energy['source_sha256'] == manifest['source_sha256'][str(ROOT/'benchmarks/training_perf/inference_adk_quality_energy.py')]
    fresh = bounds(raw,energy['start_monotonic'],energy['end_monotonic'],UUIDS)
    assert fresh['valid'] and all(energy[key] == value for key,value in fresh.items())
    assert read(run_dir/'functional/summary.json')['wall_seconds'] <= fresh['seconds'] <= read(job/'receipt.json')['wall_seconds']
    target = record/'head_startup'; target.mkdir()
    for name in ('head_native_startup.log','head_startup_readback.json'):
        shutil.copyfile(run_dir/'performance'/name, target/name)
    shutil.copytree(energy_dir,record/'whole_job_energy')
    return dict(actual_target_FP32_draft_BF16_all_six=True, startup=final,
        whole_job_energy=fresh, original_numerical_evidence_verified=True,
        head_weight_operands_BF16_verified_by_separate_both_architecture_joint_witness=True,
        production_large_geometry_numerical_qualified=False, MFU_above50_qualified=False,
        artifacts={str(path.relative_to(record)):sha(path) for directory in (target,record/'whole_job_energy')
                   for path in directory.iterdir() if path.is_file()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prep',type=Path,required=True); parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.prep != PREP:
        raise ValueError('Only the one predeclared full candidate is admitted')
    source, proof = derive()
    if (args.prep/'audit.py').read_text() != source or read(args.prep/'audit_derivation.json') != proof:
        raise ValueError('Prepared independent audit differs from its exact inverse')
    runpy.run_path(str(args.prep/'audit.py'))['run'](args.prep,args.output)
