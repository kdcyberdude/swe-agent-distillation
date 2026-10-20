"""Finish job pinning after a retained builder-reference failure; never redo setup."""
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
PREP = BASE/'preparation/native_MTP2_graphnode_nsys5_fd_v608'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path,value):
    with path.open('x') as stream:stream.write(json.dumps(value,indent=2)+'\n')


if __name__ == '__main__':
    prior = BASE/'preparation/native_MTP2_P32768_CG640_mem97_wm3_fd_v502_cache'
    original = read(prior/'job.json')
    spec = read(PREP/'run_spec.json')
    prepared = Path(spec['prepared'])
    assert not (PREP/'job.json').exists()
    assert read(prior/'closed_audit_v502_cache.json')['valid_short_screen']
    assert read(prior/'per_gpu_work_v502_cache.json')['passed']
    assert all(sha(Path(path))==digest for path,digest in original['source_sha256'].items())
    assert all(sha(prepared/name)==sha(PREP/'prepared_sources'/name)==digest
               for name,digest in spec['prepared_sources_sha256'].items())
    proof = read(PREP/'CPU_preparation.json')
    assert proof['configuration_exact_inverse'] and proof['Docker_bind_exact_inverse']
    for name in ('CPU_node_reader_admission.json','CPU_profile_window_admission.json'):
        assert read(PREP/name)['passed']
    write(PREP/'preparation_failure_v608.json',dict(
        failed_builder=str(BASE/'preparation/prepare_native_MTP2_graphnode_v608.py'),
        failed_builder_sha256=sha(BASE/'preparation/prepare_native_MTP2_graphnode_v608.py'),
        error='FileNotFoundError: preparation/derive_recorded_profile_v608.py',
        cause='Global version substitution also changed the inherited derivation-driver reference.',
        stage='Final job source pinning; frozen source/config/binding checks completed. No job was created or GPU submitted.',
        remedy='This separate finalizer pins the real unchanged derive_recorded_profile_v606.py, '
               'validates all original/frozen sources, and creates the missing job without rerunning or overwriting preparation.'))
    write(PREP/'CPU_MTP2_profile_entry.json',dict(passed=True,regressions=1,
        test='test_only_native_delegate_differs_from_tested_window_entry',
        observed_result='Ran1testin0.001s;OK',
        scope='Original tested window entry AST restored by changing only native delegate MTP2->MTP4; installer identity preserved.'))
    sources = [Path(__file__), BASE/'preparation/derive_MTP2_profile_v608.py',
        BASE/'preparation/prepare_native_MTP2_graphnode_v608.py',
        BASE/'preparation/derive_recorded_profile_v606.py',
        BASE/'preparation/recorded_profile_window_v605/CPU_admission.json',
        BASE/'preparation/current_best_graphnode_v595/builder_derivation_v608.json',
        *[path for path in PREP.rglob('*') if path.is_file()],
        *[ROOT/'benchmarks/training_perf'/name for name in (
            'inference_adk_qat_profile_window.py','test_inference_adk_qat_profile_window.py',
            'inference_adk_qat_profile_mtp2.py','test_inference_adk_qat_profile_mtp2.py',
            'inference_adk_qat_nsys_nodes.py','test_inference_adk_qat_nsys_nodes.py')]]
    contract = read(PREP/'contract.json')
    job = deepcopy(original)
    job.update(label='adk-e2b-qat-current-MTP2-node-nsys5-fd4096-20261020-v608',kind='diagnostic',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),
                 str(ROOT/'benchmarks/training_perf/inference_adk_qat_profile_mtp2.py'),
                 '--spec',str(PREP/'run_spec.json'),'--output','{output}'],
        source_sha256={**original['source_sha256'],**{str(path):sha(path) for path in sources}},
        decision=contract['decision']+contract['policy']+contract['cost_and_limits'])
    write(PREP/'job.json',job)
    print(json.dumps(dict(prepared=True,source_pins=len(job['source_sha256']),
        unchanged_frozen_bytes_verified=True,GPU_enqueued=False)))
