"""Held retry from actual masked full tile and supervised tail; no payload reads."""
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-large-attention-fused-op-'
spec=importlib.util.spec_from_file_location('actual_numerical_retry_worker',HERE/(PREFIX+'numerical-worker-v2.py'))
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)


def build(include_proof=True):
    old_path=HERE/(PREFIX+'numerical-PREP-v1.json');old=worker.read(old_path)
    bits_path=HERE/(PREFIX+'fixture-bit-statistics-v1.json');bits=worker.read(bits_path)
    first=worker.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-attention-fused-op-numerical-AD102-v1'
    receipt=worker.read(first/'receipt.json');failure=worker.read(first/'worker/worker.result.json')
    worker.require(receipt['exit_code']==1 and receipt['finished_utc'] and failure['passed'] is False
        and failure['error']=='ValueError: Actual nonzero incoming/q/dS required for a meaningful gradient screen'
        and not failure['completed_cases'] and bits['fixture_manifest']==old['fixture_manifest'],
        'Actual first guard failure, unchanged retained operands, no kernel result inferred')
    witness=worker.read(Path(old['fixture_manifest']['path']))
    input_path=Path(witness['input_source'])
    worker.require(input_path.stat().st_size<=4*2**20
        and worker.sha(input_path)==witness['input_source_sha256']==old['source_sha256'][str(input_path)],
        'Bounded original source/target mask; no changed examples')
    data=json.loads(input_path.read_text());example=data['examples'][2]
    worker.require(len(example['input_ids'])==32212 and example['loss_start']==32165
        and example['target_tokens']==47 and len(example['input_ids'])-example['loss_start']==47,
        'Actual47 supervised hidden positions32164..32210, within tail and after full tile')
    sources=dict(old['source_sha256'])
    references=[old_path,bits_path,input_path,first/'receipt.json',first/'worker/summary.json',
        first/'worker/worker.result.json',first/'job.json',first/'launch.json']
    references += [HERE/(PREFIX+n) for n in ('fixture-bit-statistics-v1.py','numerical-worker-v2.py',
        'numerical-controller-v2.py','numerical-PREP-build-v3.py','numerical-CPUproof-v2.py')]
    for path in references:sources[str(path)]=worker.sha(path)
    prepared=dict(old,job_label='baseline32k-large-attention-fused-op-numerical-AD102-v2',
        source_sha256=sources,execution=worker.EXECUTION,case_roles=worker.ROLES,
        actual_fixture_bit_statistics=dict(path=str(bits_path),sha256=worker.sha(bits_path)),
        supervision_scope=dict(rank=2,T=32212,loss_start=32165,target_tokens=47,
            supervised_hidden_start=32164,supervised_hidden_end_inclusive=32210,
            full256_supervised_rows=0,tail_supervised_rows=47),
        first_numerical_failure=dict(path=str(first/'receipt.json'),sha256=worker.sha(first/'receipt.json')),
        zero_case_qualifies_general_VJP=False,nonzero_tail_required_for_general_screen=True,
        operand_payloads_reread_in_this_preparation=False)
    if include_proof:
        path=HERE/(PREFIX+'numerical-CPUproof-v2.json');proof=worker.read(path)
        worker.require(proof['passed'] and proof['GPU_calls']==proof['framework_imports']==0
            and all(worker.sha(p)==d for p,d in proof['source_sha256'].items()), 'Exact retry source/interface proof')
        prepared['source_proof']={**old['source_proof'],str(path):worker.sha(path)}
    return prepared


if __name__=='__main__':
    print('{"default_off":true,"GPU_calls":0,"fixture_payload_reads":0}')
