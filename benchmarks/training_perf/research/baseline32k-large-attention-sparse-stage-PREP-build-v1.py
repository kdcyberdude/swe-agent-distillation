"""Default-off preparation from earned historical inputs and rejected accuracy."""
import argparse
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-large-attention-sparse-stage-'
spec=importlib.util.spec_from_file_location('stage_prep_worker',HERE/(PREFIX+'worker-v1.py'))
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)


def build():
    plan=worker.read(HERE/'baseline32k-large-attention-fused-op-integration-PREP-v1.json')
    report=HERE/'baseline32k-large-attention-fused-op-integration-readout-v1.json'
    failed=worker.read(report)
    worker.require(failed['closed'] and failed['actual_queue_exit_code']==0
        and failed['status']=='diagnostic_failed' and failed['unchanged_FW_dQ_exact'],
        'Actual shared failure earned before this source-only diagnostic')
    proof_path=HERE/(PREFIX+'CPUproof-v1.json');proof=worker.read(proof_path)
    worker.require(proof['passed'] and proof['GPU_calls']==0 and proof['framework_imports']==0,
        'Actual source-only inverse/interface proof')
    additions=[HERE/(PREFIX+name) for name in ('operation-v1.py','worker-v1.py','controller-v1.py',
        'PREP-build-v1.py','CPUproof-v1.py','CPUproof-v1.json')]
    additions+=[report,HERE/'baseline32k-large-attention-sparse-reference-PREP-v1.json',
        HERE/'baseline32k-large-attention-sparse-reference-v1.py',
        HERE/'baseline32k-large-attention-sparse-reference-v2.py',
        HERE/'baseline32k-large-attention-sparse-reference-v2.json',
        HERE/'baseline32k-large-attention-sparse-reference-failure-v1.json',
        HERE/'baseline32k-large-attention-sparse-reference-failure-v2.json']
    plan.update(job_label='baseline32k-large-attention-sparse-stage1924-AD102-v1',
        stage_scope='native_sparse_stage_diagnostic',native_sparse_stage_capture=worker.operation.CAPTURE,
        policy=worker.operation.POLICY,cost=worker.operation.LIMITS,execution=worker.EXECUTION,timeout_seconds=45,
        source_sha256={**plan['source_sha256'],**{str(p):worker.sha(p) for p in additions}},
        source_proof={**plan['source_proof'],str(proof_path):worker.sha(proof_path)},
        decision='Locate shared logits/softmax, probability split, dP/delta/dS or final reduction errors at earned outliers. One normal native FW+VJP; no training recapture, oracle recomputation, timing or quality promotion.')
    worker.write(worker.PREP,plan)
    print(json.dumps(dict(path=str(worker.PREP),sha256=worker.sha(worker.PREP),default_off=True,
        source_count=len(plan['source_sha256']),GPU_calls=0,fixture_payload_reads=0)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',action='store_true')
    if parser.parse_args().prepare:build()
    else:print('{"default_off":true,"GPU_calls":0,"fixture_payload_reads":0}')
