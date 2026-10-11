"""Default-off candidate-only preparation from closed native stage evidence."""
import argparse
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-large-attention-fused-direct-delta-'
spec=importlib.util.spec_from_file_location('_direct_delta_prep_worker',HERE/(PREFIX+'worker-v1.py'))
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)


def ref(path):return dict(path=str(path),sha256=worker.sha(path))


def build(*,include_proof=True):
    plan=worker.read(HERE/'baseline32k-large-attention-fused-op-integration-PREP-v1.json')
    report_path=HERE/'baseline32k-large-attention-sparse-stage-readout-v1.json';report=worker.read(report_path)
    manifest=worker.read(report['manifest']['path'])
    additions=[HERE/(PREFIX+n) for n in ('operation-v1.py','worker-v1.py','controller-v1.py','PREP-build-v1.py','CPUproof-v1.py')]
    additions += [report_path,Path(report['manifest']['path']),Path(report['queue_receipt']['path']),
        Path(report['actual_job']['path']),Path(report['actual_launch']['path']),Path(report['actual_packet']['path']),
        Path(report['operation_result']['path']),Path(report['worker_result']['path']),Path(report['controller_summary']['path']),
        HERE/'baseline32k-large-attention-sparse-stage-readout-v1.py',
        HERE/'baseline32k-large-attention-sparse-stage-analysis-v1.py',
        HERE/'baseline32k-large-attention-sparse-stage-analysis-PREP-v1.json',
        HERE/'baseline32k-large-attention-sparse-stage-analysis-v1.json']
    additions += [HERE/('baseline32k-large-attention-sparse-stage-'+n) for n in
        ('operation-v1.py','worker-v1.py','controller-v1.py','CPUproof-v1.py','CPUproof-v1.json','PREP-v1.json')]
    baseline=dict(readout=ref(report_path),manifest=report['manifest'],payload=report['payload'],
        payload_stable_stat=worker.stable_stat(Path(report['payload']['path'])),
        gKV_fields=manifest['retained_native_KV'],gQ_samples=[dict(head=r['head'],position=r['position'],
            tensor=r['tensors']['native_gQ']) for r in manifest['rows'] if r['phase']=='backward'])
    plan.update(job_label='baseline32k-large-attention-fused-direct-delta1924-AD102-v1',
        direct_delta_contract=worker.operation.CONTRACT,native_VJP_baseline=baseline,
        policy=worker.operation.POLICY,cost=worker.operation.LIMITS,execution=worker.EXECUTION,timeout_seconds=45,
        source_sha256={**plan['source_sha256'],**{str(p):worker.sha(p) for p in additions}},
        decision='One unchanged fused wholeVJP against already earned native BF16 gK/gV and sparse gQ outputs. No native/FP32 reference rerun. Retain direct deltas/outliers and shared native failures without numerical/training/performance promotion.')
    if include_proof:
        proof_path=HERE/(PREFIX+'CPUproof-v1.json');proof=worker.read(proof_path)
        worker.require(proof['passed'] and proof['GPU_calls']==0 and proof['framework_imports']==0,
            'Actual bounded source/public-interface proof')
        plan['source_sha256'][str(proof_path)]=worker.sha(proof_path)
        plan['source_proof']={**plan['source_proof'],str(proof_path):worker.sha(proof_path)}
    worker.validate_plan(plan,dict(plan,default_off=False,dispatch_allowed=True,
        root_admission=dict(review={},attempt_id='0'*32,admitted=True)))
    return plan


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',action='store_true')
    if parser.parse_args().prepare:
        worker.write(worker.PREP,build())
        print(json.dumps(dict(path=str(worker.PREP),sha256=worker.sha(worker.PREP),default_off=True,
            source_count=len(worker.read(worker.PREP)['source_sha256']),GPU_calls=0,fixture_payload_reads=0)))
    else:print('{"default_off":true,"GPU_calls":0,"fixture_payload_reads":0}')
