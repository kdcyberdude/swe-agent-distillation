"""Source-only append-only event retry metadata; identical frozen native C helper."""
import importlib.util
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-SFT600-cupti-event-'
spec=importlib.util.spec_from_file_location('event_retry_worker',HERE/(PREFIX+'probe-worker-v2.py'))
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
FAILURE=HERE/(PREFIX+'failure-readout-v1.json')
OLD_PREP=HERE/(PREFIX+'PREP-v1.json');OLD_PROOF=HERE/(PREFIX+'CPUproof-v1.json')


def build():
    plan=worker.read(OLD_PREP)
    original_proof=worker.read(OLD_PROOF)
    worker.require(original_proof['passed'] is True and original_proof['GPU_calls']==0
        and original_proof['CUPTI_API_calls']==0,'Reuse unchanged native helper/API compile and pure-C proof')
    for name,digest in original_proof['source_sha256'].items():
        worker.require(worker.sha(name)==digest,'Frozen v1 source/compiler/math changed')
    worker.require(worker.sha(OLD_PREP)==original_proof['PREP_sha256'],'Frozen v1 PREP/source history')
    failure=worker.read(FAILURE)
    worker.require(failure['reason']=='gpu_memory_limit' and failure['exit_code']==1
        and failure['retry_resource_decision']['maximum_observed_increment_MiB']==504
        and all(row['event_file']['bytes']==0 for row in failure['ranks']),
        'Retained actual startup memory evidence')
    sources=dict(plan['source_sha256'])
    for suffix in ('PREP-v1.json','CPUproof-v1.json','failure-readout-v1.json',
            'probe-worker-v2.py','probe-controller-v2.py','root-v2.py','PREP-build-v2.py','CPUproof-v2.py'):
        path=HERE/(PREFIX+suffix);sources[str(path)]=worker.sha(path)
    return dict(plan,schema='baseline32k_CUPTI_event_clock_probe_PREP_v2',
        job_label='baseline32k-SFT600-cupti-event-clock-probe-v2',cost=worker.COST,source_sha256=sources,
        resource_retry=dict(retained_actual_failure=dict(path=str(FAILURE),sha256=worker.sha(FAILURE)),
            context_startup_observed_incremental_MiB=[391,504],new_incremental_cap_MiB=1024,
            helper_C_math_API_scope_unchanged=True,cleanup='Flag TERM/INT; kill all owned children first;2s shared reap;atomic summary'),
        reused_native_CPUproof=dict(path=str(OLD_PROOF),sha256=worker.sha(OLD_PROOF)))


if __name__=='__main__':print('Default-off held source producer; CPUproof owns new PREP.')
