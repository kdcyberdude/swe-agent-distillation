"""Default-off original root admission route for the measured-context event retry."""
import importlib.util
from pathlib import Path
from types import FunctionType

HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-SFT600-cupti-event-'
def load(suffix,tag):
    spec=importlib.util.spec_from_file_location(tag,HERE/(PREFIX+suffix))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
worker=load('probe-worker-v2.py','root_event_worker2')
old=load('root-v1.py','frozen_event_root1')
REVIEW=HERE/(PREFIX+'root-review-v2.json');MANIFEST=HERE/(PREFIX+'manifest-v2.json')
PROOF=HERE/(PREFIX+'CPUproof-v2.json')
scope=dict(vars(old),worker=worker,REVIEW=REVIEW,MANIFEST=MANIFEST,PROOF=PROOF,
    __file__=__file__,__doc__=__doc__)
manifest=worker.private(old.manifest,[("'probe-controller-v1.py'","'probe-controller-v2.py'"),
    ('max_gpu_memory_mib={str(i):256','max_gpu_memory_mib={str(i):1024')],scope)
current_gate=FunctionType(old.current_gate.__code__,scope,'current_gate')
admit=worker.private(old.admit,[("'probe-worker-v1.py','probe-controller-v1.py','root-v1.py','CPUproof-v1.py'",
    "'probe-worker-v2.py','probe-controller-v2.py','root-v2.py','CPUproof-v2.py'"),
    ("'baseline32k_CUPTI_event_clock_root_review_v1'","'baseline32k_CUPTI_event_clock_root_review_v2'")],
    dict(scope,manifest=manifest,current_gate=current_gate))
scope.update(manifest=manifest,current_gate=current_gate,admit=admit)
main=FunctionType(old.main.__code__,scope,'main')


if __name__=='__main__':main()
