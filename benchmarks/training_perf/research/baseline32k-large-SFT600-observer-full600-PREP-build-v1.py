"""Source/metadata-only held native600 plan, conditional on capacity closure."""
import hashlib
import json
from pathlib import Path
worker = __import__('baseline32k-large-SFT600-observer-full600-worker-v1')
HERE = Path(__file__).resolve().parent
PREFIX = 'baseline32k-large-SFT600-observer-full600-'
OUT = HERE / (PREFIX + 'PREP-v1.json')


def build():
    prep = json.loads(worker.capacity.PREP.read_text())
    prep.update(schema='baseline32k_large_SFT600_observer_full600_PREP_v1',
        job_label='baseline32k-large-SFT600-observer-full600-v1', observer=worker.OBSERVER,
        timeout_seconds=1700, default_off=True, dispatch_allowed=False,
        dispatch_hold_reasons=['Actual capacity pass, source/capture/overhead decision and fresh root all6 admission required.'])
    prep['operation'].update(optimizer_steps=None, minimum_training_seconds=600)
    prep['cost'].update(worker_seconds=1600, controller_seconds=1660)
    prep['budget_basis'] = dict(original_native_worker_seconds=1600, original_controller_seconds=1660,
        original_queue_seconds=1700, original_PM_collector_seconds=1280,
        retained_native_queue_wall_seconds=920.0049667390012, observer_overhead_known=False,
        decision='Observe the original native>=600 trajectory over one actual common600 interval, preserve straddles/coverage unknowns; no performance or quality promotion')
    names = [PREFIX + tail for tail in ('worker-v1.py','controller-v1.py','PREP-build-v1.py','CPUproof-v1.py')]
    names += ['baseline32k-large-SFT600-observer-' + tail for tail in
        ('worker-v1.py','controller-v1.py','PREP-build-v1.py','CPUproof-v1.py','PREP-v1.json','CPUproof-v1.json',
         'root-v1.py','root-CPUproof-v1.py','root-CPUproof-v1.json')]
    for name in names:
        path = HERE / name; prep['source_sha256'][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return prep


if __name__ == '__main__':
    OUT.write_text(json.dumps(build(),separators=(',',':'),allow_nan=False)+'\n')
    print(json.dumps(dict(default_off=True,dispatch_allowed=False,PREP_sha256=hashlib.sha256(OUT.read_bytes()).hexdigest())))
