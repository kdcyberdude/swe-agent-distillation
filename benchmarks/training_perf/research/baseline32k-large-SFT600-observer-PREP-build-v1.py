"""Source/metadata-only held PREP builder; never reads model or input payloads."""
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / 'baseline32k-large-SFT600-observer-PREP-v1.json'
spec = importlib.util.spec_from_file_location('held_observer_worker', HERE / 'baseline32k-large-SFT600-observer-worker-v1.py')
worker = importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)


def build():
    prep = json.loads((HERE / 'baseline32k-large-sft-sustained-PREP-v1.json').read_text())
    prep.update(schema='baseline32k_large_SFT600_observer_capacity_PREP_v1',
        job_label='baseline32k-large-SFT600-observer-capacity-v1', observer=worker.OBSERVER,
        timeout_seconds=600, default_off=True, dispatch_allowed=False)
    prep['operation'].update(optimizer_steps=1, minimum_training_seconds=0)
    prep['cost'].update(worker_seconds=580, controller_seconds=590)
    # Original allocation/CPU/RAM/source closure is inherited without re-reading
    # any model/input/checkpoint payload. This is a historical planning bound.
    prep['budget_basis'] = dict(source='baseline32k-large-sft-readout-v1.json + retained queue receipt',
        retained_queue_wall_seconds=920.0049667390012, retained_productive_seconds=676.3623629889989,
        retained_first_measured_update_seconds=225.71007330199973,
        projected_original_warmup_setup_cleanup_plus_one_update_seconds=469.3526770520021,
        observer_overhead_known=False, capacity_evidence='Historical22GiB/GPU allocation and26 CPU threads/128GiB host bound preserved',
        decision='Verify actual native first measured F/B/head/group timing coverage and bounded capture; do not certify600s or quality')
    names = ['baseline32k-large-sft-sustained-worker-v1.py', 'baseline32k-large-sft-sustained-controller-v1.py',
        'baseline32k-SFT600-observer-v1.py', 'baseline32k-inference600-observer-v1.py',
        'baseline32k-large-SFT600-observer-worker-v1.py', 'baseline32k-large-SFT600-observer-controller-v1.py',
        'baseline32k-large-SFT600-observer-PREP-build-v1.py', 'baseline32k-large-SFT600-observer-CPUproof-v1.py']
    for name in names:
        path = HERE / name
        prep['source_sha256'][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return prep


if __name__ == '__main__':
    OUT.write_text(json.dumps(build(), separators=(',', ':'), allow_nan=False) + '\n')
    print(json.dumps(dict(default_off=True, dispatch_allowed=False, PREP_sha256=hashlib.sha256(OUT.read_bytes()).hexdigest())))
