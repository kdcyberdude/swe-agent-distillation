"""Held V3 scope-loader successor; frozen mount identities and workload exact."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-scope-fix-'
OLD = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-mount-fix-'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


worker = load(HERE / (PREFIX + 'worker-v3.py'), 'held_scope_V3_worker')


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def build(mode, proof=None):
    path = HERE / (OLD + f'prepare-{mode}-v2.json')
    expected = {'integration':'463ab9e905a8927d782e042f575cd3a859bb9138bf13ca0666339179cdfa7ff5',
                'sustained':'087fcf95dc697837e5cc4797ee03ee34cabcb65a7e0a9e5223b5a7717f16d5ee'}
    worker.require(ref(path)['sha256'] == expected[mode], 'Frozen failed actual mount V2 held packet')
    plan = deepcopy(worker.read(path))
    worker.validate_mount_transition(plan)
    label = 'sft31_current_P2P_fused_pack_' + mode + '_scope_fix_resume_20261010_v3'
    plan.update(schema='default_off_continuous_combined_scope_successor_v3',
                prepared_utc=datetime.now(timezone.utc).isoformat(), job_label=label)
    plan['source_check'].update(passed=proof is not None, proof=proof)
    plan['source_preparation_verification']['proof'] = proof
    command = [str(worker.ROOT / 'benchmarks/.venv/bin/python'), str(HERE / (PREFIX + 'controller-v3.py')),
               '--run', '--plan', str(worker.APS[mode]), '--output', '{output}']
    plan['future_queue_schema'].update(label=label, command=command)
    plan['held_commands']['controller'] = command
    plan['held_commands']['child'][4] = str(worker.ENTRY)
    plan['held_commands']['child'][7] = str(worker.APS[mode])
    plan['root_binding'].update(AP_path=str(worker.APS[mode]),
        MF_path=str(HERE / (PREFIX + f'queue-manifest-{mode}-v3.json')),
        concrete_output=str(worker.ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / label / 'worker'))
    registry = dict(plan['source_sha256'])
    registry[str(path)] = expected[mode]
    for suffix in ('worker-v3.py', 'controller-v3.py', 'prepare-v3.py', 'proof-v3.py', 'guide-v3.md'):
        item = ref(HERE / (PREFIX + suffix)); registry[item['path']] = item['sha256']
    if proof is not None: registry[proof['path']] = proof['sha256']
    plan['source_sha256'] = registry
    return plan


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--prepare', action='store_true'); args = parser.parse_args()
    if not args.prepare: print('{"default_off":true,"GPU_calls":0}'); return
    path = HERE / (PREFIX + 'proof-v3.json'); proof = worker.read(path)
    worker.require(proof['passed'] and all(proof['gates'].values()) and proof['framework_imports'] == proof['GPU_calls'] == 0,
                   'Concrete nested factory scope callbacks and late-render source proof')
    for mode, target in worker.PREPS.items():
        worker.require(not target.exists(), 'Immutable held scope V3 preparation')
        worker.write(target, build(mode, ref(path)))
    print(json.dumps(dict(default_off=True, dispatch_allowed=False, packets=[str(p) for p in worker.PREPS.values()])))


if __name__ == '__main__': main()
