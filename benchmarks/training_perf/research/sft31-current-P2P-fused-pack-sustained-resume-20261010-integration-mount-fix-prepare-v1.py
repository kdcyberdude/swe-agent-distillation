"""Held source-only mount successor; no admission, queue or payload access."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-mount-fix-'
OLD = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-render-fix-'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value)
    return value


worker = load(HERE / (PREFIX + 'worker-v1.py'), 'held_mount_successor_worker')


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def write_ledger():
    path = HERE / (PREFIX + 'ledger-v1.json')
    old = worker._mount_pinned(worker._mount_refs['old_ledger'])
    fresh = worker._mount_pinned(worker._mount_refs['fresh_root_fullhash'])
    value = {**old, 'checkpoint_identity': {**old['checkpoint_identity'], 'stat': fresh['current_stat']}}
    if path.exists(): worker.require(worker.read(path) == value, 'Immutable mount ledger successor')
    else: worker.write(path, value)
    return path


def build(mode, proof=None):
    old_path = HERE / (OLD + f'prepare-{mode}-v2.json')
    expected = {'integration': 'e87a1a41509fda2196f89914334989e7143b574abc1143c508a9f5f2befeb4f7',
                'sustained': '766d32d36ceaea70a43ddb059b04721295bc1dcf64bfc6481e99801e6ed0b16f'}
    worker.require(ref(old_path)['sha256'] == expected[mode], 'Frozen actual V2 held packet')
    plan = deepcopy(worker.read(old_path))
    refs = {**deepcopy(worker._mount_refs), 'new_ledger': ref(HERE / (PREFIX + 'ledger-v1.json'))}
    plan['checkpoint_mount_prerequisites'] = refs
    plan['checkpoint_identity'] = worker.read(refs['new_ledger']['path'])['checkpoint_identity']
    worker.validate_mount_transition(plan)
    label = 'sft31_current_P2P_fused_pack_' + mode + '_mount_fix_resume_20261010_v1'
    plan.update(schema='default_off_continuous_combined_mount_successor_v1',
                prepared_utc=datetime.now(timezone.utc).isoformat(), job_label=label)
    plan['declared_earned_field_changes'] = sorted(worker.EARNED_FIELD_CHANGES)
    plan['source_check'].update(passed=proof is not None, proof=proof)
    plan['source_preparation_verification']['proof'] = proof
    command = [str(worker.ROOT / 'benchmarks/.venv/bin/python'), str(HERE / (PREFIX + 'controller-v1.py')),
               '--run', '--plan', str(worker.APS[mode]), '--output', '{output}']
    plan['future_queue_schema'].update(label=label, command=command)
    plan['held_commands']['controller'] = command
    plan['held_commands']['child'][4] = str(worker.ENTRY)
    plan['held_commands']['child'][7] = str(worker.APS[mode])
    plan['root_binding'].update(AP_path=str(worker.APS[mode]),
        MF_path=str(HERE / (PREFIX + f'queue-manifest-{mode}-v1.json')),
        concrete_output=str(worker.ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / label / 'worker'))
    plan['root_binding']['root_review_fields']['checkpoint_mount_prerequisites'] = deepcopy(refs)
    registry = dict(plan['source_sha256'])
    for item in refs.values(): registry[item['path']] = item['sha256']
    registry[str(old_path)] = expected[mode]
    for suffix in ('worker-v1.py', 'controller-v1.py', 'prepare-v1.py', 'proof-v1.py', 'guide-v1.md'):
        item = ref(HERE / (PREFIX + suffix)); registry[item['path']] = item['sha256']
    if proof is not None: registry[proof['path']] = proof['sha256']
    plan['source_sha256'] = registry
    return plan


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--prepare', action='store_true'); args = parser.parse_args()
    if not args.prepare: print('{"default_off":true,"GPU_calls":0}'); return
    proof_path = HERE / (PREFIX + 'proof-v1.json'); proof = worker.read(proof_path)
    worker.require(proof['passed'] and all(proof['gates'].values()) and proof['framework_imports'] == proof['GPU_calls'] == 0,
                   'Completed mount and actual post-factory late-render source proof')
    for mode, path in worker.PREPS.items(): worker.write(path, build(mode, ref(proof_path)))
    print(json.dumps(dict(default_off=True, dispatch_allowed=False, packets=[str(p) for p in worker.PREPS.values()])))


if __name__ == '__main__': main()
