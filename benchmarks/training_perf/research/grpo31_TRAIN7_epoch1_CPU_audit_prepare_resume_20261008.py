"""Prospective original epoch1 audit binding; no future outcome reads."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = 'grpo31-TRAIN7-independent-epoch1-resume-20261008'
PINS = {'root-source-admission-v1.json': '298d8b1f5a246083c00218abbb5011e7d7e760a5e40fd6d0a56705e24905ed95',
    'manifest-v2.json': 'e6a6a6a8ff28be9118821c83160a0f41df5fef9fcae48669d4a513c92d4b195c',
    'admitted-plan-v3.json': 'cfa092a25dfdbabcb64bf703d139e01219f2eff294f668d58b525891a380ee59'}


def link(path):
    with path.open('rb') as stream: value = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(path=str(path), sha256=value)


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True); stream.write('\n')
    return link(path)


def prepare():
    held = HERE / (PREFIX + '-readout-audit-preparation-v4.json')
    plan = json.loads(held.read_text())
    for key, suffix in [('root_source_admission', 'root-source-admission-v1.json'),
        ('GPU_manifest', 'manifest-v2.json'), ('GPU_admitted_plan', 'admitted-plan-v3.json')]:
        item = link(HERE / (PREFIX + '-' + suffix))
        if item['sha256'] != PINS[suffix]: raise ValueError('Exact root frozen epoch1 metadata changed')
        plan[key] = item
    plan['source_sha256'] = {**plan['source_sha256'], held.as_posix(): link(held)['sha256'],
        **{plan[key]['path']: plan[key]['sha256'] for key in ('root_source_admission', 'GPU_manifest', 'GPU_admitted_plan')}}
    actual = HERE / (PREFIX + '-readout-audit-admitted-plan-v5.json')
    output = HERE / (PREFIX + '-readout-audit-result-v1.json')
    binding = write(HERE / (PREFIX + '-CPU-audit-root-binding-preparation-v1.json'), plan)
    manifest = dict(label='grpo31_TRAIN7_fastapi13786_epoch1_CPU_audit_resume_20261008_v1',
        kind='cpu', gpus=[], cpu_threads=1, worker_threads=1, max_ram_gib=.65, timeout_seconds=120,
        command=['/usr/bin/python3', plan['reader']['path'], '--run', '--mode', 'audit', '--epoch', '1',
            '--plan', str(actual), '--output', str(output)], environment={}, source_sha256=plan['source_sha256'],
        default_off=True, dispatch_allowed=False, root_authorized_once=False,
        decision='Original strict audit only after genuine epoch1 GPU CLOSED0; source/archive/lifetimes/owners/actual complete episodes and earned pending suffix. No new density math, rollout, optimizer or quality claim.')
    mf = write(HERE / (PREFIX + '-CPU-audit-manifest-preparation-v1.json'), manifest)
    return dict(binding_preparation=binding, manifest_preparation=mf,
        actual_CPU_plan_path=str(actual), actual_output_path=str(output), future_outcome_reads=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--prepare', action='store_true'); args = parser.parse_args()
    if args.prepare: print(json.dumps(prepare())); return
    print('DEFAULT_OFF')


if __name__ == '__main__': main()
