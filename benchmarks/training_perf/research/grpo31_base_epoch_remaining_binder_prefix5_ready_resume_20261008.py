"""Default-off concrete prefix5 root binding from the earned seed4 CURRENT export."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import resource
import time

import grpo31_base_epoch_remaining_binder_v2_resume_20261008 as binder

HERE = Path(__file__).resolve().parent


def pinned(name, digest):
    path = HERE / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('Actual root-earned artifact changed: ' + name)
    return {'path': str(path), 'sha256': digest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true'); args = parser.parse_args()
    if not args.prepare:
        print('{"status":"DEFAULT_OFF","future_outcome_reads":0,"GPU_calls":0}'); return
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
    started = time.monotonic()
    prior = pinned('grpo31-base-remaining-prefix4-resume-20261008-result-v2.json',
        '8ea85d9745f923995b62583567682fa878af1f8368ebc7449f713e0b1a7c8dc0')
    prior['source_admission'] = pinned('grpo31-base-remaining-prefix4-resume-20261008-root-source-admission-v2.json',
        'e8cfedd13bf8820b8962d4ad319fdc3c95190f2b3838b63c377d272f989d8e7d')
    export = pinned('grpo31-base-epoch-group-seed4-resume-20261008-case-CURRENT-result-v3.json',
        'd301bbd12bcf9dd61ec3359ea617fb49338171ed0138dc2ca06d267ed5225be2')
    export['source_admission'] = pinned('grpo31-base-epoch-group-seed4-resume-20261008-root-source-admission-v2.json',
        '77df9f9f4d7072c063e1c2ab245d1c98656f0eb54c9065875262c416f7de9c01')
    group = json.loads(Path(prior['path']).read_text())
    current = json.loads(Path(export['path']).read_text())
    if current['attempt_index'] != 4 or current['seed'] != 2026092904:
        raise ValueError('Prespecified original actual seed4 export required')
    preparation = HERE / 'grpo31-base-remaining-prefix5-resume-20261008-preparation-v2.json'
    spec = json.loads(preparation.read_text())
    exports = group['export_bindings'] + [export]
    spec.update(exports=exports, prior_partial_group=prior,
        root_source_admission=copy.deepcopy(prior['source_admission']))
    binder.prepared(5)['prefix_gate'](spec)
    previous = json.loads((HERE / 'grpo31-base-remaining-prefix4-resume-20261008-root-binding-ready-v1.json').read_text())
    previous.update(schema='grpo31_BASE_prefix5_actual_earned_binding_ready_v1',
        preparation={'path': str(preparation), 'sha256': hashlib.sha256(preparation.read_bytes()).hexdigest()},
        late_bindings={'exports': exports, 'prior_partial_group': prior},
        earned_rewards_read_from_actual_episode_fields=[row['reward'] for row in group['episodes']] + [current['episode']['reward']],
        command_after_root_seal=spec['command'],
        root_seal_required='Root alone adds the new root source admission, seals actual-plan-v3/source closure and runs the frozen original binder to fresh prefix5 result-v2. No export rerun.',
        CPU_source_helper={'path': str(Path(__file__).resolve()), 'sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        CPU_preparation_seconds=time.monotonic() - started)
    output = HERE / 'grpo31-base-remaining-prefix5-resume-20261008-root-binding-ready-v1.json'
    with output.open('x') as stream: stream.write(json.dumps(previous, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'path': str(output), 'sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
        'actual_original_prefix_gate': 'PASS', 'earned_rewards': previous['earned_rewards_read_from_actual_episode_fields']}, indent=2))


if __name__ == '__main__': main()
