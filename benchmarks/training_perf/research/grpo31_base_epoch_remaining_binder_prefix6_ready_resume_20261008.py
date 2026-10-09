"""Default-off complete-K6 late binding after root earns seed5 CURRENT."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import time

import grpo31_base_epoch_remaining_binder_v2_resume_20261008 as binder

HERE = Path(__file__).resolve().parent


def pinned(name, digest):
    if not isinstance(digest, str) or len(digest) != 64 or any(character not in '0123456789abcdef' for character in digest):
        raise ValueError('Concrete actual root-provided SHA256 required')
    path = HERE / name
    with path.open('rb') as stream: actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual != digest: raise ValueError('Actual root-earned artifact changed: ' + name)
    return {'path': str(path), 'sha256': digest}


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--export-sha256'); parser.add_argument('--export-root-admission-sha256'); args = parser.parse_args()
    if not args.prepare:
        if args.export_sha256 or args.export_root_admission_sha256: raise ValueError('Explicit preparation required')
        print('{"status":"DEFAULT_OFF","future_outcome_reads":0,"GPU_calls":0}'); return
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3)); started = time.monotonic()
    prior = pinned('grpo31-base-remaining-prefix5-resume-20261008-result-v2.json',
        'd53f96c3b3978676c71f62ddcc5dc6e76db22aa6f810917ae60282f297a92fb2')
    prior['source_admission'] = pinned('grpo31-base-remaining-prefix5-resume-20261008-root-source-admission-v2.json',
        'aff7c0c68e90c64df644f313158862b60c4a7a5f74b80ceafaae68362ee364e1')
    export = pinned('grpo31-base-epoch-group-seed5-resume-20261008-case-CURRENT-result-v3.json', args.export_sha256)
    export['source_admission'] = pinned('grpo31-base-epoch-group-seed5-resume-20261008-root-source-admission-v2.json', args.export_root_admission_sha256)
    group = json.loads(Path(prior['path']).read_text()); current = json.loads(Path(export['path']).read_text())
    if current['attempt_index'] != 5 or current['seed'] != 2026092905:
        raise ValueError('Only prespecified original actual seed5 CURRENT export')
    preparation = HERE / 'grpo31-base-remaining-prefix6-resume-20261008-preparation-v2.json'
    spec = json.loads(preparation.read_text()); exports = group['export_bindings'] + [export]
    spec.update(exports=exports, prior_partial_group=prior, root_source_admission=dict(prior['source_admission']))
    binder.prepared(6)['prefix_gate'](spec)
    result = json.loads((HERE / 'grpo31-base-remaining-prefix5-resume-20261008-root-binding-ready-v1.json').read_text())
    result.update(schema='grpo31_BASE_prefix6_actual_earned_binding_ready_v1',
        preparation={'path': str(preparation), 'sha256': hashlib.sha256(preparation.read_bytes()).hexdigest()},
        late_bindings={'exports': exports, 'prior_partial_group': prior},
        earned_rewards_read_from_actual_episode_fields=[row['reward'] for row in group['episodes']] + [current['episode']['reward']],
        command_after_root_seal=spec['command'],
        root_seal_required='Root alone adds new source admission, seals actual-plan-v3/source closure and runs original complete6 binder to fresh result-v2. Exact original records/population variance retained; no optimizer/restore/quality admission.',
        CPU_source_helper={'path': str(Path(__file__).resolve()), 'sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        CPU_preparation_seconds=time.monotonic() - started)
    output = HERE / 'grpo31-base-remaining-prefix6-resume-20261008-root-binding-ready-v1.json'
    with output.open('x') as stream: stream.write(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'path': str(output), 'sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
        'actual_original_prefix_gate': 'PASS', 'earned_rewards': result['earned_rewards_read_from_actual_episode_fields']}, indent=2))


if __name__ == '__main__': main()
