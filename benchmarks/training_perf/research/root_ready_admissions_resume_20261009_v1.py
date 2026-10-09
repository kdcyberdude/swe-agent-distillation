"""Admit frozen, bounded operation and scalar jobs after root source review."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import resource
import time

H = Path(__file__).resolve().parent


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(2**20):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def link(path):
    return {'path': str(path), 'sha256': sha(path)}


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def admit(prep_path, manifest_path, admitted_path, out_manifest, decision,
          extra=None, replacements=None):
    prep, manifest = read(prep_path), read(manifest_path)
    assert prep['default_off'] and manifest['default_off']
    assert not manifest['dispatch_allowed']
    for path, expected in prep['source_sha256'].items():
        assert Path(path).stat().st_size <= 64 * 2**20, path
        assert sha(path) == expected, path
    review_path = admitted_path.with_name(admitted_path.stem + '-root-review.json')
    write(review_path, {
        'decision': decision,
        'root_source_review': True,
        'preparation': link(prep_path),
        'held_manifest': link(manifest_path),
        'resources': manifest.get('gpus', []),
        'controlled_training_performance_or_quality_promotion': False,
        'reviewed_UTC': datetime.now(timezone.utc).isoformat(),
    })
    actual = {**prep, 'default_off': False}
    if 'dispatch_allowed' in actual:
        actual['dispatch_allowed'] = True
    if 'dispatch_admitted' in actual:
        actual['dispatch_admitted'] = True
    if 'hold_reason' in actual and 'rank_bindings' not in prep:
        actual['hold_reason'] = None
    actual['root_source_admission'] = link(review_path)
    if extra:
        actual.update(extra)
    if replacements:
        actual.update(replacements)
    pins = {**prep['source_sha256'], str(prep_path): sha(prep_path),
            str(review_path): sha(review_path)}
    for value in (extra or {}).values():
        if isinstance(value, dict) and set(value) == {'path', 'sha256'}:
            pins[value['path']] = value['sha256']
    for binding in actual.get('rank_bindings') or []:
        for key in ('result', 'job', 'receipt', 'producer_AP'):
            pins[binding[key]['path']] = binding[key]['sha256']
    actual['source_sha256'] = pins
    write(admitted_path, actual)
    manifest.update(default_off=False, dispatch_allowed=True,
                    hold_reason=None,
                    source_sha256={**pins, str(admitted_path): sha(admitted_path)})
    assert manifest['command'][manifest['command'].index('--plan') + 1] == str(admitted_path)
    if not manifest['gpus']:
        assert manifest['kind'] == 'cpu'
    write(out_manifest, manifest)
    return {'admitted_plan': link(admitted_path), 'manifest': link(out_manifest),
            'source_count': len(pins), 'decision': decision}


def main():
    resource.setrlimit(resource.RLIMIT_AS, (2**30, 2**30))
    began = time.monotonic()
    results = []
    audit = link(H / 'e2b_global_triangular_qk_independent_readout_result_resume_20261008_v1.json')
    for gpu in (1, 4):
        stem = 'e2b_global_triangular_qk_native_backward_'
        suffix = f'gpu{gpu}_resume_20261008_v1.json'
        results.append(admit(
            H / (stem + 'preparation_' + suffix),
            H / (stem + 'manifest_preparation_' + suffix),
            H / (stem + 'admitted_plan_' + suffix),
            H / (stem + 'manifest_' + suffix),
            'One-card real triangular forward/native bmm backward regression and provisional allocation-inclusive timing. '
            'Same represented fixture and independently earned QK reference reused. '
            'Disjoint GPU1/GPU4 numerical runs; no controlled E2E speed or current-training provenance claim.',
            extra={'qualified_QK_audit': audit}))
    stem = 'e2b_global_triangular_qk_vjp_readout_'
    suffix = 'resume_20261008_v1.json'
    results.append(admit(
        H / (stem + 'preparation_' + suffix),
        H / (stem + 'manifest_preparation_' + suffix),
        H / (stem + 'admitted_plan_' + suffix),
        H / (stem + 'manifest_' + suffix),
        'CPU audit of retained full-frame outputs and actual frozen sources on both architectures; no saved F64 reread.'))
    stem = 'sft31-complete-update-bottleneck-resume-20261009-'
    prep_path = H / (stem + 'preparation-v1.json')
    prep = read(prep_path)
    bindings = []
    for rank in range(6):
        job_path = Path(prep['rank_jobs'][rank]) / 'job.json'
        job = read(job_path)
        bindings.append({'rank': rank, 'result': link(prep['rank_results'][rank]),
                         'job': link(job_path),
                         'receipt': link(job_path.with_name('receipt.json')),
                         'producer_AP': link(job['command'][job['command'].index('--plan') + 1])})
        assert read(job_path.with_name('receipt.json'))['exit_code'] == 0
    results.append(admit(
        prep_path, H / (stem + 'manifest-v1.json'),
        H / (stem + 'admitted-plan-v1.json'), H / (stem + 'manifest-admitted-v1.json'),
        'Six C0 scalar profile analysis; reuse mixed v4/v5 outputs. Preserve failed attribution gates '
        'and overlapping interval scope; actual collective bytes remain unknown.',
        replacements={'rank_bindings': bindings}))
    write(H / 'root-ready-admissions-resume-20261009-result-v1.json',
          {'admissions': results, 'seconds': time.monotonic() - began})
    print(json.dumps(results))


if __name__ == '__main__':
    main()
