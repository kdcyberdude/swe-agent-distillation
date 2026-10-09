"""Root admission of the reviewed current-QK and original TRAIN25 packets."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import resource

H = Path(__file__).resolve().parent
R = H.parents[2]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(2**20):
            digest.update(block)
    return digest.hexdigest()


def link(path):
    return {'path': str(path), 'sha256': sha(path)}


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def main(which):
    resource.setrlimit(resource.RLIMIT_AS, (3*2**30, 3*2**30))
    if which == 'all8':
        stem = 'e2b_global_triangular_qk_current_all8_'
        prep_path = H / (stem+'preparation_resume_20261008_v1.json')
        held = H / (stem+'manifest_preparation_resume_20261008_v1.json')
        ap_path = H / (stem+'admitted_plan_resume_20261008_v1.json')
        mf_path = H / (stem+'manifest_resume_20261008_v1.json')
        decision = ('All8 actual current QK arithmetic check: reuse the independently earned head0 FP64 reference; '
                    'compute at most seven new references, stop first candidate strict failure, original tolerances. '
                    'One GPU1, 1 CPU/math thread, 16GiB host, 12GiB GPU, 180/210s, retained<=6GiB. '
                    'May overlap disjoint GPU0 collection; timings diagnostic. No full-attention VJP or training promotion.')
    else:
        stem = 'e2b-next-TRAIN25-resume-20261008-'
        prep_path = H / (stem+'preparation-v2.json')
        held = H / (stem+'manifest-preparation-v2.json')
        ap_path = H / (stem+'admitted-plan-v2.json')
        mf_path = H / (stem+'manifest-v2.json')
        decision = ('Fresh original TRAIN25 fastapi_14361 K6 collection after exact reset and 24 source fixtures. '
                    'Preserve seeds731731..736, denominator6, 8 steps/120s/512 output/32768 context, original q/masks, '
                    'SUMMARY/grader/initial policy/zero-variance skip and learner8192 guard. '
                    'GPU0, 5 CPU/math2, 64GiB host, 30000MiB added GPU, 1200/1290/1320s. '
                    'No optimizer or qualified complete-cycle claim; overlapping diagnostic jobs cannot supply controlled timings.')
    prep = json.loads(prep_path.read_text())
    manifest = json.loads(held.read_text())
    assert prep['default_off'] and not manifest['dispatch_allowed']
    assert sum(Path(p).stat().st_size for p in prep['source_sha256']) < 2*2**30
    small = 0
    deferred = []
    for p, expected in prep['source_sha256'].items():
        if Path(p).stat().st_size > 64*2**20:
            assert which == 'TRAIN25'
            deferred.append({'path': p, 'sha256': expected, 'bytes': Path(p).stat().st_size})
        else:
            assert sha(p) == expected, p
            small += 1
    state_path = R / 'benchmarks/results/training_perf/gpu_queue/status.json'
    state = json.loads(state_path.read_text())
    assert not state['paused'] and not state['sensing_error']
    for gpu in manifest['gpus']:
        assert state['gpus'][str(gpu)]['reason'] == 'free'
        assert all(o['type'] == 'G' for o in state['gpus'][str(gpu)]['owners'])
    review = ap_path.with_name(ap_path.stem+'-root-review.json')
    write(review, {'root_source_review': True, 'reviewed_UTC': datetime.now(timezone.utc).isoformat(),
        'preparation': link(prep_path), 'held_manifest': link(held), 'decision': decision,
        'queue_snapshot_UTC': state['utc'], 'ownership_evidence': {str(i): state['gpus'][str(i)] for i in manifest['gpus']},
        'small_sources_verified': small, 'large_sources_verified_by_bounded_queue_enqueue_and_worker': deferred,
        'expected_archive_bytes': sum(Path(p).stat().st_size for p in prep['source_sha256']),
        'GPU6_excluded': True, 'controlled_training_or_quality_promotion': False})
    pins = {**prep['source_sha256'], str(prep_path): sha(prep_path), str(held): sha(held),
            str(review): sha(review), str(Path(__file__).resolve()): sha(__file__)}
    plan = {**prep, 'default_off': False, 'hold_reason': None, 'source_sha256': pins,
            'root_source_admission': link(review)}
    if 'dispatch_allowed' in plan:
        plan['dispatch_allowed'] = True
    if 'dispatch_admitted' in plan:
        plan['dispatch_admitted'] = True
    write(ap_path, plan)
    manifest.update(default_off=False, dispatch_allowed=True, hold_reason=None,
        source_sha256={**pins, str(ap_path): sha(ap_path)})
    write(mf_path, manifest)
    print(json.dumps({'admitted_plan': link(ap_path), 'manifest': link(mf_path), 'decision': decision}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('which', choices=('all8', 'TRAIN25'))
    main(parser.parse_args().which)
