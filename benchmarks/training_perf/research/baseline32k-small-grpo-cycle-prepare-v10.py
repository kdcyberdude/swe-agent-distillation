"""Held metadata10; unchanged implementation9, no fresh authority or dispatch."""
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import time

HERE = Path(__file__).resolve().parent
PREFIX = 'baseline32k-small-grpo-cycle-'


def ref(path):
    path = Path(path)
    assert path.stat().st_size <= 2**20
    raw = path.read_bytes()
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def read(path):
    ref(path)
    return json.loads(Path(path).read_text())


def write(name, value):
    path = HERE/(PREFIX+name+'-v10.json')
    with path.open('x') as stream:
        json.dump(value,stream,indent=2,allow_nan=False)
        stream.write('\n')
    return ref(path)


def prepare():
    began = time.monotonic()
    old_prep_path = HERE/(PREFIX+'preparation-v9.json')
    old_review_path = HERE/(PREFIX+'review-v9.json')
    old = read(old_prep_path)
    review = read(old_review_path)
    assert review['source_review_passed'] and not review['blockers']
    assert review['reviewed_source_sha256'] == old['source_sha256']
    proof_path = HERE/(PREFIX+'metadata-CPUproof-v10.json')
    proof = read(proof_path)
    assert proof['passed'] and not proof['blockers'] and proof['metadata_only']
    assert proof['unchanged_consumed_task_numbers'] == [31,40,43]
    additions = [old_prep_path,old_review_path,proof_path,
        HERE/(PREFIX+'admit-v9.py'),HERE/(PREFIX+'admit-v10.py'),
        HERE/(PREFIX+'prepare-v10.py'),HERE/(PREFIX+'metadata-CPUproof-v10.py')]
    additions += [Path(proof[key]['path']) for key in
                  ('actual_failed_job_receipt','actual_failed_log','failed9_authority')]
    extra = {str(path):ref(path)['sha256'] for path in additions}
    for key in ('retained_implementation_entry','retained_implementation_learner',
                'retained_implementation_launcher','prior_source_controller_proof'):
        row = proof[key]
        assert ref(row['path']) == row
        assert old['source_sha256'].get(row['path']) == row['sha256'] or key == 'prior_source_controller_proof'
        extra[row['path']] = row['sha256']
    prep = copy.deepcopy(old)
    prep.update(source_sha256={**old['source_sha256'],**extra},
        logical_cycle_id='baseline32k_small_TRAIN46_K6_20261011_v10',
        created_UTC=datetime.now(timezone.utc).isoformat(),
        metadata_predecessor=ref(old_prep_path),implementation_revision=9,
        metadata_source_review=ref(old_review_path),metadata_route_proof=ref(proof_path),
        infrastructure_retry=dict(prior_job_label='baseline32k-small-grpo-TRAIN46-fullcycle-v9',
            cause='Initial authority was~635s old; original startup freshness limit60s. No original episode/actor request began.',
            same_task_seeds_math=True,completed_episodes_rerolled=False,
            authority_must_be_issued_when_dispatch_ready=True,
            maximum_issuance_to_actual_start_seconds=60),
        source_read_cost=dict(bytes_read=sum(ref(p)['bytes'] for p in additions),
            seconds=time.monotonic()-began,CPU_affinity=[44],model_payload_reads=0,
            old_pins_reused_from_actual_root_review9=len(old['source_sha256']),
            source_review_scope='Unchanged379 earned root9 pins plus freshly hashed compact10 additions; no full payload/source reread.'),
        default_off=True,dispatch_allowed=False,source_review_passed=False)
    prep_ref = write('preparation',prep)
    review_ref = write('review',dict(source_review_passed=True,blockers=[],
        reviewed_source_sha256=prep['source_sha256'],root_authorized_once=False,
        actual_controller_proof=proof['prior_source_controller_proof'],
        actual_metadata_route_proof=ref(proof_path),old_review_reuse=ref(old_review_path),
        checked_at_UTC=datetime.now(timezone.utc).isoformat(),
        scope='Metadata-only10 exact actual9 implementation source/controller reuse plus compact delta checks. No fresh root authority, admission, GPU dispatch or numerical/training-quality claim.',
        GPU_framework_model_payload_calls=0))
    print(json.dumps(dict(preparation=prep_ref,review=review_ref,
                         source_count=len(prep['source_sha256']),dispatch_allowed=False)))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    if not parser.parse_args().prepare:
        print('{"default_off":true,"authority_issued":false,"GPU_calls":0}')
    else:
        assert os.sched_getaffinity(0) == {44}
        resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20))
        signal.alarm(30)
        prepare()
