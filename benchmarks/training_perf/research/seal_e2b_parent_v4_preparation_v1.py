"""Seal reviewed source preparation; this does not admit a training cycle."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
TARGET = HERE / 'e2b-full-cycle-parent-v4-preparation-v1.json'


def identity(path):
    return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    review_path = HERE / 'e2b-full-cycle-parent-v4-independent-review-v1.json'
    review = json.loads(review_path.read_text())
    assert review['status'] == 'PASS_SOURCE_AND_BOUNDED_CPU_CHECKS_RUNTIME_UNADMITTED'
    assert not review['remaining_actionable_bugs']
    assert all(row['status'] == 'PASS' for row in review['checks'])
    for path, digest in review['source_sha256'].items():
        assert identity(Path(path))['sha256'] == digest, path
    record = {
        'schema': 'e2b_full_cycle_parent_v4_source_preparation_v1',
        'utc': datetime.now(timezone.utc).isoformat(),
        'status': 'REVIEWED_SOURCE_SEALED_RUNTIME_UNADMITTED',
        'default_off': True, 'queue_admission': False,
        'genuine_two_chat_density_pass': False,
        'actual_K6_episodes': 0, 'actual_GRPO_updates': 0,
        'training_quality_qualified': False,
        'new_sources': {path: digest for path, digest in review['source_sha256'].items()
                        if Path(path).name in ('e2b_full_cycle_parent_v4.py',
                                               'e2b_public_episode_worker_v2.py')},
        'sealed_dependencies': review['source_sha256'],
        'independent_review': identity(review_path),
        'focused_checks_passed': len(review['checks']),
        'reused_preparations': [identity(HERE / name) for name in (
            'e2b-full-cycle-FP32-preparation-v1.json',
            'e2b-full-cycle-learner-v3-preparation-v1.json')],
        'preserved': 'Original parentV3 lifecycle, energy, phase bounds, cleanup and collectorV1 '
                     'tools/grading/capture; reverse the five parent substitutions to recover '
                     'original bytes; collector uses private globals.',
        'admission': 'LearnerV3 independently reconstructs actual readerV3 evidence before '
                     'runtime. Parent revalidates original base checkpoint stat/header and '
                     'exact actor recipe, initial adapter, task, K6 seeds, resources and '
                     'source superset. OwnerV2 accepts only the explicitly pinned graphics '
                     'session and always excludes compute owners on training GPUs.',
        'pending': [
            'Resolve actual chatV3 base450-action max-error failure without relaxing budgets.',
            'Qualify both actual base and nonzero-adapter chat routes and bind the genuine '
            'passing report, reader, sources and session into a new runtime packet.',
            'Only then run bounded original K6, audit every original action before any '
            'optimizer step, and measure update/export/reload/restore and phase energy.'
        ],
        'scope': 'No model, CUDA, HTTP, Docker, serving or training launch; no repeated '
                 'successful CPU campaign or fabricated positive runtime proof.',
        'preparation_script': identity(Path(__file__).resolve()),
    }
    with TARGET.open('x') as file:
        file.write(json.dumps(record, indent=2) + '\n')
    print(json.dumps(identity(TARGET)))


if __name__ == '__main__':
    main()
