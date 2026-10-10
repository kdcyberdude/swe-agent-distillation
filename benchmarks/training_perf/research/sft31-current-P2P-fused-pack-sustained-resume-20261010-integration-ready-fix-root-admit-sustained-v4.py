"""ROOT CPU-only admission of the reviewed continuous sustained learner; no dispatch."""
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value)
    return value


def main():
    assert os.sched_getaffinity(0) == {47} and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert all(os.environ.get(k) == '1' for k in
               ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Root source admission120s')))
    signal.alarm(120)
    worker = load(HERE / (PREFIX + 'worker-v4.py'), 'root_continuous_combined_integration')
    require = worker.require
    def pin(path):
        path = Path(path).resolve()
        return dict(path=str(path), bytes=path.stat().st_size, sha256=worker.sha(path))
    independent_path = HERE / (PREFIX + 'independent-review-v4.json')
    independent = worker.read(independent_path)
    require(independent['source_review_passed'] and not independent['blockers'], 'Independent source review')
    reviewed = independent['reviewed_source_sha256']
    for name, digest in reviewed.items(): require(worker.sha(name) == digest, 'Reviewed source changed: ' + name)
    prep_path = worker.PREPS['sustained']
    prep = worker.read(prep_path)
    screen_path = HERE / (PREFIX + 'root-integration-prerequisite-v4.json')
    screen = worker.read(screen_path)
    require(screen['schema'] == 'root_actual_sustained_integration_prerequisite_v2'
        and screen['passed'] and screen['actual_productive_updates'] == 6
        and screen['actual_original_batch_indices'] == list(range(6))
        and screen['job_label'] == 'sft31_current_P2P_fused_pack_integration_ready_fix_resume_20261010_v4'
        and screen['source_runtime_counts_and_cleanup_passed']
        and screen['finite_state_and_terminal_passed']
        and screen['executed_training_source_sha256'] == prep['source_check']['executed_training_source_sha256']
        and all(value is False for value in screen['qualification'].values()),
        'Actual pinned original6 runtime and finite prerequisite before sustained admission')
    review_path = HERE / (PREFIX + 'root-source-review-sustained-v4.json')
    review = dict(schema='root_continuous_combined_sustained_source_review_v1',
        utc=datetime.now(timezone.utc).isoformat(), source_review_passed=True, all_qualification_held=True,
        reviewed_source_sha256=reviewed, independent_review=pin(independent_path),
        admission_helper=pin(Path(__file__)), checks=independent['gates'],
        current_MLP_prerequisites=prep['current_MLP_prerequisites'],
        combined_actual_prerequisites=prep['combined_actual_prerequisites'], integration_prerequisite=pin(screen_path),
        decision='Continue original six batches with genuine Adam until first coordinated complete update after >=600 productive seconds, max512 updates and900s; fixed useful-work denominator and all qualification held.',
        framework_imports=0, GPU_calls=0,
        ancestor_CPU_failure=dict(type='KeyError', field='checks',
            reason='Root helper used a different review schema; corrected to the actual gates before AP creation.'))
    worker.write(review_path, review)
    root_ref = {**pin(review_path), 'source_review_passed': True, 'all_qualification_held': True,
        'reviewed_source_sha256': reviewed, 'current_MLP_prerequisites': prep['current_MLP_prerequisites'],
        'combined_actual_prerequisites': prep['combined_actual_prerequisites'],
        'integration_prerequisite': pin(screen_path)}
    admitted = {**prep, 'default_off': False, 'dispatch_allowed': True,
        'hold_reason': 'Bounded >=600s continuous observation only; actual closure and all qualification remain held.',
        'root_source_admission': root_ref,
        'source_sha256': {**prep['source_sha256'], str(prep_path): worker.sha(prep_path), str(review_path): worker.sha(review_path)}}
    for key in ('layer_sharded_binding', 'inner_mlp_replay', 'centered_attention', 'fused_attention', 'two_buffer_prefetch'):
        admitted[key] = {**prep[key], 'root_admitted': True, 'source_review_passed': True}
    ap = worker.APS['sustained']
    worker.write(ap, admitted)
    checked = worker.admission(ap)
    manifest = {**prep['future_queue_schema'], 'default_off': False, 'dispatch_allowed': True, 'held_on': None,
        'source_sha256': {**checked['source_sha256'], str(ap): worker.sha(ap)}}
    queue = load(worker.ROOT / 'benchmarks/training_perf/gpu_queue.py', 'root_continuous_queue_schema')
    queue.validate(manifest)
    manifest_path = HERE / (PREFIX + 'queue-manifest-sustained-v4.json')
    worker.write(manifest_path, manifest)
    receipt = dict(schema='root_continuous_combined_actual_CPU_admission_v1',
        utc=datetime.now(timezone.utc).isoformat(), passed=True, PREP=pin(prep_path), AP=pin(ap),
        MF=pin(manifest_path), review=pin(review_path), source_files=len(checked['source_sha256']),
        framework_imports=0, GPU_calls=0, qualification='ALL_HELD',
        independent_review=pin(independent_path), mode='sustained', actual_productive_updates_required=None,
        actual_productive_updates_max=512, productive_seconds_required_min=600)
    worker.write(HERE / (PREFIX + 'root-actual-admission-sustained-v4.json'), receipt)
    signal.alarm(0)
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
