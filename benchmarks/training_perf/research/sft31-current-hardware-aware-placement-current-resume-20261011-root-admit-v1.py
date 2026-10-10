"""ROOT CPU-only admission of the reviewed six-update integration; no dispatch."""
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-current-hardware-aware-placement-current-resume-20261011-'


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
    worker = load(HERE / (PREFIX + 'worker-v1.py'), 'root_current_ReadyV4_placement_integration')
    require = worker.require
    def pin(path):
        path = Path(path).resolve()
        return dict(path=str(path), bytes=path.stat().st_size, sha256=worker.sha(path))
    independent_path = HERE / (PREFIX + 'independent-root-admission-review-v1.json')
    independent = worker.read(independent_path)
    require(independent['source_review_passed'] and not independent['blockers'], 'Independent source review')
    prep_path = worker.PREPS['integration']
    prep = worker.read(prep_path)
    reviewed = {**prep['source_sha256'], **independent['reviewed_source_sha256']}
    require(all(name in reviewed and reviewed[name] == digest for name, digest in prep['source_sha256'].items()), 'Complete inherited provider union')
    for name, digest in reviewed.items(): require(worker.sha(name) == digest, 'Reviewed source changed: ' + name)
    review_path = HERE / (PREFIX + 'root-source-review-v1.json')
    review = dict(schema='root_current_ReadyV4_placement_Adam6_source_review_v1',
        utc=datetime.now(timezone.utc).isoformat(), source_review_passed=True, all_qualification_held=True,
        reviewed_source_sha256=reviewed, independent_review=pin(independent_path),
        admission_helper=pin(Path(__file__)), checks=independent['gates'],
        current_MLP_prerequisites=prep['current_MLP_prerequisites'],
        combined_actual_prerequisites=prep['combined_actual_prerequisites'],
        placement_prerequisites=prep['placement_prerequisites'],
        decision='Source admission for unchanged six global batches with exact whole-example placement policy; genuine Adam1..6 and native arithmetic preserved. New reduction cohort, actual fit/runtime/finite and numerical/quality evidence remain held. Fresh unprofiled original-assignment control required before comparable timing or energy promotion.',
        framework_imports=0, GPU_calls=0,
        ancestor_CPU_failure=dict(type='KeyError', field='checks',
            reason='Root helper used a different review schema; corrected to the actual gates before AP creation.'))
    worker.write(review_path, review)
    root_ref = {**pin(review_path), 'source_review_passed': True, 'all_qualification_held': True,
        'reviewed_source_sha256': reviewed, 'current_MLP_prerequisites': prep['current_MLP_prerequisites'],
        'combined_actual_prerequisites': prep['combined_actual_prerequisites'],
        'placement_prerequisites': prep['placement_prerequisites']}
    admitted = {**prep, 'default_off': False, 'dispatch_allowed': True,
        'hold_reason': 'Bounded placement six-update screen only; new reduction cohort, actual fit/runtime/finite, matching control and every qualification remain held.',
        'root_source_admission': root_ref,
        'source_sha256': {**prep['source_sha256'], str(Path(__file__).resolve()): worker.sha(Path(__file__)), str(independent_path): worker.sha(independent_path), str(prep_path): worker.sha(prep_path), str(review_path): worker.sha(review_path)}}
    for key in ('layer_sharded_binding', 'inner_mlp_replay', 'centered_attention', 'fused_attention', 'two_buffer_prefetch', 'hardware_aware_placement'):
        admitted[key] = {**prep[key], 'root_admitted': True, 'source_review_passed': True}
    ap = worker.APS['integration']
    worker.write(ap, admitted)
    checked = worker.admission(ap)
    manifest = {**prep['future_queue_schema'], 'default_off': False, 'dispatch_allowed': True, 'held_on': None,
        'source_sha256': {**checked['source_sha256'], str(ap): worker.sha(ap)}}
    queue = load(worker.ROOT / 'benchmarks/training_perf/gpu_queue.py', 'root_continuous_queue_schema')
    queue.validate(manifest)
    manifest_path = HERE / (PREFIX + 'queue-manifest-integration-v1.json')
    worker.write(manifest_path, manifest)
    receipt = dict(schema='root_current_ReadyV4_placement_actual_CPU_admission_v1',
        utc=datetime.now(timezone.utc).isoformat(), passed=True, PREP=pin(prep_path), AP=pin(ap),
        MF=pin(manifest_path), review=pin(review_path), source_files=len(checked['source_sha256']),
        framework_imports=0, GPU_calls=0, qualification='ALL_HELD',
        independent_review=pin(independent_path), mode='integration', actual_productive_updates_required=6)
    worker.write(HERE / (PREFIX + 'root-actual-admission-v1.json'), receipt)
    signal.alarm(0)
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
