"""Prepared ROOT-only matching-control admission helper; no dispatch."""
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-current-placement-matching-control-resume-20261011-'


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
    worker = load(HERE / (PREFIX + 'worker-v1.py'), 'root_exact_matching_control')
    require = worker.require
    def pin(path):
        path = Path(path).resolve()
        return dict(path=str(path), bytes=path.stat().st_size, sha256=worker.sha(path))
    packet_path = HERE / (PREFIX + 'independent-source-review-v1.json')
    independent_path = HERE / (PREFIX + 'independent-root-admission-review-v1.json')
    packet, independent = worker.read(packet_path), worker.read(independent_path)
    for review in (packet, independent):
        require(review['source_review_passed'] and not review['blockers'], 'Independent source and helper reviews')
    prep_path = worker.PREPS['integration']
    prep = worker.read(prep_path)
    reviewed = independent['reviewed_source_sha256']
    require(all(reviewed.get(name) == digest for name, digest in prep['source_sha256'].items()),
            'Complete published matching-control provider map')
    require(all(reviewed.get(name) == digest for name, digest in packet['reviewed_source_sha256'].items()),
            'Published independent packet source map')
    require(reviewed.get(str(Path(__file__).resolve())) == worker.sha(Path(__file__)), 'Reviewed admission helper')
    for name, digest in reviewed.items(): require(worker.sha(name) == digest, 'Reviewed source changed: ' + name)
    review_path = HERE / (PREFIX + 'root-source-review-v1.json')
    review = dict(schema='root_fresh_ReadyV4_matching_control_Adam6_source_review_v1',
        utc=datetime.now(timezone.utc).isoformat(), source_review_passed=True, all_qualification_held=True,
        reviewed_source_sha256=reviewed, independent_review=pin(independent_path),
        independent_packet_review=pin(packet_path), admission_helper=pin(Path(__file__)),
        checks=independent['gates'], current_MLP_prerequisites=prep['current_MLP_prerequisites'],
        combined_actual_prerequisites=prep['combined_actual_prerequisites'],
        matching_control=prep['root_binding']['matching_control'],
        decision='Fresh unprofiled original-assignment ReadyV4 warm/reset and genuine Adam1..6 control; exact six global batches, rank state and interval/energy contract retained. Actual fit/runtime/finite, matched accounting and every qualification remain held.',
        framework_imports=0, GPU_calls=0)
    worker.write(review_path, review)
    root_ref = {**pin(review_path), 'source_review_passed': True, 'all_qualification_held': True,
        'reviewed_source_sha256': reviewed, 'current_MLP_prerequisites': prep['current_MLP_prerequisites'],
        'combined_actual_prerequisites': prep['combined_actual_prerequisites']}
    admitted = {**prep, 'default_off': False, 'dispatch_allowed': True,
        'hold_reason': 'Bounded fresh original-six matching control only; actual reader/finite, comparable timing/energy and all qualification remain held.',
        'root_source_admission': root_ref,
        'source_sha256': {**prep['source_sha256'], str(prep_path): worker.sha(prep_path), str(review_path): worker.sha(review_path)}}
    for key in ('layer_sharded_binding', 'inner_mlp_replay', 'centered_attention', 'fused_attention', 'two_buffer_prefetch'):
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
    receipt = dict(schema='root_fresh_ReadyV4_matching_control_actual_CPU_admission_v1',
        utc=datetime.now(timezone.utc).isoformat(), passed=True, PREP=pin(prep_path), AP=pin(ap),
        MF=pin(manifest_path), review=pin(review_path), source_files=len(checked['source_sha256']),
        framework_imports=0, GPU_calls=0, qualification='ALL_HELD',
        independent_review=pin(independent_path), independent_packet_review=pin(packet_path),
        mode='integration', actual_productive_updates_required=6)
    worker.write(HERE / (PREFIX + 'root-actual-admission-v1.json'), receipt)
    signal.alarm(0)
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
