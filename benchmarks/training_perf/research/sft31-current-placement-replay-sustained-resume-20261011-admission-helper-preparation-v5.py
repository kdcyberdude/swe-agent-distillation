"""Root-only sustained source admission; never launches a GPU worker."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-current-placement-replay-sustained-resume-20261011-'
OLD = 'sft31-current-placement-replay-combined-resume-20261011-'
REVIEW = 'sft31-placement-replay-sustained-independent-resume-20261011-review-v1.json'
CAP = 192 << 20


def main():
    assert os.sched_getaffinity(0) == {47} and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Root source admission120s')))
    signal.alarm(120)
    started = time.monotonic()
    reads = [0]
    allowed_source_paths = set()
    original_read_bytes, original_read_text = Path.read_bytes, Path.read_text

    def bounded_bytes(path):
        size = path.stat().st_size
        assert size <= 16 << 20 and reads[0] + size <= CAP
        assert path.suffix in ('.py', '.json', '.md', '.html', '.toml', '.pyi', '.patch') or str(path.resolve()) in allowed_source_paths or path == Path('/proc/sys/kernel/random/boot_id')
        data = original_read_bytes(path)
        if path == Path('/proc/sys/kernel/random/boot_id'):
            assert len(data) <= 64
        reads[0] += len(data)
        return data

    def bounded_text(path, encoding=None, errors=None):
        return bounded_bytes(path).decode(encoding or 'utf-8', errors or 'strict')

    Path.read_bytes, Path.read_text = bounded_bytes, bounded_text

    def load(path, name):
        spec = importlib.util.spec_from_file_location(name, path)
        value = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(value)
        return value

    def pin(path):
        path = Path(path).resolve()
        data = path.read_bytes()
        return dict(path=str(path), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())

    def read(path):
        return json.loads(Path(path).read_bytes())

    def write(path, value):
        assert not path.exists(), 'Retain existing admission/failure artifacts'
        path.write_text(json.dumps(value, sort_keys=True, indent=2) + '\n')
        os.chmod(path, 0o444)

    def audit(event, args):
        if event == 'import' and str(args[0]).split('.')[0] in ('torch', 'triton', 'vllm', 'numpy', 'pynvml'):
            raise RuntimeError('Source-only admission forbids framework/GPU imports')

    sys.addaudithook(audit)
    worker = load(HERE / (PREFIX + 'worker-v1.py'), 'root_sustained_placement_replay')
    prep_path = worker.PREPS['sustained']
    prep = read(prep_path)
    allowed_source_paths.update(str(Path(name).resolve()) for name in prep['source_sha256'])
    independent_path = HERE / REVIEW
    independent = read(independent_path)
    assert independent['source_review_passed'] and not independent['blockers']
    helper_review_path = HERE / (PREFIX + 'root-helper-independent-review-v2.json')
    helper_review = read(helper_review_path)
    assert helper_review['passed'] and helper_review['helper'] == pin(Path(__file__))
    assert helper_review['independent_source_review'] == pin(independent_path)
    reviewed = {**prep['source_sha256'], str(Path(__file__).resolve()): pin(Path(__file__))['sha256']}
    assert all(independent['reviewed_source_sha256'].get(p) == digest for p, digest in prep['source_sha256'].items())
    for name, digest in reviewed.items():
        assert pin(name)['sha256'] == digest, 'Reviewed source changed: ' + name
    observation_path = HERE / (OLD + 'closed-observation-v1.json')
    observation = read(observation_path)
    assert observation['source_runtime_finite_integrity_verified'] and observation['original_Adam_updates'] == 6
    assert observation['all1320_Adam_step_scalars_exactly6']
    assert all(v is False for v in observation['qualification'].values())
    refs = prep['placement_prerequisites']
    for key, suffix in [('combined_original6_observation', 'closed-observation-v1.json'),
                        ('combined_original6_source', 'reader-source-closure-v1.json'),
                        ('combined_original6_runtime', 'reader-runtime-closure-v1.json'),
                        ('combined_original6_finite_gate', 'reader-finite-gate-v1.json')]:
        assert refs[key] == pin(HERE / (OLD + suffix))
    runtime_path = HERE / (OLD + 'reader-runtime-closure-v1.json')
    finite_path = HERE / (OLD + 'reader-finite-closure-v1.json')
    runtime, finite = read(runtime_path), read(finite_path)
    assert runtime['runtime_metadata_closure_passed'] and runtime['source_runtime_counts_and_cleanup_passed']
    assert runtime['actual_original_batch_indices'] == list(range(6))
    assert runtime['executed_training_source_sha256'] == prep['source_check']['executed_training_source_sha256']
    assert finite['schema'] == 'combined_original_six_batch_Adam6_single_pass_tensor_integrity_v1'
    assert finite['tensor_integrity_passed'] and finite['actual_productive_updates'] == 6
    assert finite['all1320_Adam_step_scalars_exactly6'] and finite['all_Adam_second_moments_nonnegative']
    assert finite['terminal_matches_ordered_six_local_parameter_shards']
    assert finite['actual_source_runtime'] == finite['metadata_closure'] == pin(runtime_path)
    assert all(v is False for v in runtime['qualification'].values())
    assert all(v is False for v in finite['qualification'].values())
    integration_prep = read(worker.PREPS['integration'])
    assert integration_prep['job_label'] == finite['job_label'] == 'sft31_current_placement_replay_combined_original6_resume_20261011_v1'
    assert integration_prep['source_check']['executed_training_source_sha256'] == prep['source_check']['executed_training_source_sha256']
    prerequisite_path = HERE / (PREFIX + 'root-integration-prerequisite-v1.json')
    write(prerequisite_path, dict(schema='root_actual_sustained_integration_prerequisite_v2',
        utc=datetime.now(timezone.utc).isoformat(), passed=True, job_label=integration_prep['job_label'],
        actual_productive_updates=6, actual_original_batch_indices=list(range(6)),
        source_runtime_counts_and_cleanup_passed=True, finite_state_and_terminal_passed=True,
        executed_training_source_sha256=prep['source_check']['executed_training_source_sha256'],
        runtime=pin(runtime_path), finite=pin(finite_path), finite_gate=refs['combined_original6_finite_gate'],
        source_archive_closure=refs['combined_original6_source'], observation=pin(observation_path),
        qualification=observation['qualification'], tensor_payload_reads=0,
        scope='Eligibility for sustained duration only; reuses closed original-six evidence, no quality/fit/gain promotion.'))
    review_path = HERE / (PREFIX + 'root-source-review-v1.json')
    review = {**prep['root_binding']['root_review_fields'],
        'schema': 'root_fixed_placement_replay_sustained_source_review_v1',
        'utc': datetime.now(timezone.utc).isoformat(), 'source_review_passed': True,
        'reviewed_source_sha256': reviewed, 'independent_review': pin(independent_path),
        'independent_helper_review': pin(helper_review_path), 'admission_helper': pin(Path(__file__)),
        'integration_prerequisite': pin(prerequisite_path), 'framework_imports': 0, 'GPU_calls': 0}
    write(review_path, review)
    root_ref = {**pin(review_path), **{k: v for k, v in review.items() if k not in ('schema', 'utc')}}
    admitted = {**prep, 'default_off': False, 'dispatch_allowed': True,
        'hold_reason': 'Bounded sustained observation only; actual closure and all qualification remain held.',
        'root_source_admission': root_ref,
        'source_sha256': {**prep['source_sha256'], str(prep_path): pin(prep_path)['sha256'], str(review_path): pin(review_path)['sha256']}}
    for key in ('layer_sharded_binding', 'inner_mlp_replay', 'centered_attention', 'fused_attention',
                'two_buffer_prefetch', 'hardware_aware_placement', 'gate_up_base_cache'):
        admitted[key] = {**prep[key], 'root_admitted': True, 'source_review_passed': True}
    ap = worker.APS['sustained']
    write(ap, admitted)
    checked = worker.admission(ap)
    manifest = {**prep['future_queue_schema'], 'default_off': False, 'dispatch_allowed': True, 'held_on': None,
        'source_sha256': {**checked['source_sha256'], str(ap): pin(ap)['sha256']}}
    queue = load(worker.ROOT / 'benchmarks/training_perf/gpu_queue.py', 'root_sustained_queue_validator')
    queue.validate(manifest)
    manifest_path = HERE / (PREFIX + 'queue-manifest-sustained-v1.json')
    write(manifest_path, manifest)
    receipt = dict(schema='root_fixed_placement_replay_sustained_CPU_admission_v1',
        utc=datetime.now(timezone.utc).isoformat(), passed=True, PREP=pin(prep_path), AP=pin(ap), MF=pin(manifest_path),
        review=pin(review_path), integration_prerequisite=pin(prerequisite_path), source_files=len(checked['source_sha256']),
        framework_imports=0, GPU_calls=0, actual_read_bytes=reads[0], wall_seconds=time.monotonic()-started,
        qualification='ALL_HELD', mode='sustained', actual_productive_updates_required=None,
        productive_seconds_required_min=600, actual_productive_updates_max=512)
    write(HERE / (PREFIX + 'root-actual-admission-v1.json'), receipt)
    Path.read_bytes, Path.read_text = original_read_bytes, original_read_text
    signal.alarm(0)
    print(json.dumps(receipt))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--admit', action='store_true')
    args = parser.parse_args()
    if args.admit:
        main()
    else:
        print('{"default_off":true,"actual_admission":false,"GPU_calls":0}')
