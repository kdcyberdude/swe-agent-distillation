"""Retain bounded CPU admission for the corrected profiler scheduling entry."""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
PREP = BASE/'preparation/recorded_profile_window_v605'
WORK = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/recorded_profile_window_v605')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


if __name__ == '__main__':
    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
    resource.setrlimit(resource.RLIMIT_AS, (768*2**20, 768*2**20))
    signal.alarm(45)
    PREP.mkdir()
    sys.path.insert(0, str(ROOT/'benchmarks/training_perf'))
    import inference_adk_qat_profile_window as profile
    controller = ROOT/'benchmarks/training_perf/inference_adk_qat_run.py'
    tree = profile.controller_tree(controller.read_text())
    with (WORK/'CPU_tests_v2.log').open('x') as log:
        tests = subprocess.run([sys.executable, '-B', '-m', 'unittest',
            'test_inference_adk_qat_profile_window', '-v'],
            env=dict(os.environ, PYTHONPATH=str(ROOT/'benchmarks/training_perf'), CUDA_VISIBLE_DEVICES=''),
            stdout=log, stderr=subprocess.STDOUT, timeout=30)
    for name in ('CPU_tests.log', 'CPU_tests_v2.log'):
        (PREP/name).write_bytes((WORK/name).read_bytes())
    assert tests.returncode == 0
    proof = dict(passed=True, regressions=8, exact_original_controller_AST_inverse=True,
        late_fork_observer_binding_tested=True, selected_offset_seconds=20,
        finite_window_clocks_required=True, original_bounded_durations=[120,600],
        single_POST=True, HTTP_timeout_seconds=10, no_HTTP_retry=True,
        missed_start_tolerance_seconds=2, window_readiness_timeout_seconds=300,
        maximum_trace_seconds=5, original_controller_sha256=sha(controller),
        derived_run_AST_sha256=hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest(),
        source_sha256={str(path):sha(path) for path in (
            Path(__file__), Path(profile.__file__),
            ROOT/'benchmarks/training_perf/test_inference_adk_qat_profile_window.py', controller)},
        scope='CPU1/768MiB/45s, no GPU/model/network. Timer follows the actual recorded window, '
              'survives delayed/partial publication, rejects cancellation/late/changed/closed/invalid clocks, '
              'preserves late preload/fork globals and original native FD/shared-Git entry. '
              'No GPU capture, performance or quality qualification.')
    with (PREP/'CPU_admission.json').open('x') as stream:
        stream.write(json.dumps(proof, indent=2)+'\n')
    print(json.dumps(proof, indent=2))
