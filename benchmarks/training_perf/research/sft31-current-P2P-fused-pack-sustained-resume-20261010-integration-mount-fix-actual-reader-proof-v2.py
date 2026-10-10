"""Prepared source/metadata proof; never invokes actual job/source/finite closure."""
import ast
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

H = Path(__file__).resolve().parent
PREFIX = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-mount-fix-'
READER = H / (PREFIX + 'actual-reader-v2.py')
OUTPUT = H / (PREFIX + 'actual-reader-preparation-v2.json')


def main():
    started = time.monotonic()
    assert os.sched_getaffinity(0) == {44} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(key) == '1' for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS, (4 * 2**30,) * 2)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Source preparation120s')))
    signal.alarm(120)
    raw = READER.read_bytes()
    ast.parse(raw); compile(raw, str(READER), 'exec')
    spec = importlib.util.spec_from_file_location('mount_fixed_Adam6_reader_source_only', READER)
    wrapper = importlib.util.module_from_spec(spec); spec.loader.exec_module(wrapper)
    reader = wrapper.load()
    runtime, helpers, source_close, controller, worker = reader.bind()
    meta = runtime.Metadata()
    prepared = meta.read(H / (PREFIX + 'prepare-integration-v2.json'))
    wrapper.checkpoint_mount(meta, prepared)
    assert worker.counts(6)['manual_regions'] == 1260
    assert reader.JOB_LABEL == 'sft31_current_P2P_fused_pack_integration_mount_fix_resume_20261010_v2'
    assert reader.COST['finite_payload_bytes'] == 351104240 and reader.COST['wall_seconds'] == 60
    assert reader._provider_bytes + len(raw) + meta.bytes <= 32 * 2**20
    assert not any(name in sys.modules for name in ('torch', 'triton', 'numpy', 'transformers', 'safetensors', 'vllm'))
    report = dict(schema='mount_fixed_original6_actual_reader_source_preparation_v1',
        passed=True, utc=datetime.now(timezone.utc).isoformat(),
        reader=dict(path=str(READER), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()),
        base_reader=dict(path=str(wrapper.BASE), sha256=wrapper.BASE_SHA),
        original_training_preparation=dict(path=str(wrapper.TRAINING_PLAN), sha256=wrapper.TRAINING_PLAN_SHA),
        providers=reader.PROVIDERS, source_compilation_passed=True,
        prepared_checkpoint_metadata_gate_passed=True, prepared_metadata_pins=meta.pins,
        frozen_source_inverse_and_bind_passed=True, actual_closure_invocations=0,
        actual_runtime_JSON_reads=0, actual_current_or_archive_source_passes=0,
        tensor_payload_bytes_read=0, raw_trace_bytes_read=0, historical_reference_payload_bytes_read=0,
        GPU_calls=0, framework_imports=0, future_root_cost_admission_required=True,
        future_root_review=str(reader.ROOT_REVIEW), future_cost=reader.COST,
        future_command=['taskset', '-c', '46', 'env', 'CUDA_VISIBLE_DEVICES=', 'OMP_NUM_THREADS=1',
            'MKL_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1', 'prlimit', '--as=4294967296', '--',
            'timeout', '60', '/usr/bin/python3', str(READER), '--run', '--leases-released',
            '--root-review', str(reader.ROOT_REVIEW)],
        source_provider_bytes=reader._provider_bytes + len(raw), prepared_metadata_bytes=meta.bytes,
        CPU_affinity=sorted(os.sched_getaffinity(0)),
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        wall_seconds=time.monotonic()-started, qualification_promoted=False,
        preparation_corrections=[
            dict(failed_stage='source-only bind', error='Exact private reader seam: == 118',
                correction='Narrowed ambiguous predecessor counter-source seams.', actual_closure_invocations=0),
            dict(failed_stage='source-only bind', error='One exact retained source definition: counts',
                correction='Composed exact mount wrappers before selecting inherited counts/controller callables.',
                actual_closure_invocations=0)],
        scope='Prepared/frozen source composition and prepared checkpoint metadata only. Actual job/runtime, current/archive closure and one Adam6 finite payload pass remain unexecuted.')
    body=(json.dumps(report, indent=2)+'\n').encode(); assert len(body)<=32*2**10
    OUTPUT.write_bytes(body); signal.alarm(0)
    print(json.dumps(report, indent=2))


if __name__ == '__main__': main()
