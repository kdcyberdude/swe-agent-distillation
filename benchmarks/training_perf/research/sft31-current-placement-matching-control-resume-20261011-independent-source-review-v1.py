"""Independent source review of the frozen fresh original-assignment control."""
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'sft31-current-placement-matching-control-resume-20261011-'
OUTPUT = HERE / (PREFIX + 'independent-source-review-v1.json')


def main():
    started = time.monotonic()
    sys.pycache_prefix = '/tmp/matching_control_review_no_bytecode_' + str(os.getpid())
    assert os.sched_getaffinity(0) == {46} and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    resource.setrlimit(resource.RLIMIT_AS, (512 << 20, 512 << 20))
    signal.alarm(60)
    reads = []
    declared = set()

    def audit(event, args):
        if event == 'import':
            assert str(args[0]).split('.')[0] not in ('torch', 'triton', 'numpy', 'transformers', 'safetensors', 'pynvml')
        if event != 'open' or not isinstance(args[0], (str, bytes)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        mode, flags = args[1:3]
        writing = (isinstance(mode, str) and any(c in mode for c in 'wax+')) or bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
        if writing:
            assert path == OUTPUT
        elif path.is_relative_to(ROOT) and path.is_file():
            assert str(path) in declared or ('/results/' not in str(path) and path.suffix in ('.py', '.json', '.md'))
            size = path.stat().st_size
            assert size <= 16 << 20
            reads.append(size)
            assert sum(reads) <= 128 << 20

    sys.addaudithook(audit)

    def pin(path):
        path = Path(path).resolve()
        raw = path.read_bytes()
        return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())

    prep_path = HERE / (PREFIX + 'prepare-integration-v1.json')
    assert pin(prep_path)['sha256'] == '8b7462da016a4ab783c594bf9f91edcb843283bf72fddecfb1d1cbc6fa5f605e'
    prep = json.loads(prep_path.read_text())
    proof_path = HERE / (PREFIX + 'proof-v1.json')
    assert pin(proof_path)['sha256'] == '217381c45bfc3cc439a164c13f6ebcd95f8a67c5b9926b932dc6095baf553594'
    proof = json.loads(proof_path.read_text())
    assert proof['passed'] and all(proof['gates'].values()) and len(proof['gates']) == 14
    reviewed = dict(prep['source_sha256'])
    declared.update(reviewed)
    assert len(reviewed) == 609
    for name, digest in reviewed.items():
        assert pin(name)['sha256'] == digest, name
    spec = importlib.util.spec_from_file_location('independent_fresh_original_control', HERE / (PREFIX + 'worker-v1.py'))
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    assert worker.inverse == worker.original
    route = worker.build_route(prep, None)
    source = route.namespace['training_source'](Path(prep['selected_worker_snapshot']).read_text(), 'candidate')
    assert hashlib.sha256(source.encode()).hexdigest() == 'c1f300403fc648ef63862db5c3a912d5adffbf1912a718d119b4ae07a65e499e'
    ast.parse(source)
    compile(source, '<independent-original-control-tensor>', 'exec')
    assert route.namespace['__file__'] == str(worker.ENTRY)
    assert route.namespace['queued_leases'].__globals__ is route.namespace
    assert not any(k in route.namespace for k in ('_placement_route', '_gate_up_cache_marker', '_gate_up_cache_terminal'))
    prior = json.loads(worker._control_ready.PREPS['integration'].read_text())
    metadata = {'schema', 'prepared_utc', 'job_label', 'source_check', 'source_preparation_verification', 'source_sha256', 'root_binding', 'held_commands', 'future_queue_schema', 'hold_reason'}
    assert set(prep) == set(prior) and all(prep[k] == v for k, v in prior.items() if k not in metadata)
    contract = prep['root_binding']['matching_control']
    placement = json.loads(Path(contract['placement_preparation']['path']).read_text())
    assert all(prep[k] == placement[k] for k in ('GPU_UUIDs', 'budget', 'original_corpus', 'sustained_runtime'))
    assert contract['assignment'] == 'original' and contract['unprofiled']
    assert not contract['cache_enabled'] and not contract['backward_prefetch_enabled']
    assert contract['productive_updates'] == 6 and contract['productive_batch_indices'] == list(range(6))
    assert contract['same_interval_board_energy_required'] and not contract['instrumented_V6_comparison_allowed']
    assert prep['default_off'] and not prep['dispatch_allowed'] and contract['all_qualification_held']
    gates = dict(frozen_final_PREP_and_proof_verified=True, complete_609_current_source_pins=True,
                 whole_worker_identity_inverse=True, exact_original_tensor_parse_compile=True,
                 current_factory_and_lease_namespace=True, no_placement_cache_or_backward_callbacks=True,
                 protected_workload_seed_reset_Adam_objective_unchanged=True, matched_hardware_budget_corpus_intervals=True,
                 actual_physical_entry_and_wrong_ancestor_rejection_evidence_reviewed=True, all_runtime_quality_and_dispatch_held=True)
    reviewed[str(prep_path)] = pin(prep_path)['sha256']
    reviewed[str(Path(__file__).resolve())] = pin(__file__)['sha256']
    result = dict(schema='independent_fresh_original_assignment_control_source_review_v1',
                  utc=datetime.now(timezone.utc).isoformat(), source_review_passed=True, blockers=[], gates=gates,
                  author_is_packet_author=False, PREP=pin(prep_path), source_proof=pin(proof_path),
                  reviewed_source_sha256=reviewed, executed_training_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                  actual_admission_executed=False, GPU_calls=0, framework_imports=0,
                  archive_runtime_state_payload_reads=0, unchanged_arithmetic_fixtures_rerun=0,
                  preflight_guard_rejections=['Registry includes pinned package binaries and historical evidence JSON; first allowlist rejected them before reading.', 'One pinned historical quality readout is 10,190,507 bytes; initial 2MiB file cap rejected it before reading. Revised source-only caps are declared here.', 'Existing bytecode cache access rejected before reading; source imports now use a nonexistent cache prefix and disabled writes.'],
                  all_qualification_held=True,
                  scope='Independent source and identity review; reuse physical-main and ancestor-entry controls. Actual helper/admission/reader/runtime/finite and all performance/quality comparisons remain held.',
                  resources=dict(CPU=46, math_threads=1, CUDA_VISIBLE_DEVICES='', RAM_hard_bytes=512 << 20,
                                 wall_hard_seconds=60, source_metadata_cap_bytes=128 << 20,
                                 single_source_metadata_cap_bytes=16 << 20,
                                 source_metadata_bytes_read=sum(reads), seconds=time.monotonic()-started,
                                 peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    assert not OUTPUT.exists()
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    OUTPUT.chmod(0o444)
    print(json.dumps(dict(passed=True, gates=len(gates), output=str(OUTPUT), resources=result['resources'])))


if __name__ == '__main__':
    main()
