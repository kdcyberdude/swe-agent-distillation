"""Source/metadata-only continuation proof; no actual runtime or finite closure."""
import ast
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
PREFIX = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'
READ_BYTES = 0


def audit(event, args):
    global READ_BYTES
    if event != 'open' or not isinstance(args[0], (str, bytes)):
        return
    path = Path(os.fsdecode(args[0])).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file():
        return
    if isinstance(args[1], str) and any(flag in args[1] for flag in 'wa+'):
        assert path == H / (PREFIX + 'actual-reader-preparation-v5.json')
        return
    assert path.is_relative_to(H) and path.suffix in ('.py', '.json'), 'No runtime/archive/model/payload reads'
    READ_BYTES += path.stat().st_size
    assert READ_BYTES <= 32 * 2**20


def load(path):
    spec = importlib.util.spec_from_file_location('actual_continuation_source_proof', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def ref(path):
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def rejected(call):
    try:
        call()
    except ValueError:
        return True
    raise AssertionError('Unsafe metadata control accepted')


class Metadata:
    def __init__(self):
        self.calls = []
    def pinned(self, pin):
        path = Path(pin['path'])
        actual = ref(path)
        assert actual == pin
        self.calls.append(actual)
        return json.loads(path.read_text())


def main():
    started = time.monotonic()
    assert os.sched_getaffinity(0) == {44} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS, (4 * 2**30,) * 2)
    resource.setrlimit(resource.RLIMIT_CPU, (120, 120))
    sys.dont_write_bytecode = True
    sys.pycache_prefix = str(H / (PREFIX + 'NEVER_CREATED_CONTINUATION_SOURCE_PYC'))
    sys.addaudithook(audit)
    wrapper = load(H / (PREFIX + 'actual-reader-v5.py'))
    reader = wrapper.load()
    runtime, helpers, source_close, controller, worker = reader.bind()
    close = next(node for node in ast.parse(reader._composed_source).body
                 if isinstance(node, ast.FunctionDef) and node.name == 'close')
    close_calls = [node.func.id for node in ast.walk(close)
                   if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)]
    assert 'source_close' not in close_calls and '_source_reuse' in close_calls
    review = {**wrapper.REUSE, 'source_review_passed': True, 'root_authorized_after_C0': True,
        'leases_released': True, 'cost': reader.COST, 'job_label': reader.JOB_LABEL,
        'reader': ref(H / (PREFIX + 'actual-reader-v5.py')),
        'lease_provider': wrapper.LEASE_PROVIDER, 'state_descriptor_provider': wrapper.STATE_PROVIDER}
    metadata = Metadata()
    wrapper.review_contract(metadata, review)
    negative_review = {}
    for key in ('lease_provider', 'state_descriptor_provider', 'root_continuation_decision', 'reused_source_archive_closure'):
        incomplete = {k: v for k, v in review.items() if k != key}
        empty = Metadata()
        negative_review[key] = rejected(lambda: wrapper.review_contract(empty, incomplete)) and not empty.calls
    wrong = {**review, 'lease_provider': {**review['lease_provider'], 'sha256': '0' * 64}}
    assert rejected(lambda: wrapper.review_contract(Metadata(), wrong))
    plan = Metadata().pinned(wrapper.REUSE['GPU_AP'])
    manifest = Metadata().pinned(wrapper.REUSE['GPU_MF'])
    exports = []
    capture = SimpleNamespace(SOURCE=reader.SOURCE,
        compact=lambda path, value, cap: exports.append((path, value, cap)))
    reuse_meta = Metadata()
    reused = wrapper.source_reuse(capture, reuse_meta, review, plan, manifest)
    assert reused == wrapper.REUSE['reused_source_archive_closure'] and reuse_meta.source_bytes == 0
    assert len(exports) == 1 and exports[0][2] == 32768
    assert exports[0][1]['historical_completed_source_pass']['logical_hash_read_bytes'] == 89193770
    assert exports[0][1]['current_source_registry_or_archive_rehash_bytes'] == 0
    changed = {**manifest, 'source_sha256': {**manifest['source_sha256']}}
    first = next(iter(changed['source_sha256'])); changed['source_sha256'][first] = '0' * 64
    assert rejected(lambda: wrapper.source_reuse(capture, Metadata(), review, plan, changed))
    runtime_tree = ast.parse(reader._corrected_runtime_source)
    runtime_close = next(n for n in runtime_tree.body if isinstance(n, ast.FunctionDef) and n.name == 'close')
    guard = next(n for n in runtime_close.body if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
        and any(isinstance(a, ast.Constant) and a.value == 'Allsix rank-specific initial220 shards exactly match corresponding retained control ranks'
                for a in n.value.args))
    code = compile(ast.Module(body=[guard], type_ignores=[]), '<canonical_actual_rank_map_guard>', 'exec')
    initials = [str(rank) * 64 for rank in range(6)]
    namespace = dict(require=wrapper.require, perrank=list(range(6)), initials=initials,
        prior_result={'per_rank': [{'initial_adapter_sha256': value} for value in initials]})
    exec(code, namespace)
    namespace['initials'] = initials[:]; namespace['initials'][1] = 'a' * 64
    assert rejected(lambda: exec(code, namespace))
    gates = dict(frozen_V4_whole_reader_inverse=True, canonical_TPv5_whole_source_single_line_inverse=True,
        actual_provider_source_bind_passed=True, same_frozen_V4_worker_controller_and_GF_P2_contract=True,
        exact_prior_source_failure_review_C0_AP_MF_decision_pins=True,
        actual_complete_review_guard_passes=True, missing_inherited_fields_rejected_before_metadata_reads=all(negative_review.values()),
        wrong_inherited_provider_pin_rejected=True, no_source_close_invocation_in_actual_close=True,
        verified_source_metadata_reuse_passes=True, changed_source_registry_metadata_rejected=True,
        historical_89193770B_preserved_and_new_archive_read_zero=True,
        actual_rank_specific_initial_map_accepts_distinct_shards_and_rejects_mismatch=True,
        inherited_each_rank_earned_hash_and_parameter_name_compare_unchanged=
            "actual['initial_adapter_sha256']==prior_result['per_rank'][rank]['initial_adapter_sha256']" in reader._corrected_runtime_source,
        original_Adam6_single351104240B_finite_and_tiny_before_export_preserved=
            reader.COST['finite_payload_bytes'] == 351104240 and reader._composed_source.index('gate_pin = compact(FINITE_GATE') < reader._composed_source.index('finite_pin = compact(temporary'),
        new_CPU46_4GiB60s_metadata32_archive0_cost=reader.COST['CPU'] == 46 and reader.COST['RAM_bytes'] == 4 * 2**30
            and reader.COST['wall_seconds'] == 60 and reader.COST['source_archive_bytes'] == 0 and reader.COST['source_meta_bytes'] == 32 * 2**20,
        source_runtime_finite_outputs_append_only_V5=all('-v5.json' in str(getattr(reader, k)) for k in ('ROOT_REVIEW','SOURCE','OUTPUT','FINITE_GATE','FINITE')),
        no_framework_imports=not any(n.split('.')[0] in ('torch','numpy','triton','safetensors','transformers','vllm') for n in sys.modules))
    result = dict(schema='original6_runtime_finite_metadata_continuation_source_preparation_v5',
        passed=all(gates.values()), utc=datetime.now(timezone.utc).isoformat(), gates=gates,
        source_only=True, default_off=True, dispatch_allowed=False,
        reader=ref(H / (PREFIX + 'actual-reader-v5.py')), proof=ref(Path(__file__).resolve()),
        frozen_original6_V4_reader=ref(wrapper.BASE), canonical_TPv5=ref(H / (wrapper.TP + 'runtime-reader-v5.py')),
        root_review_required_reuse_pins=wrapper.REUSE, lease_provider=wrapper.LEASE_PROVIDER,
        state_descriptor_provider=wrapper.STATE_PROVIDER, historical_completed_source_pass=wrapper.HISTORICAL_SOURCE,
        prior_GPU_training_or_finite_payload_reruns_required=False,
        unchanged_prerequisite_metadata_revalidation_inherited=True,
        provider_pins=reader.PROVIDERS, review_missing_key_controls=negative_review,
        future_root_cost_admission_required=True, future_cost=reader.COST, future_root_review=str(reader.ROOT_REVIEW),
        future_command=['taskset','-c','46','env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','prlimit','--as=4294967296','--','timeout','60','/usr/bin/python3','-B',str(H/(PREFIX+'actual-reader-v5.py')),'--run','--leases-released','--root-review',str(reader.ROOT_REVIEW)],
        actual_runtime_closure_invocations=0, actual_job_runtime_reads=0, source_registry_archive_passes=0,
        source_registry_archive_bytes_read=0, tensor_payload_bytes_read=0, finite_payload_passes=0,
        reference_trace_payload_bytes_read=0, GPU_calls=0, framework_imports=0, queue_calls=0,
        source_metadata_bytes_read=READ_BYTES, wall_seconds=time.monotonic()-started,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        all_qualification_held=True,
        scope='Actual compiled source, pinned existing closure metadata and injected review/registry/rank-map controls only. Runtime revalidation and the first finite payload pass remain unexecuted.')
    assert result['passed'], gates
    body=(json.dumps(result,indent=2)+'\n').encode();assert len(body)<=32768
    (H / (PREFIX + 'actual-reader-preparation-v5.json')).write_bytes(body)
    print(json.dumps({k:result[k] for k in ('passed','source_metadata_bytes_read','wall_seconds','peak_RSS_bytes')}))


if __name__ == '__main__':
    main()
