"""Default-off Adam6 current/archive/runtime closure and one finite payload pass."""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
import types

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
PREFIX = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-'
TP = 'sft31-current-ten-minute-sustained-resume-20261010-'
JOB_LABEL = 'sft31_current_P2P_fused_pack_integration_resume_20261010_v1'
JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / JOB_LABEL
ACTIVE = JOB / 'worker/candidate'
ROOT_REVIEW = H / (PREFIX + 'root-actual-reader-review-v1.json')
SOURCE = H / (PREFIX + 'actual-source-closure-v1.json')
OUTPUT = H / (PREFIX + 'actual-runtime-closure-v1.json')
FINITE_GATE = H / (PREFIX + 'actual-finite-gate-v1.json')
FINITE = H / (PREFIX + 'actual-finite-closure-v1.json')
CAP = 3346366464
COST = dict(CPU=46, math_threads=1, RAM_bytes=4 * 2**30, wall_seconds=60,
    source_phase_seconds=45, source_archive_bytes=128 * 2**20, max_single_source_bytes=16 * 2**20,
    source_meta_bytes=128 * 2**20, metadata_source_bytes=32 * 2**20,
    finite_payload_bytes=351104240, report_bytes=2 * 2**20, tiny_gate_bytes=32 * 2**10)
PROVIDERS = {
    TP + 'runtime-reader-v4.py': '362fb5fdba6074ad6e91e2a3f795f28198311b21a2c57a2a3fab5dc25310dbe9',
    'sft31-current-attention-centered-BF16-training-resume-20261010-runtime-reader-v2.py': 'da9cf95e32d3f416c7f60b0aa50ce594dbfae516c7e85cbbcd2b891488e567a2',
    'sft31-current-P2P-two-buffer-prefetch-resume-20261010-actual-readout-v1.py': '25945ba2fcae63e17e96f4a2b36a5a67521872cc534a5984a0a1769529f72ef6',
    PREFIX + 'worker-v1.py': '61606fff7da6303c01a3448e23070dd7844d39f29f61f8c9dc56d4c405d06a6a',
    PREFIX + 'controller-v1.py': 'e82f0e3f87deabf17425da3352d9acca2636e28fe87c0ba3e868a3ee1b3f9447'}
_provider_bytes = 0


def require(ok, message):
    if not ok: raise ValueError(message)


def pinned_source(name):
    global _provider_bytes
    raw = (H / name).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == PROVIDERS[name], 'Exact frozen reader/provider: ' + name)
    _provider_bytes += len(raw)
    return raw.decode()


def definition(source, name):
    nodes = [node for node in ast.parse(source).body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name]
    require(len(nodes) == 1, 'One exact retained source definition: ' + name)
    return ast.get_source_segment(source, nodes[0])


def manual_gf(attention, runtime, rank, plan, N):
    require(N == 6 and attention['rank'] == rank and attention['mode'] == 'candidate'
        and attention['completed_update1_export'] and attention['all_owned_class_and_flags_restored']
        and not attention['cleanup_errors'] and not attention['primary_failure_retained']
        and not attention['observer_instrumentation'] and attention['training_updates_expected'] == N
        and len(attention['manual_attention_scopes']) == 1, 'Actual complete six-update GF attention scope')
    scope = attention['manual_attention_scopes'][0]
    c = training_counts(N)
    expected = {'forward': {'local': 100, 'global': 20}, 'backward': {'local': 50, 'global': 10}}
    require(scope['rank'] == rank and scope['mode'] == 'candidate' and scope['completed']
        and scope['manual_calls'] == {str(step): expected for step in range(N + 1)}
        and scope['regions_restored'] == c['manual_regions']
        and scope['manual_mm_ledger'] == {key: c[key] for key in ('forward_mm', 'backward_mm',
            'FP32_output_mm', 'BF16_input_mm', 'analytic_one_key_rows', 'KV_group_adds', 'outer_KV_adds')}
        and scope['registry_restored'] and scope['native_class_unchanged'] and scope['no_P_retention']
        and not scope['secondary_errors'] and not scope['cleanup_errors'] and scope['all_qualification_held']
        and runtime['final_flags'] == [False] * 5 and runtime['original_native_methods_restored'],
        'Every warm/productive manual pass, original products and owned restoration')
    require(0 < scope['maximum_logical_saved_QKV_bytes'] <= 79953920, 'Original allowed QKV logical geometry')
    return {key: scope[key] for key in ('manual_calls', 'regions_restored', 'manual_mm_ledger',
        'packing_ledger', 'fused_ledger', 'fill_ledger', 'incoming_fill', 'final_fill',
        'maximum_logical_saved_QKV_bytes', 'registry_restored', 'native_class_unchanged', 'no_P_retention')}


def bind():
    helpers = types.ModuleType('exact_P2_stream_helpers')
    helpers.__file__ = str(H / 'sft31-current-P2P-two-buffer-prefetch-resume-20261010-actual-readout-v1.py')
    exec(compile(pinned_source(Path(helpers.__file__).name), helpers.__file__, 'exec'), helpers.__dict__)
    original = pinned_source(TP + 'runtime-reader-v4.py')
    strict_start = original.index("        require(attention['completed_update1_export']")
    strict_end = original.index("        cache=runtime['original_native_final_cache']", strict_start)
    source = helpers.replace(original, [
        ("P='" + TP + "'", "P='" + PREFIX + "'"),
        ("COST={'CPU':46,'math_threads':1,'RAM_bytes':4*2**30,'wall_seconds':90,\n      'metadata_source_bytes':128*2**20,'tensor_payload_bytes':0,'report_bytes':2*2**20}", 'COST=_reader_cost'),
        ("LOCAL,LAYER,CAP=2745630720,300367872,3045998592", 'LOCAL,LAYER,CAP=2745630720,300367872,3346366464'),
        ("H/(P+f'preparation-{mode}-v3.json')", "H/(P+f'prepare-{mode}-v1.json')"),
        ("'hold_reason','layer_sharded_binding','inner_mlp_replay')", "'hold_reason','layer_sharded_binding','inner_mlp_replay','centered_attention','fused_attention','two_buffer_prefetch')"),
        ('CONTINUOUS_CURRENT_MLP_COHORT_COMPLETED_ALL_QUALIFICATION_HELD', 'P2P_FUSED_PACK_COMBINED_CONTINUOUS_COMPLETED_ALL_QUALIFICATION_HELD'),
        ("f'GPU-accum-update1-backward-rank{rank}.json'", "f'centered-attention-update1-backward-rank{rank}.json'"),
        ("str(H/(P+'worker-v3.py'))", "str(H/(P+'worker-v1.py'))"),
        (original[strict_start:strict_end], '        manual=manual_gf(attention,runtime,rank,plan,N)\n'),
        ("ready['raw_owner_bytes']==LOCAL", "ready['raw_owner_bytes']==CAP"),
        ("'strict_counts':e['strict']", "'manual_counts':manual"),
        ("s['owner_close_stream_sync_calls']==1", "s['owner_close_stream_sync_calls']==3")])
    runtime = types.ModuleType('private_actual_combined_Adam6_runtime')
    runtime.__file__ = str(H / (TP + 'runtime-reader-v4.py'))
    runtime.__dict__.update(_reader_cost=COST, manual_gf=manual_gf)
    exec(compile(source, __file__ + ':whole_TP_runtime_inverse', 'exec'), runtime.__dict__)
    original_read = runtime.Metadata.read
    def read(self, path, expected=None):
        result = original_read(self, path, expected if expected is not None and 'bytes' in expected else None)
        if expected is not None:
            require(self.pins[str(Path(path).resolve())]['sha256'] == expected['sha256'], 'Exact SHA-only retained provider pin')
        require(self.bytes + _provider_bytes + getattr(self, 'source_bytes', 0) <= COST['source_meta_bytes'], 'Combined source/metadata128MiB')
        return result
    runtime.Metadata.read = read
    layer = runtime.layer
    prefetch = definition(pinned_source(Path(helpers.__file__).name), 'prefetch_stats')
    expected_start = prefetch.index('    expected = [(1,"forward"')
    expected_end = prefetch.index('    require([(r["phase_serial"]', expected_start)
    prefetch = helpers.replace(prefetch, [
        ('== 118', '== 413'), ('== 237\n            and stats', '== 827\n            and stats'),
        ('== 237\n            and stats["raw_peak_bytes"]', '== 827\n            and stats["raw_peak_bytes"]'),
        ('len(ledger) == 237 and [r["ordinal"] for r in ledger] == list(range(237))', 'len(ledger) == 827 and [r["ordinal"] for r in ledger] == list(range(827))'),
        (prefetch[expected_start:expected_end], '    expected = []\n    for repetition in range(7):\n        expected += [(2*repetition+1,"forward",i,i,i != 0) for i in range(0 if repetition == 0 else 1,60)]\n        expected += [(2*repetition+2,"backward",visit,layer,False) for visit,layer in enumerate(range(59,-1,-1)) if visit]\n'),
        ('sum(r["async"] for r in ledger) == 118', 'sum(r["async"] for r in ledger) == 413'),
        ('"async_gathers":118,"synchronous_gathers":119,"represented_byte_scalar_checks":237', '"async_gathers":413,"synchronous_gathers":414,"represented_byte_scalar_checks":827')])
    prefetch_namespace = {**helpers.__dict__, 'CAP': CAP}
    exec(compile(prefetch, __file__ + ':whole_P2_Adam6_ledger_inverse', 'exec'), prefetch_namespace)
    runtime.layer = lambda raw, N: prefetch_namespace['prefetch_stats'](raw, lambda row: layer(row, N))
    finite = definition(pinned_source(Path(helpers.__file__).name), 'finite_pass')
    diagnostic_start = finite.index('    prior = meta.read(')
    diagnostic_end = finite.index('    return dict(', diagnostic_start)
    finite = helpers.replace(finite, [
        ('step = replace(functions["validate_state"], [(\'actual["scalar"] == 6\',\'actual["scalar"] == 1\')])', 'step = functions["validate_state"]'),
        (finite[diagnostic_start:diagnostic_end], '    diagnostic = None\n'),
        ('actual_productive_updates=1,', 'actual_productive_updates=6,'),
        ('all1320_Adam_step_scalars_exactly1=True', 'all1320_Adam_step_scalars_exactly6=True'),
        ('logical_payload_bytes=budget.payload_bytes,', 'logical_payload_bytes=budget.payload_bytes,finite_header_source_bytes=budget.source_bytes,'),
        ('historical_centered_Adam1_hash_diagnostic=diagnostic', 'historical_payload_or_state_comparison=None'),
        ('forward_P2P_prefetch_Adam1_single_pass_tensor_integrity_v1', 'combined_original_six_batch_Adam6_single_pass_tensor_integrity_v1')])
    helpers.ACTIVE, helpers.JOB_LABEL = ACTIVE, JOB_LABEL
    exec(compile(finite, __file__ + ':whole_Adam6_finite_inverse', 'exec'), helpers.__dict__)
    centered = pinned_source('sft31-current-attention-centered-BF16-training-resume-20261010-runtime-reader-v2.py')
    source_ns = dict(Path=Path, hashlib=hashlib, json=json, time=time, require=require, COST=COST)
    exec(compile(definition(centered, 'SourcePass') + '\n\n' + definition(centered, 'source_close'),
        __file__ + ':unchanged_unique_current_archive_hash', 'exec'), source_ns)
    counts_ns = {'require': require}
    exec(compile(definition(pinned_source(PREFIX + 'worker-v1.py'), 'counts'), __file__ + ':exact_count_provider', 'exec'), counts_ns)
    globals()['training_counts'] = counts_ns['counts']
    controller_ns = {'require': require, 'math': runtime.math}
    worker = types.SimpleNamespace(CAP=CAP, counts=training_counts, require=require)
    controller_ns['worker'] = worker
    controller_source = pinned_source(PREFIX + 'controller-v1.py')
    exec(compile(definition(controller_source, 'packed_volume') + '\n\n' + definition(controller_source, 'verify_combined'),
        __file__ + ':unchanged_actual_combined_controller_validator', 'exec'), controller_ns)
    return runtime, helpers, source_ns['source_close'], controller_ns, worker


def compact(path, value, cap=None):
    body = json.dumps(value, separators=(',', ':'), sort_keys=True, allow_nan=False) + '\n'
    require(len(body.encode()) <= (COST['report_bytes'] if cap is None else cap), 'Bounded standalone evidence export')
    with path.open('x') as stream: stream.write(body)
    return dict(path=str(path), bytes=len(body.encode()), sha256=hashlib.sha256(body.encode()).hexdigest())


def close(runtime, helpers, source_close, controller, worker, meta, review):
    plan, manifest = meta.pinned(review['GPU_AP']), meta.pinned(review['GPU_MF'])
    require(plan['job_label'] == JOB_LABEL and plan['sustained_runtime']['mode'] == 'integration'
        and manifest['source_sha256'] == {**plan['source_sha256'], review['GPU_AP']['path']: review['GPU_AP']['sha256']}, 'Exact actual integration AP/MF')
    admission = meta.pinned(review['GPU_source_admission'])
    require(admission['passed'] and admission['AP'] == review['GPU_AP'] and admission['MF'] == review['GPU_MF']
        and admission['source_files'] == len(plan['source_sha256']) and admission['actual_productive_updates_required'] == 6,
        'Actual untouched root admission of this six-update job')
    root_source = meta.pinned(admission['review'])
    require(root_source['source_review_passed'] and root_source['all_qualification_held'], 'Actual root source review')
    helper = root_source['admission_helper']
    require(helper['path'] == str(H / (PREFIX + 'root-admit-v1.py')), 'Separate CPU admission-helper audit pin')
    meta.pinned(helper)
    for name in (PREFIX + 'worker-v1.py', PREFIX + 'controller-v1.py',
        'sft31-current-attention-fused-pack-training-resume-20261010-installer-v1.py',
        'sft31-current-attention-fused-pack-training-resume-20261010-candidate-v1.py',
        'sft31-current-P2P-two-buffer-prefetch-resume-20261010-binding-v1.py',
        'sft31-current-P2P-two-buffer-prefetch-resume-20261010-candidate-v1.py'):
        path = str(H / name)
        require(manifest['source_sha256'][path] == root_source['reviewed_source_sha256'][path], 'Actual imported provider in MF')
    receipt = meta.read(JOB / 'receipt.json')
    require(receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and not receipt.get('timed_out')
        and not receipt.get('resource_violation'), 'Actual successful C0 before current/archive phase')
    archive = source_close(review, meta, plan, manifest, JOB, receipt)
    meta.source_bytes = meta.source_pass.bytes
    require(meta.bytes + _provider_bytes + meta.source_bytes <= COST['source_meta_bytes'], 'Actual source/archive plus metadata128MiB')
    witnesses = []
    for rank in range(6):
        for name in (f'packed-retention-rank{rank}.json', f'inner-MLP-checkpoint-bypass-rank{rank}.json'):
            witness = meta.read(ACTIVE / name)
            if name.startswith('packed-retention'):
                require(witness['executed_SFT_source_sha256'] == plan['source_check']['executed_training_source_sha256']
                    and witness['source_sha256'] == plan['source_sha256'], 'Actual compiled source and full admitted registry on every rank')
            witnesses.append(meta.pins[str((ACTIVE / name).resolve())])
    archive.update(schema='root_actual_training_source_archive_closure_v1',
        executed_training_source_sha256=plan['source_check']['executed_training_source_sha256'],
        actual_receipt=meta.pins[str((JOB / 'receipt.json').resolve())],
        actual_all6_executed_source_witnesses=witnesses)
    archive_pin = compact(SOURCE, archive)
    bound = {**review, 'postrun_source_archive_closure': archive_pin}
    result = runtime.close(bound, meta)
    captured = []
    worker.read, worker.write = meta.read, lambda path, value: captured.append(value)
    controller['verify_combined'](ACTIVE, plan)
    joined = meta.read(ACTIVE / 'all-rank-combined-closure.json')
    require(len(captured) == 1 and joined == captured[0] and joined['passed'], 'Actual six-rank controller closure matches independently revalidated receipts')
    require(all(row['actual_updates'] == 6 and row['layer']['slot_epochs_at_close'] == [617, 210] for row in result['per_rank']),
        'All six continuous slot epochs and terminal update6')
    result.update(schema='combined_original_six_batch_Adam6_runtime_source_closure_v1',
        combined_source_and_runtime_closure_passed=True, packing_fusion_fill_all6_passed=True,
        P2_runtime_order_all6_passed=True, actual_source_archive=archive_pin,
        source_registry_or_archive_rehash_bytes=meta.source_pass.bytes,
        metadata_source_bytes=meta.bytes + _provider_bytes,
        finite_payload_values_held=True, created_utc=datetime.now(timezone.utc).isoformat())
    return result


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--run', action='store_true')
    parser.add_argument('--root-review', type=Path); parser.add_argument('--leases-released', action='store_true'); args = parser.parse_args()
    if not args.run: print('{"default_off":true,"payload_bytes":0,"GPU_calls":0}'); return
    require(not sys.flags.optimize and os.sched_getaffinity(0) == {46} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        and all(os.environ.get(key) == '1' for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')), 'CPU46/math1/empty CVD')
    require(args.root_review == ROOT_REVIEW and args.leases_released
        and not any(path.exists() for path in (SOURCE, OUTPUT, FINITE_GATE, FINITE)), 'One root-reviewed closure after released leases')
    resource.setrlimit(resource.RLIMIT_AS, (COST['RAM_bytes'],) * 2)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Whole source/runtime/finite closure60s'))); signal.alarm(60)
    started = time.monotonic()
    runtime, helpers, source_close, controller, worker = bind()
    meta = runtime.Metadata(); review = meta.read(ROOT_REVIEW)
    require(review['source_review_passed'] and review['root_authorized_after_C0'] and review['leases_released']
        and review['cost'] == COST and review['job_label'] == JOB_LABEL
        and review['reader']['path'] == str(Path(__file__).resolve()), 'Exact root current-reader/source/runtime/finite cost admission')
    meta.pinned(review['reader'])
    result = close(runtime, helpers, source_close, controller, worker, meta, review)
    result.update(CPU_seconds=time.monotonic() - started, GPU_calls=0, framework_imports=0)
    runtime_pin = compact(OUTPUT, result)
    finite_started = time.monotonic()
    finite = helpers.finite_pass(meta, runtime_pin, result['qualification'])
    require(finite['actual_productive_updates'] == 6 and finite['all1320_Adam_step_scalars_exactly6']
        and finite['logical_payload_bytes'] == 351104240 and finite['single_full_payload_pass'], 'Actual complete Adam6 finite return')
    require(meta.bytes + _provider_bytes + meta.source_bytes + finite['finite_header_source_bytes'] <= COST['source_meta_bytes'], 'All logical source/header/metadata inside128MiB')
    finite.update(CPU_seconds=time.monotonic() - finite_started, peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        actual_source_runtime=runtime_pin, source_reader=review['reader'], logical_source_metadata_bytes=meta.bytes + _provider_bytes,
        qualification=result['qualification'])
    gate = dict(schema='combined_Adam6_finite_return_tiny_gate_v1', tensor_integrity_passed=True,
        full_tensor_report_exported=False, actual_productive_updates=6, logical_payload_bytes=351104240,
        single_full_payload_pass=True, all1320_Adam_step_scalars_exactly6=True,
        all_Adam_second_moments_nonnegative=True, terminal_matches_ordered_six_local_parameter_shards=True,
        actual_source_runtime=runtime_pin, actual_source_archive=result['actual_source_archive'],
        terminal=finite['fresh_terminal']['terminal'], rank_states=[row['terminal'] for row in finite['fresh_rank_states']],
        qualification=result['qualification'], scope='Actual finite function returned successfully; large report export remains pending')
    gate_pin = compact(FINITE_GATE, gate, COST['tiny_gate_bytes'])
    temporary = FINITE.with_suffix('.json.tmp')
    finite_pin = compact(temporary, finite)
    os.replace(temporary, FINITE); finite_pin['path'] = str(FINITE)
    signal.alarm(0)
    require(not any(name in sys.modules for name in ('torch', 'triton', 'numpy', 'transformers', 'safetensors', 'vllm')), 'Framework-free closure')
    print(json.dumps(dict(runtime_passed=True, finite_passed=True, actual_productive_updates=6,
        wall_seconds=time.monotonic() - started, source_archive_logical_bytes=meta.source_bytes,
        metadata_source_logical_bytes=meta.bytes + _provider_bytes, finite_payload_logical_bytes=351104240,
        source=result['actual_source_archive'], runtime=runtime_pin, finite_gate=gate_pin, finite=finite_pin)))


if __name__ == '__main__': main()
