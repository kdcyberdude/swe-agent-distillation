"""Create-only stdlib source and synthetic receipt/byte/grid proof."""
import ast
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import runpy
import struct
import sys
import tempfile
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


class Bits:
    def __init__(self, values):
        self.values = list(values)

    def __and__(self, mask):
        return Bits(value & mask for value in self.values)

    def __eq__(self, value):
        return [item == value for item in self.values]

    def __ne__(self, other):
        return [a != b for a, b in zip(self.values, other.values)]


def main():
    begin = time.monotonic()
    assert sorted(os.sched_getaffinity(0)) == [38, 39]
    reader = HERE / 'sft31_deterministic_attention_readout_resume_20261008.py'
    namespace = runpy.run_path(str(reader), run_name='source_test_only')
    checks = []

    def check(name, condition):
        assert condition, name
        checks.append(name)

    def rejected(name, callback):
        try:
            callback()
        except (ValueError, KeyError, AssertionError):
            checks.append(name)
        else:
            raise AssertionError(name)

    tree = ast.parse(reader.read_text())
    top_imports = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]
    check('default_off_stdlib_top_level', not any('numpy' in ast.unparse(node) or 'torch' in ast.unparse(node) for node in top_imports))
    check('no_Torch_or_model_import_anywhere', not any(isinstance(node, (ast.Import, ast.ImportFrom))
        and any(word in ast.unparse(node) for word in ('import torch', 'from torch', 'transformers', 'safetensors.torch')) for node in ast.walk(tree)))
    check('reuse_original_metrics_call', any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id == 'metrics' and ast.unparse(node) == 'metrics(reference, values(raw), rows, heads, policy)' for node in ast.walk(tree)))
    with tempfile.TemporaryDirectory(prefix='sft31-reader-proof-') as temporary:
        directory = Path(temporary)
        target, output, argv = directory / 'unused', io.StringIO(), sys.argv
        try:
            sys.argv = [str(reader), '--output', str(target)]
            with contextlib.redirect_stdout(output):
                namespace['main']()
        finally:
            sys.argv = argv
        check('default_off_no_output_no_framework', not target.exists() and json.loads(output.getvalue())['framework_imports'] == 0
            and all(name not in sys.modules for name in ('torch', 'numpy', 'transformers')))
        fake_numpy = SimpleNamespace(frombuffer=lambda block, dtype: Bits(value[0] for value in struct.iter_unpack('<H', block)),
            any=lambda values: any(values), count_nonzero=lambda values: sum(bool(value) for value in values))
        sys.modules['numpy'] = fake_numpy
        try:
            def proof(path, change=None, nonfinite=False, dtype='BF16', trailing=False):
                entries, payload, offset = {}, bytearray(), 0
                for name, shape in namespace['shapes'](1).items():
                    count = __import__('math').prod(shape)
                    data = bytearray(count * 2)
                    if name == change:
                        data[:2] = struct.pack('<H', 0x8000)
                    if name == 'gQ' and nonfinite:
                        data[:2] = struct.pack('<H', 0x7f80)
                    entries[name] = {'dtype': dtype, 'shape': shape, 'data_offsets': [offset, offset + len(data)]}
                    payload += data; offset += len(data)
                encoded = json.dumps(entries).encode()
                path.write_bytes(struct.pack('<Q', len(encoded)) + encoded + payload + (b'x' if trailing else b''))
            a, b = directory / 'a.safe', directory / 'b.safe'
            proof(a); proof(b)
            ai, bi = namespace['proof_info'](a, 1), namespace['proof_info'](b, 1)
            equal = namespace['compare_proofs'](a, ai, b, bi)
            check('all_four_BF16_tensors_bytes_exact', all(value['bytes_exact'] for value in equal.values()))
            proof(b, change='gQ'); bi = namespace['proof_info'](b, 1)
            changed = namespace['compare_proofs'](a, ai, b, bi)
            check('negative_zero_byte_difference_diagnostic', changed['gQ']['unequal_BF16_elements'] == 1
                and changed['gQ']['accuracy_or_quality_gate'] is False and all(changed[name]['bytes_exact'] for name in ('Y', 'gK', 'gV')))
            proof(b, nonfinite=True)
            rejected('reject_nonfinite_BF16', lambda: namespace['proof_info'](b, 1))
            proof(b, dtype='F32')
            rejected('reject_wrong_result_dtype', lambda: namespace['proof_info'](b, 1))
            proof(b, trailing=True)
            rejected('reject_unaccounted_trailing_bytes', lambda: namespace['proof_info'](b, 1))
            b.write_bytes(b'bad')
            rejected('reject_truncated_header', lambda: namespace['header'](b))
        finally:
            del sys.modules['numpy']
        trace = directory / 'trace.json'
        def events(grid, count):
            return {'traceEvents': [{'cat': 'kernel', 'name': 'fmha_cutlassB_f32_original', 'args': {'grid': grid}}] * count}
        for tokens, count in ((1024, 8), (2047, 16)):
            trace.write_text(json.dumps(events([1, 4, 1], count)))
            check('actual_grid_count_T' + str(tokens), namespace['kernels'](trace, tokens)['num_splits_key'] == 1)
        for label, grid, count in (('split16', [16, 4, 1], 8), ('wrong_heads', [1, 8, 1], 8), ('missing_kernel', [1, 4, 1], 0)):
            trace.write_text(json.dumps(events(grid, count)))
            rejected('reject_' + label, lambda: namespace['kernels'](trace, 1024))
        check('unique_argument_parser', namespace['argument'](['--plan', 'sealed.json'], '--plan') == 'sealed.json')
        rejected('reject_duplicate_plan_argument', lambda: namespace['argument'](['--plan', 'a', '--plan', 'b'], '--plan'))
        rejected('reject_missing_argument_value', lambda: namespace['argument'](['--plan'], '--plan'))
        job_root = directory / 'job'
        archive, worker_root = job_root / 'sources', job_root / 'worker'
        archive.mkdir(parents=True); worker_root.mkdir()
        entry = HERE / 'sft31_deterministic_attention_resume_20261008.py'
        entry_digest = sha(entry)
        baseline = {'schema': 'sft31_deterministic_attention_operation_resume_20261008_v1',
            'dispatch_allowed': False, 'source_sha256': {str(entry): entry_digest},
            'preparation_sha256': 'f' * 64, 'sequence': ['deterministic', 'deterministic'],
            'budget': {'CPU_threads': 2, 'host_RAM_GiB': 4, 'GPU_NVML_added_GiB': 8,
                'wall_seconds': 120, 'UUID': 'synthetic-UUID'}}
        baseline_path, operation_path = directory / 'baseline.json', directory / 'operation.json'
        write(baseline_path, baseline)
        operation = {**baseline, 'dispatch_allowed': True}
        write(operation_path, operation)
        operation_digest = sha(operation_path)
        (archive / entry_digest).write_bytes(entry.read_bytes())
        (archive / operation_digest).write_bytes(operation_path.read_bytes())
        (worker_root / 'executed-plan.json').write_bytes(operation_path.read_bytes())
        snapshot = worker_root / 'entry.snapshot.py'
        snapshot.write_bytes(entry.read_bytes())
        command = [sys.executable, str(entry), '--plan', str(operation_path), '--output', '{output}', '--run']
        job = {'label': 'synthetic-source-proof', 'command': command, 'gpus': [3],
            'cpu_threads': 2, 'worker_threads': 2, 'max_ram_gib': 4, 'max_gpu_memory_mib': {'3': 8192},
            'timeout_seconds': 120, 'source_sha256': {str(entry): entry_digest, str(operation_path): operation_digest}}
        write(job_root / 'job.json', job)
        manifest_path = directory / 'manifest.json'
        write(manifest_path, job)
        actual_command = [value.replace('{output}', str(worker_root)) for value in command]
        launch = {'job_sha256': sha(job_root / 'job.json'), 'gpus': [3], 'source_sha256': job['source_sha256'], 'command': actual_command}
        receipt = {'exit_code': 0, 'reason': 'completed', 'timed_out': False, 'gpus': [3], 'wall_seconds': 10., 'command': actual_command}
        write(job_root / 'launch.json', launch); write(job_root / 'receipt.json', receipt)
        runtime = {'schema': 'sft31_deterministic_attention_operation_result_resume_20261008_v1',
            'status': 'completed', 'plan_sha256': operation_digest, 'preparation_sha256': baseline['preparation_sha256'],
            'flags_restored': True, 'physical_GPU': 3, 'CUDA_visible_UUID': 'synthetic-UUID', 'CPU_affinity': [0, 1],
            'training_quality': 'UNMEASURED', 'numerical_promotion': False, 'original_full_gradient_gate_changed': False,
            'wall_seconds': 8., 'peak_RSS_bytes': 2 ** 20, 'max_allocator_allocated_bytes': 2 ** 20,
            'max_allocator_reserved_bytes': 2 * 2 ** 20,
            'source_snapshots': {str(entry): {'snapshot': str(snapshot), 'sha256': entry_digest}},
            'cases': [{'rank': 2}, {'rank': 3}]}
        runtime_path = worker_root / 'deterministic-attention.json'
        write(runtime_path, runtime)
        synthetic_plan = {'expected_manifest': str(manifest_path), 'expected_manifest_sha256': sha(manifest_path),
            'expected_operation_plan_sha256': operation_digest, 'operation_preparation_plan': str(baseline_path),
            'operation_preparation_plan_sha256': sha(baseline_path)}
        check('complete_synthetic_queue_source_runtime_admission', namespace['admission'](job_root, synthetic_plan)[3]['wall_seconds'] == 10.)
        for name, changed in [('over120s', {**receipt, 'wall_seconds': 121.}),
                ('timeout', {**receipt, 'timed_out': True}), ('nonzero_exit', {**receipt, 'exit_code': 1})]:
            (job_root / 'receipt.json').write_text(json.dumps(changed))
            rejected('reject_' + name, lambda: namespace['admission'](job_root, synthetic_plan))
        (job_root / 'receipt.json').write_text(json.dumps(receipt))
        for name, changed in [('flags_not_restored', {**runtime, 'flags_restored': False}),
                ('over4GiB', {**runtime, 'peak_RSS_bytes': 4 * 2 ** 30 + 1}),
                ('over7GiB_allocator', {**runtime, 'max_allocator_reserved_bytes': 7 * 2 ** 30 + 1}),
                ('quality_promotion', {**runtime, 'training_quality': 'QUALIFIED'})]:
            runtime_path.write_text(json.dumps(changed))
            rejected('reject_' + name, lambda: namespace['admission'](job_root, synthetic_plan))
    manifest = HERE / 'sft31-deterministic-attention-resume-20261008-operation-manifest-v3.json'
    operation = HERE / 'sft31-deterministic-attention-resume-20261008-operation-admitted-plan-v3.json'
    preparation = HERE / 'sft31-deterministic-attention-resume-20261008-operation-plan-preparation-v2.json'
    retained = HERE.parents[1] / 'results/training_perf/gpu_queue/jobs/sft31_actual_sdpa_repeatability_gpu3_v1/sdpa-repeatability-readout-v1.json'
    assert retained.exists()
    plan = {'schema': 'sft31_deterministic_attention_readout_preparation_resume_20261008_v1',
        'reader_sha256': sha(reader), 'expected_manifest': str(manifest), 'expected_manifest_sha256': sha(manifest),
        'expected_operation_plan_sha256': sha(operation), 'operation_preparation_plan': str(preparation),
        'operation_preparation_plan_sha256': sha(preparation), 'retained_replay_readout': str(retained),
        'retained_replay_readout_sha256': sha(retained),
        'numerical_source_sha256': {str(HERE / name): sha(HERE / name) for name in
            ('sft31_sdpa_fp64_reference_v1.py', 'sft31_attention_tail_audit_v1.py')},
        'original_policy': json.loads(operation.read_text())['policy'],
        'CPU_resources': {'affinity': [38, 39], 'CPU_threads': 2, 'RAM_GiB': 2, 'worker_deadline_seconds': 110, 'queue_timeout_seconds': 120},
        'prespecified_before_new_errors': True, 'strict_failure_verdicts_preserved': True,
        'numerical_promotion': False, 'training_quality': 'UNMEASURED', 'admitted_performance_evidence': False,
        'decision': 'Verify exact executed global attention contract/cost, stream four-output same-implementation bytes versus both new repeats and retained stage2, independently recompute unchanged original sampled FP64 gates. No new tolerance or promotion.'}
    check('original_policy_exact', plan['original_policy'] == json.loads((HERE / 'sft31-selected-sdpa-reference-plan-v1.json').read_text())['policy'])
    check('no_framework_or_actual_arrays_loaded', all(name not in sys.modules for name in ('torch', 'numpy', 'transformers', 'safetensors')))
    plan_path = HERE / 'sft31-deterministic-attention-resume-20261008-readout-preparation-v1.json'
    write(plan_path, plan)
    report = {'schema': 'sft31_deterministic_attention_readout_cpu_proof_resume_20261008_v1', 'status': 'PASS_SOURCE_SYNTHETIC_ONLY',
        'checks': checks, 'reader_sha256': sha(reader), 'proof_source_sha256': sha(Path(__file__)), 'reader_plan_sha256': sha(plan_path),
        'scope': 'Stdlib source/default-off/parser checks; fake NumPy over small synthetic BF16 byte files checks finite/hash/byte contracts. Synthetic raw grids only. No actual queue outputs, references, frameworks, tensors, models or GPU loaded.',
        'resources': {'CPU_affinity': sorted(os.sched_getaffinity(0)), 'elapsed_seconds': time.monotonic() - begin,
            'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            'framework_imports': 0, 'actual_tensor_reads': 0, 'GPU_calls': 0}}
    assert report['resources']['elapsed_seconds'] <= 120 and report['resources']['peak_RSS_bytes'] <= 2 * 2 ** 30
    report_path = HERE / 'sft31-deterministic-attention-resume-20261008-readout-cpu-proof-v1.json'
    write(report_path, report)
    print(json.dumps({'checks_passed': len(checks), 'reader_sha256': sha(reader), 'reader_plan_sha256': sha(plan_path),
        'CPU_proof_sha256': sha(report_path), 'resources': report['resources']}))


if __name__ == '__main__':
    main()
