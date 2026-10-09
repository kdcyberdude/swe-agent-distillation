"""Synthetic source/schema/FP64-gate checks; no actual prototype output reads."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import resource
import shutil
import struct
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
READER = HERE / 'sft31_pivot_gq_gang_readout_resume_20261008.py'
PREP = HERE / 'sft31-pivot-gq-gang-resume-20261008-readout-preparation-v1.json'


def main():
    began = time.monotonic(); assert sorted(os.sched_getaffinity(0)) == [38, 39]
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2 ** 30, 2 * 2 ** 30))
    spec = importlib.util.spec_from_file_location('gang_reader_proof', READER)
    e = importlib.util.module_from_spec(spec); spec.loader.exec_module(e)
    checks = []
    def check(name, value): assert bool(value), name; checks.append(name)
    def rejects(name, call):
        try: call()
        except (ValueError, KeyError): checks.append(name); return
        raise AssertionError(name + ' accepted')
    def write(path, data):
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n'); return e.sha(path)
    check('source_import_zero_Torch_or_numpy', 'torch' not in sys.modules and 'numpy' not in sys.modules)
    off = subprocess.run([sys.executable, str(READER)], capture_output=True, text=True, check=True)
    check('default_off_no_arrays_or_output', json.loads(off.stdout) ==
        {'dispatch_allowed': False, 'Torch_imported': False, 'arrays_read': False})
    p = e.read(PREP); original = e.read(p['operation_preparation'])
    with tempfile.TemporaryDirectory(prefix='sft31-gang-reader-source-') as temporary:
        tmp = Path(temporary); path = tmp / 'synthetic_gang'; worker = path / 'worker'
        (worker / 'source_snapshots').mkdir(parents=True); (path / 'sources').mkdir()
        prepared = copy.deepcopy(original)
        for inventory in ('fixture_sha256', 'reference_sha256'):
            mock = {}
            for index, (name, expected) in enumerate(prepared[inventory].items()):
                replacement = tmp / f'{inventory}-{index}.opaque'; replacement.write_bytes(b'synthetic represented input hash only')
                mock[str(replacement)] = e.sha(replacement)
            prepared[inventory] = mock
        preparation = tmp / 'preparation.json'; preparation_sha = write(preparation, prepared)
        plan = {**prepared, 'dispatch_allowed': True, 'preparation': str(preparation), 'preparation_sha256': preparation_sha,
            'root_review': {'status': 'synthetic source-only PASS'}}
        plan_path = str(tmp / 'admitted.json'); plan_sha = write(path / 'sources' / 'tmp-plan', plan)
        (path / 'sources' / 'tmp-plan').rename(path / 'sources' / plan_sha)
        sources = {**plan['source_sha256'], plan_path: plan_sha}
        snapshots = {}
        for index, (name, expected) in enumerate(plan['source_sha256'].items()):
            archive = path / 'sources' / expected
            if not archive.exists(): shutil.copyfile(name, archive)
            snapshot = worker / 'source_snapshots' / str(index); shutil.copyfile(archive, snapshot)
            snapshots[name] = {'snapshot': str(snapshot), 'sha256': expected}
        entry = str(HERE / 'sft31_pivot_gq_gang_operation_resume_20261008.py')
        command = [str(e.ROOT / 'benchmarks/.venv/bin/python'), entry, '--plan', plan_path, '--output', '{output}', '--run']
        job = {'kind': 'diagnostic', 'gpus': [3], 'cpu_threads': 2, 'worker_threads': 2, 'max_ram_gib': 8,
            'timeout_seconds': 180, 'max_gpu_memory_mib': {'3': 4096}, 'diagnostic_timing': True,
            'command': command, 'source_sha256': sources}
        job_sha = write(path / 'job.json', job)
        expanded = [s.replace('{output}', str(worker)) for s in command]
        launch = {'job_sha256': job_sha, 'gpus': [3], 'command': expanded, 'source_sha256': sources, 'cores': [0, 1],
            'environment': {'CUDA_VISIBLE_DEVICES': plan['target']['UUID'], 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}}
        receipt = {'gpus': [3], 'command': expanded, 'reason': 'completed', 'exit_code': 0,
            'timed_out': False, 'wall_seconds': 10.}
        write(path / 'launch.json', launch); write(path / 'receipt.json', receipt); write(worker / 'executed-plan.json', plan)
        runtime = {'schema': 'sft31_pivot_gQ_gang_operation_result_v1', 'status': 'completed', 'plan_sha256': plan_sha,
            'worker_sha256': plan['source_sha256'][entry], 'target': plan['target'], 'cohort': plan['cohort'],
            'probability_contract': plan['probability_contract'], 'flags_restored': True, 'CPU_affinity': [0, 1],
            'inherited_leases': [4, 5], 'full_VJP_qualified': False, 'training_quality': 'UNMEASURED', 'promotion': False,
            'performance_comparison': False, 'wall_seconds': 8., 'peak_RSS_bytes': 1024, 'max_allocator_reserved_bytes': 2048,
            'source_snapshots': snapshots}
        write(worker / 'pivot-gang.json', runtime)
        prespec = {**p, 'operation_preparation': str(preparation), 'operation_preparation_sha256': preparation_sha}
        check('full_prospective_root_superset_source_archive_runtime_admitted', e.admission(path, prespec)[1] == plan)
        for key, value in [('wall_seconds', 180.001), ('exit_code', 1), ('timed_out', True)]:
            write(path / 'receipt.json', {**receipt, key: value})
            rejects('receipt_' + key + '_rejects', lambda: e.admission(path, prespec))
        write(path / 'receipt.json', receipt)
        for key, value in [('full_VJP_qualified', True), ('flags_restored', False), ('cohort', {'unexpected': True})]:
            write(worker / 'pivot-gang.json', {**runtime, key: value})
            rejects('runtime_' + key + '_rejects', lambda: e.admission(path, prespec))
        write(worker / 'pivot-gang.json', runtime)
        import numpy as np
        arrays = {name: np.zeros(shape, dtype={'BF16': '<u2', 'F32': '<f4', 'I64': '<i8'}[dtype])
            for name, (dtype, shape) in e.expected_shapes().items()}
        def safetensor(path, arrays):
            entries = {}; offset = 0
            for name, array in arrays.items():
                dtype = e.expected_shapes()[name][0]
                entries[name] = {'dtype': dtype, 'shape': list(array.shape), 'data_offsets': [offset, offset + array.nbytes]}; offset += array.nbytes
            header = json.dumps(entries).encode(); header += b' ' * ((-len(header)) % 8)
            with path.open('wb') as f:
                f.write(struct.pack('<Q', len(header))); f.write(header)
                for array in arrays.values(): f.write(array.tobytes())
        file = tmp / 'tiny-proofs.safetensors'; safetensor(file, arrays)
        parsed = e.proof(file)
        check('all_mixed_BF16_F32_I64_shapes_and_finite_bytes_bound', len(parsed) == len(arrays) and all(v['finite'] for v in parsed.values()))
        arrays['centered_dP_F32'][0, 0, 0, 0] = np.inf; safetensor(file, arrays)
        rejects('any_F32_nonfinite_rejects_full_proof', lambda: e.proof(file))
        arrays['centered_dP_F32'][0, 0, 0, 0] = 0; arrays['native_gQ'][0, 0, 0, 0] = 0x7f80; safetensor(file, arrays)
        rejects('any_BF16_nonfinite_rejects_full_proof', lambda: e.proof(file))
        policy = original['policy']; ref = np.full((4, 3, 512), .5, dtype=np.float64); ref[:, 0] = 0
        actual = ref.copy(); metrics = e.fixed_metrics(ref, actual, policy, [8, 9, 10, 11], [0, 511, 1023])
        check('unchanged_original_global_RMS_anchor_not_subset_recomputed', metrics['original_global_RMS_anchor'] ==
            .000917340027505093 and metrics['subset_RMS_does_not_change_budget'])
        check('exact_synthetic_reference_pass', metrics['element_budget_pass'] and metrics['row_budget_pass'])
        actual[0, 1, 7] += .015625
        metrics = e.fixed_metrics(ref, actual, policy, [8, 9, 10, 11], [0, 511, 1023])
        check('full512feature_significant_failure_preserved', metrics['element_violations'] == 1 and
            metrics['all_element_violations'][0]['head'] == 8 and metrics['all_element_violations'][0]['token'] == 511
            and metrics['all_element_violations'][0]['dim'] == 7)
        actual = ref.copy(); actual[0, 0, 0] = 2 ** -133
        metrics = e.fixed_metrics(ref, actual, policy, [8, 9, 10, 11], [0, 511, 1023])
        check('zero_reference_row_strict_zero_budget_retained', metrics['zero_reference_row_violations'] == 1)
    elapsed = time.monotonic() - began; rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    check('zero_Torch_or_GPU', 'torch' not in sys.modules)
    check('boundedCPUproof', elapsed <= 120 and rss <= 2 * 2 ** 30)
    output = {'schema': 'sft31_pivot_gQ_gang_CPU_readout_source_proof_v1', 'status': 'PASS', 'checks': checks,
        'check_count': len(checks), 'reader_sha256': e.sha(READER), 'prespec_sha256': e.sha(PREP),
        'proof_source_sha256': e.sha(__file__), 'wall_seconds': elapsed, 'peak_RSS_bytes': rss,
        'CPU_affinity': sorted(os.sched_getaffinity(0)), 'Torch_imported': False, 'GPU_calls': 0,
        'actual_candidate_payload_or_error_reads': 0,
        'scope': 'Full synthetic root/source/resource admission with mock opaque represented-input hashes; synthetic mixed-dtype proof buffers and original RMS/ULP/row gate unit checks only. No real candidate inputs/output/errors loaded.'}
    target = HERE / 'sft31-pivot-gq-gang-resume-20261008-readout-CPU-proof-v1.json'
    with target.open('x') as f: json.dump(output, f, indent=2, allow_nan=False); f.write('\n')
    print(json.dumps({'sha256': e.sha(target), 'checks': len(checks), 'wall_seconds': elapsed, 'RSS': rss}))


if __name__ == '__main__': main()
