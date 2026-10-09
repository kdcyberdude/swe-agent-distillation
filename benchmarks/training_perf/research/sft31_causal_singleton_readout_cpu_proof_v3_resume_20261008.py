"""Tiny synthetic actual-v3 CPU admission/numerical proof; no retained arrays."""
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
READER = HERE / 'sft31_causal_singleton_readout_v4_resume_20261008.py'
PRESPEC = HERE / 'sft31-causal-singleton-resume-20261008-readout-preparation-v5.json'


def main():
    began = time.monotonic()
    assert sorted(os.sched_getaffinity(0)) == [38, 39]
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2 ** 30, 2 * 2 ** 30))
    spec = importlib.util.spec_from_file_location('singleton_reader_synthetic', READER)
    e = importlib.util.module_from_spec(spec); spec.loader.exec_module(e)
    checks = []
    def check(name, value):
        assert bool(value), name; checks.append(name)
    def rejects(name, call):
        try: call()
        except (ValueError, KeyError, AssertionError): checks.append(name); return
        raise AssertionError(name + ' accepted')
    def write(path, data):
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n'); return e.sha(path)
    check('default_import_has_no_framework_or_numpy', 'torch' not in sys.modules and 'numpy' not in sys.modules)
    result = subprocess.run([sys.executable, str(READER)], text=True, capture_output=True, check=True)
    check('default_off_no_arrays_or_outputs', json.loads(result.stdout) ==
        {'dispatch_allowed': False, 'Torch_imported': False, 'arrays_read': False})
    p = e.read(PRESPEC)
    with tempfile.TemporaryDirectory(prefix='sft31-singleton-source-proof-') as tmp:
        tmp = Path(tmp)
        for physical in (3, 1):
            d = p['devices'][str(physical)]
            manifest = e.read(HERE / f"sft31-causal-singleton-resume-20261008-{'sm89' if physical == 3 else 'sm120'}-manifest-v3.json")
            original = e.read(d['operation_plan'])
            preparation = e.read(d['preparation'])
            prep_path = tmp / f'prep-{physical}.json'; prep_sha = write(prep_path, preparation)
            plan = copy.deepcopy(original); plan['preparation'] = str(prep_path); plan['preparation_sha256'] = prep_sha
            path = tmp / manifest['label']; (path / 'sources').mkdir(parents=True)
            worker = path / 'worker'; (worker / 'source_snapshots').mkdir(parents=True)
            for name, expected in original['source_sha256'].items():
                archived = path / 'sources' / expected
                if not archived.exists(): shutil.copyfile(name, archived)
            # Mock six large manifest-only binary inputs; no retained payload is read.
            for name in list(manifest['source_sha256']):
                if name not in original['source_sha256'] and name != d['operation_plan']:
                    opaque = ('synthetic immutable binary source: ' + name).encode()
                    mocked = e.hashlib.sha256(opaque).hexdigest()
                    (path/'sources'/mocked).write_bytes(opaque)
                    manifest['source_sha256'][name] = mocked
            plan_sha = write(path / 'sources' / 'plan-tmp.json', plan)
            (path / 'sources' / 'plan-tmp.json').rename(path / 'sources' / plan_sha)
            manifest['source_sha256'][d['operation_plan']] = plan_sha
            manifest_sha = write(path / 'job.json', manifest)
            cores = [0, 1] if physical == 3 else [2, 3]
            actual = [s.replace('{output}', str(worker)) for s in manifest['command']]
            launch = {'job_sha256': manifest_sha, 'command': actual, 'gpus': [physical],
                'source_sha256': manifest['source_sha256'], 'cores': cores,
                'environment': {'CUDA_VISIBLE_DEVICES': plan['target']['UUID'], 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}}
            receipt = {'command': actual, 'gpus': [physical], 'reason': 'completed', 'exit_code': 0,
                'timed_out': False, 'resource_violation': None, 'wall_seconds': 12.}
            write(path / 'launch.json', launch); write(path / 'receipt.json', receipt)
            write(worker / 'executed-plan.json', plan)
            snapshots = {}
            for index, (name, expected) in enumerate(plan['source_sha256'].items()):
                snapshot = worker / 'source_snapshots' / str(index)
                shutil.copyfile(path / 'sources' / expected, snapshot)
                snapshots[name] = {'snapshot': str(snapshot), 'sha256': expected}
            runtime = {'schema': 'sft31_causal_singleton_operation_result_v2', 'status': 'completed',
                'plan_sha256': plan_sha, 'worker_sha256': plan['source_sha256'][manifest['command'][1]],
                'target': plan['target'], 'actual_UUID': plan['target']['UUID'],
                'GPU_capability': plan['target']['GPU_capability'], 'CPU_affinity': cores,
                'inherited_leases': [4, 5], 'flags_restored': True, 'training_quality': 'UNMEASURED',
                'promotion': False, 'complete_VJP_qualified': False, 'full_gK_gV_FP64_assessed': False,
                'original_full_gradient_gate_changed': False, 'native_strict_failures_preserved': True,
                'performance_comparison': False, 'wall_seconds': 10., 'peak_RSS_bytes': 1024,
                'max_allocator_allocated_bytes': 1024, 'max_allocator_reserved_bytes': 2048,
                'source_snapshots': snapshots, 'cases': [{'rank': 2}, {'rank': 3}]}
            write(worker / 'singleton-attention.json', runtime)
            prespec = copy.deepcopy(p); prespec['devices'][str(physical)].update(job=str(path),
                manifest_sha256=manifest_sha, operation_plan_sha256=plan_sha,
                preparation=str(prep_path), preparation_sha256=prep_sha)
            check(f'actual_v3_architecture_{physical}_full_source_archive_admission', e.admission(path, prespec)[1] == plan)
            for key, value in [('exit_code', 1), ('wall_seconds', 180.00001), ('timed_out', True)]:
                write(path / 'receipt.json', {**receipt, key: value})
                rejects(f'architecture_{physical}_receipt_{key}_rejected', lambda: e.admission(path, prespec))
            write(path / 'receipt.json', receipt)
            for key, value in [('GPU_capability', [9, 0]), ('actual_UUID', 'wrong'),
                    ('complete_VJP_qualified', True), ('flags_restored', False), ('CPU_affinity', [0])]:
                write(worker / 'singleton-attention.json', {**runtime, key: value})
                rejects(f'architecture_{physical}_runtime_{key}_rejected', lambda: e.admission(path, prespec))
            write(worker / 'singleton-attention.json', runtime)
            altered = copy.deepcopy(launch); altered['environment']['CUBLAS_WORKSPACE_CONFIG'] = ':16:8'
            write(path / 'launch.json', altered)
            rejects(f'architecture_{physical}_changed_deterministic_environment_rejected', lambda: e.admission(path, prespec))
            write(path / 'launch.json', launch)
            wrong = copy.deepcopy(prespec); wrong['devices'][str(physical)]['operation_plan_sha256'] = 'bad'
            rejects(f'architecture_{physical}_wrong_root_plan_pin_rejected', lambda: e.admission(path, wrong))
        import numpy as np
        def tensors(path, change=False, nonfinite=False):
            arrays = {name: np.full(shape, 0x3f00, dtype='<u2') for name, shape in e.proof_info.__globals__['shapes'](2).items()}
            arrays['gQ'][:, :, 0] = 0
            if change: arrays['gQ'][0, 0, 1, 0] += 1
            if nonfinite: arrays['gV'][0, 0, 0, 0] = 0x7f80
            offset = 0; entries = {}
            for name, array in arrays.items():
                entries[name] = {'dtype': 'BF16', 'shape': list(array.shape), 'data_offsets': [offset, offset + array.nbytes]}
                offset += array.nbytes
            raw = json.dumps(entries).encode(); raw += b' ' * ((-len(raw)) % 8)
            with path.open('wb') as stream:
                stream.write(struct.pack('<Q', len(raw))); stream.write(raw)
                for array in arrays.values(): stream.write(array.tobytes())
            return arrays
        a, b, c = [tmp / f'{n}.safetensors' for n in ('a', 'b', 'c')]
        arrays = tensors(a); tensors(b); tensors(c, change=True)
        ai, bi, ci = [e.proof_info(f, 2) for f in (a, b, c)]
        check('all_four_full_tensors_finite_and_shape_checked', all(i['finite'] for i in ai.values()))
        check('repeat_fullbytes_exact', all(v['bytes_exact'] for v in e.compare_proofs(a, ai, b, bi).values()))
        check('single_BF16_coordinate_disagreement_exactcount', e.compare_proofs(a, ai, c, ci)['gQ']['unequal_BF16_elements'] == 1)
        tensors(b, nonfinite=True)
        rejects('full_array_nonfinite_rejected', lambda: e.proof_info(b, 2))
        values = lambda bits: (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        reference = tmp / 'reference.npz'
        np.savez(reference, rows=np.array([0, 1]), heads=np.arange(32),
            reference64=values(arrays['gQ'][0]), forward64=values(arrays['Y'][0].transpose(1, 0, 2)))
        case = {'FP64_proof': str(reference), 'fixed_reference_rows': [0, 1], 'reference_heads': list(range(32))}
        assessed = e.accuracy(a, case, p['policy'])
        check('original_fixed_gQ_and_forward_FP64_helper_passes_tiny_exact_input',
            all(m['element_budget_pass'] and m['row_budget_pass'] for m in assessed.values()))
        rows = e.largest_rows(c, a, 'gQ')
        check('whole_array_largest_disagreement_row_located', rows[0]['head'] == 0 and rows[0]['token'] == 1 and rows[0]['unequal_elements'] == 1)
        with a.open('r+b') as stream:
            start = ai['gQ']['data_start']; stream.seek(start); stream.write(struct.pack('<H', 1))
        assessed = e.accuracy(a, case, p['policy'])
        check('zero_reference_row_retains_strict_zero_budget_failure', assessed['gQ']['exact_zero_reference_row_failures'] == 1)
    elapsed = time.monotonic() - began; rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    check('zero_Torch_and_GPU', 'torch' not in sys.modules)
    check('bounded_CPU_proof', elapsed <= 120 and rss <= 2 * 2 ** 30)
    result = {'schema': 'sft31_causal_singleton_CPU_readout_source_proof_v1', 'status': 'PASS',
        'checks': checks, 'check_count': len(checks), 'reader_sha256': e.sha(READER),
        'prespec_sha256': e.sha(PRESPEC), 'proof_source_sha256': e.sha(__file__),
        'wall_seconds': elapsed, 'peak_RSS_bytes': rss, 'CPU_affinity': sorted(os.sched_getaffinity(0)),
        'Torch_imported': False, 'GPU_calls': 0, 'actual_candidate_payload_or_error_reads': 0,
        'scope': 'Actual v3 contract/source closure on both identities admitted synthetically; tiny full BF16/NPZ proofs only, no native/candidate retained fixtures or new operation outputs.'}
    target = HERE / 'sft31-causal-singleton-resume-20261008-readout-CPU-proof-v1.json'
    with target.open('x') as stream: json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'sha256': e.sha(target), 'checks': len(checks), 'wall_seconds': elapsed, 'peak_RSS': rss}))


if __name__ == '__main__':
    main()
