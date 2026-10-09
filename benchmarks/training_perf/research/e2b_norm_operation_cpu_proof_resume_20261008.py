"""Stdlib-only default-off, actual-metadata and synthetic-admission checks."""
import argparse
import ast
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--SM89-plan', type=Path, required=True)
    parser.add_argument('--SM120-plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    assert sorted(os.sched_getaffinity(0)) == [38, 39]
    plans = [json.loads(path.read_text()) for path in (args.SM89_plan, args.SM120_plan)]
    worker = Path(plans[0]['worker'])
    assert all(p['worker'] == str(worker) and not p['dispatch_admitted'] for p in plans)
    spec = importlib.util.spec_from_file_location('_norm_operation_cpu_proof', worker)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    checks = []
    def passed(name):
        checks.append(name)
    def rejects(plan, label):
        try:
            module.admitted(plan)
        except (ValueError, KeyError):
            passed(label)
        else:
            raise AssertionError(label + ' was admitted')
    with tempfile.TemporaryDirectory(prefix='e2b_norm_operation_cpu_proof_') as temp:
        directory = Path(temp)
        untouched = directory / 'must-not-exist'
        default = subprocess.run([sys.executable, str(worker), '--output', str(untouched)],
                                 capture_output=True, text=True, timeout=10)
        assert default.returncode == 0 and json.loads(default.stdout)['Torch_imports'] == 0 and not untouched.exists()
        passed('defaultoff_no_Torch_GPU_payload_or_output')
        for path, plan in zip((args.SM89_plan, args.SM120_plan), plans):
            denied = subprocess.run([sys.executable, str(worker), '--plan', str(path),
                                     '--output', str(untouched), '--run'], capture_output=True, text=True, timeout=10)
            assert denied.returncode != 0 and 'no GPU dispatch admission' in denied.stderr and not untouched.exists()
            passed('false_dispatch_refuses_before_import_or_output_' + str(plan['resources']['physical_GPU']))
            for case in plan['cases']:
                tokens, rows = module.checked_geometry(case['admitted_metadata'], case)
                assert tokens == 7892 and rows > 0
                passed('actual_geometry_' + str(plan['resources']['physical_GPU']) + '_' + case['kind'])
        original_env = os.environ.get('CUDA_VISIBLE_DEVICES')
        try:
            for original in plans:
                plan = copy.deepcopy(original)
                plan['dispatch_admitted'] = True
                job = directory / ('fake-capture-' + str(plan['resources']['physical_GPU']))
                (job / 'worker').mkdir(parents=True)
                fixture = job / 'worker/rank2.norm-cases.safetensors'
                fixture.write_bytes(b'toy')
                fake = {'schema': 'e2b_actual_norm_capture_readout_v1',
                    'status': 'NATIVE_NORM_FIXTURES_SOURCE_AND_TRAJECTORY_ADMITTED',
                    'capture': str(job), 'captured_rank': 2, 'captured_update': 1,
                    'native_gX_retained': False, 'automatic_promotion': False,
                    'cases': [c['admitted_metadata'] for c in plan['cases']],
                    'fixture': {'file_sha256': sha(fixture)}, 'evidence_sha256': {}}
                admission = job / 'fake-admission.json'
                dump(admission, fake)
                plan.update({'capture_job': str(job), 'capture_admission': str(admission),
                             'capture_admission_sha256': sha(admission),
                             'fixture': str(fixture), 'fixture_sha256': sha(fixture)})
                plan['source_sha256'] = {str(admission): sha(admission), str(worker): sha(worker),
                                         plan['policy']: sha(plan['policy'])}
                os.environ['CUDA_VISIBLE_DEVICES'] = plan['uuid']
                assert module.admitted(plan)['captured_rank'] == 2
                passed('synthetic_metadata_only_admission_GPU' + str(plan['resources']['physical_GPU']))
                for key, value, name in (
                        ('uuid', 'GPU-wrong', 'UUID_guard'),
                        ('GPU_capability', [9, 0], 'architecture_guard'),
                        ('CPU_affinity_mode', 'overwrite_affinity', 'inherited_CPU_guard')):
                    bad = copy.deepcopy(plan); bad[key] = value; rejects(bad, name)
                bad = copy.deepcopy(plan); bad['resources']['physical_GPU'] = 6; rejects(bad, 'GPU6_guard')
                bad = copy.deepcopy(plan); bad['resources']['RAM_GiB'] = 8; rejects(bad, 'host_RAM_guard')
                bad = copy.deepcopy(plan); bad['resources']['external_timeout_seconds'] = 180; rejects(bad, 'wall_guard')
                bad = copy.deepcopy(plan); bad['supplementary_cohorts']['maximum_new_rows_per_case_output'] = 128
                rejects(bad, 'per_output64row_guard')
                bad = copy.deepcopy(plan); bad['prospective_accuracy_policy']['BF16_ULP_multiplier'] = 2
                rejects(bad, 'unchanged_tolerance_guard')
                bad = copy.deepcopy(plan); bad['fixture_sha256'] = '0' * 64; rejects(bad, 'fixture_byte_guard')
        finally:
            if original_env is None:
                os.environ.pop('CUDA_VISIBLE_DEVICES', None)
            else:
                os.environ['CUDA_VISIBLE_DEVICES'] = original_env
    template = plans[0]['cases'][0]
    for mutate, label in (
            (lambda c: c.update(weight_requires_grad=True), 'actual_frozenW_guard'),
            (lambda c: c.update(eps=1e-5), 'epsilon_guard'),
            (lambda c: c.update(incoming_observations=2), 'oneincoming_guard'),
            (lambda c: c['tensors'][c['module'] + '.W'].update(dtype='F32'), 'no_W_precision_cast_guard'),
            (lambda c: c['tensors'][c['module'] + '.gY'].update(finite=False), 'finite_operand_guard')):
        observed = copy.deepcopy(template['admitted_metadata']); mutate(observed)
        try:
            module.checked_geometry(observed, template)
        except ValueError:
            passed(label)
        else:
            raise AssertionError(label)
    tree = ast.parse(worker.read_text())
    calls = [ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)]
    assert calls.count('torch.autograd.grad') == 1 and calls.count('candidate.forward') == 1 and calls.count('candidate.backward') == 1
    assert not any('Optimizer' in x or x.endswith('step') or 'AutoModel' in x or 'cuda.Event' in x for x in calls)
    assert 'os.sched_setaffinity' not in calls and 'torch' not in sys.modules and 'triton' not in sys.modules
    passed('original_native_localautograd_and_candidate_API_only_no_timing_or_affinity_rewrite')
    result = {'schema': 'e2b_native_fused_norm_operation_CPU_proof_v1', 'PASS': True,
              'worker_sha256': sha(worker), 'proof_source_sha256': sha(__file__),
              'plan_sha256': {str(p): sha(p) for p in (args.SM89_plan, args.SM120_plan)},
              'checks': checks, 'check_count': len(checks),
              'actual_fixture_payload_reads': 0, 'native_or_candidate_outputs_read': 0,
              'Torch_imports': 0, 'GPU_calls': 0,
              'synthetic_fixture_bytes': 3, 'CPU_affinity': sorted(os.sched_getaffinity(0)),
              'wall_seconds': time.monotonic() - started,
              'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
              'limitations': 'Runtime CUDA/Triton execution, allocation caps, exact replay and numerical accuracy remain unmeasured; fake admission tests exercise guards with toy bytes only.'}
    assert result['wall_seconds'] <= 120 and result['peak_RSS_bytes'] <= 2 * 1024**3
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'PASS': True, 'checks': len(checks), 'wall_seconds': result['wall_seconds'],
                      'peak_RSS_bytes': result['peak_RSS_bytes']}))


if __name__ == '__main__':
    main()
