"""Bind the original independent q5 numerics to the prospective q3 operation."""
import ast
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
CODE = ROOT / 'benchmarks/training_perf'
spec = importlib.util.spec_from_file_location('query3_preparation', HERE / 'prepare.py')
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)


if __name__ == '__main__':
    original = HERE.parent / 'close_query5_v316.py'
    tree = ast.parse(original.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'numeric_worker')
    source = ast.get_source_segment(original.read_text(), node) + '\n'
    with (HERE / 'original_numeric_worker.py').open('x') as stream:
        stream.write(source)
    artifacts = "capture,output=Path('/capture'),Path('/results')\n    artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in output.iterdir() if p.is_file()}"
    extra_checks = '''values={backend:samples[label+'.'+mode+'.'+backend] for backend in ('native','query3_M32')}
            assert row['all_full_outputs_finite'] and row['own_graph_eager_words_exact']
            assert all(bool(torch.isfinite(value).all()) for value in values.values())
            if mode == 'cuda_graph':
                assert all(torch.equal(value.view(torch.int16),samples[label+'.eager.'+backend].view(torch.int16))
                           for backend,value in values.items())'''
    derivations = [prep.derive(HERE / 'original_numeric_worker.py', HERE / 'numeric_worker.py', [
        ('query5', 'query3'), ('(1,2,3,4)', '(1,2,4,5)'),
        ('near32k_q5_contexts', 'near32k_q3_contexts'), ('n-59+i%60', 'n-61+i%62'),
        ('range(length-5,length)', 'range(length-3,length)'),
        ('counts=[2,5,3,2,5,3,2,5]', 'counts=[1,3,2,1,3,2,1,3]'),
        ('torch.ones((5,4096)', 'torch.ones((3,4096)'),
        ("capture,output=Path('/capture'),Path('/results')", artifacts),
        ("values={backend:samples[label+'.'+mode+'.'+backend] for backend in ('native','query3_M32')}", extra_checks),
        ("if row['timings']:\n            assert passed",
         "if row['timings']:\n            assert set(row['timings']) == {'eager','cuda_graph'}\n            assert all(set(backends) == {'native','query3_M32'} and all(set(states) == {'warm','evicted_256MiB'} for states in backends.values()) for backends in row['timings'].values())\n            assert passed"),
        ('return dict(numerical_samples_rederived=True,',
         'return dict(raw_artifacts=artifacts,numerical_samples_rederived=True,')])]
    full = CODE / 'inference_adk_qat_global_full_closure.py'
    node = next(n for n in ast.parse(full.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == 'numeric_worker')
    old_numeric = ast.get_source_segment(full.read_text(), node)
    worker = CODE / 'inference_adk_qat_query3_closure.py'
    derivations.append(prep.derive(full, worker, [
        ('two fixed near32K full-value operation attempts', 'two fixed near32K three-query operation attempts'),
        ("BACKENDS = ('native', 'tile32_w4_s3', 'FULL64')", "BACKENDS = ('native', 'query3_M32')"),
        ("LABELS = ['four31k_contexts_q2048', 'eight31k_contexts_q1024',\n          'causal_boundary_context64', 'causal_boundary_context257']",
         "LABELS = ['native_guard_q'+str(c) for c in (1,2,4,5)] + ['near32k_q3_contexts'+str(c) for c in (64,80,128)] + ['ragged_causal_boundaries','finite_negative_scores']"),
        (old_numeric, (HERE / 'numeric_worker.py').read_text().rstrip()),
        ("medians['tile32_w4_s3'][state] / medians['FULL64'][state]",
         "medians['native'][state] / medians['query3_M32'][state]"),
        ('global_attention_full_value_v502_cache', 'query3_M32_v502_cache'),
        ('runs_global_full_', 'runs_query3_M32_'), ('e2b-full-close-', 'e2b-query3-close-'),
        ("r['M32_over_FULL64_GPU_ratio']", "r['native_over_candidate_GPU_ratio']"),
        ("numeric['cases'][:2]", "[case for case in numeric['cases'] if case['label'].startswith('near32k_q3_contexts')]"),
        ('original_M32_graph_ratios=ratios', 'original_native_graph_ratios=ratios'),
        ('len(ratios) == 4', 'len(ratios) == 6'),
        ('whole_model_trial_admitted=False, useful_MFU_qualified=False, task_quality_qualified=False,',
         "shortlisted_context_counts=[int(case['label'].removeprefix('near32k_q3_contexts')) for case in numeric['cases'] if case['label'].startswith('near32k_q3_contexts') and min(case['native_over_candidate_GPU_ratio']['cuda_graph'].values()) >= 1.10] if passed else [],\n            whole_model_trial_admitted=False, useful_MFU_qualified=False, task_quality_qualified=False,")]))
    tests = CODE / 'test_inference_adk_qat_query3_closure.py'
    derivations.append(prep.derive(CODE / 'test_inference_adk_qat_global_full_closure.py', tests, [
        ('inference_adk_qat_global_full_closure', 'inference_adk_qat_query3_closure'),
        ("{'native': 100.0, 'tile32_w4_s3': 10.0, 'FULL64': 9.5}", "{'native': 10.0, 'query3_M32': 9.5}"),
        ('FULL64', 'query3_M32'),
        ('test_compares_with_qualified_M32_instead_of_slow_native', 'test_compares_with_current_native_three_query_control')]))
    sys.path.insert(0, str(CODE))
    result = subprocess.run([sys.executable, '-B', '-m', 'unittest', tests.stem],
                            cwd=CODE, capture_output=True, text=True, timeout=30)
    (HERE / 'closure_CPU_tests.log').write_text(result.stdout + result.stderr)
    result.check_returncode()
    assert 'Ran 7 tests' in result.stderr
    prep.write(HERE / 'closure_derivation.json', dict(passed=True, derivations=derivations,
        original_q5_closure_source=str(original), original_q5_closure_sha256=prep.sha(original),
        original_numeric_function_sha256=prep.sha(HERE / 'original_numeric_worker.py'),
        original_FP64_limits_and_timing_recomputation_unchanged=True,
        both_terminal_attempts_retained_before_numeric_audit=True, added_finite_own_graph_checks=True))
    prep.write(HERE / 'closure_CPU_controls.json', dict(passed=True, tests=7, exit_code=0,
        log_sha256=prep.sha(HERE / 'closure_CPU_tests.log'), GPU_executed=False))
    prep.write(HERE / 'closure_contract.json', dict(cpu_threads=1, max_ram_gib=8,
        timeout_seconds=480, numeric_child_seconds=180, per_child_cleanup_seconds=15,
        no_GPU_devices=True, pinned_image=True, independent_FP64_recomputation=True,
        decision='Retain both terminal attempts before fresh FP64/sample/median verification. '
            'Require every original numerical case and at least1.10 graph gain in both cache states '
            'per shortlisted architecture/context count. No automatic model or serving admission.'))
    extras = [Path(__file__), original, full, worker, tests, HERE / 'original_numeric_worker.py',
        HERE / 'numeric_worker.py', HERE / 'closure_derivation.json', HERE / 'closure_CPU_controls.json',
        HERE / 'closure_CPU_tests.log', HERE / 'closure_contract.json']
    pins = {}
    for arch in ('sm120', 'sm89'):
        path = HERE / (arch + '_job.json')
        job = prep.read(path)
        shutil.copyfile(path, HERE / ('initial_' + arch + '_job.json'))
        spec = prep.read(HERE / (arch + '_spec.json'))
        job['runtime_inputs_sha256'] = {p: digest for p, digest in spec['source_sha256'].items()
                                      if not Path(p).is_relative_to(ROOT)}
        assert len(job['runtime_inputs_sha256']) == 2
        job['source_sha256'].update({str(p): prep.sha(p) for p in extras})
        path.write_text(json.dumps(job, indent=2) + '\n')
        pins.update(job['source_sha256'])
        pins[str(path)] = prep.sha(path)
    from gpu_queue import validate
    for arch in ('sm120', 'sm89'):
        validate(prep.read(HERE / (arch + '_job.json')))
    job = dict(label='adk-e2b-qat-query3-M32-closure-CPU-20261020-v502-cache', kind='cpu',
        gpus=[], cpu_threads=1, worker_threads=1, max_ram_gib=8, timeout_seconds=480,
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(worker), '--output', '{output}'],
        source_sha256=pins, decision=prep.read(HERE / 'closure_contract.json')['decision'])
    validate(job)
    prep.write(HERE / 'closure_job.json', job)
    print(json.dumps(dict(prepared=True, CPU_closure_tests=7,
        GPU_job_source_pins=len(prep.read(HERE / 'sm120_job.json')['source_sha256']),
        CPU_job_source_pins=len(pins), GPU_admitted=False)))
