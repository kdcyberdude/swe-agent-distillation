"""Reuse the closed q3 kernel and test only its missing mixed/padded metadata."""
import ast
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / 'query3_M32_v502_cache'
ROOT = HERE.parents[5]
CODE = ROOT / 'benchmarks/training_perf'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/query3_M32_mixed_v502_cache')
s = importlib.util.spec_from_file_location('q3_parent_derivation', PARENT / 'prepare.py')
parent = importlib.util.module_from_spec(s)
s.loader.exec_module(parent)


if __name__ == '__main__':
    sys.path.insert(0, str(CODE))
    from gpu_queue import UUIDS, validate
    from inference_adk_qat_attention_probe import run
    closed = parent.read(PARENT / 'closed_operations_v502_cache.json')
    assert all(r['operation_numerical_passed'] for r in closed['per_architecture'])
    for proof in [parent.read(PARENT / 'CPU_regression.json')]:
        assert proof['passed'] and proof['passed_tests'] == 10
        assert all(parent.sha(p) == digest for p, digest in proof['source_sha256'].items())
    assert parent.read(PARENT / 'closure_CPU_controls.json')['tests'] == 7
    old_worker = CODE / 'inference_adk_qat_query3_probe.py'
    text = old_worker.read_text()
    cases = text[text.index('    for count in (1,2,4,5):'):text.index('    result=dict(passed=len(reports)==9')]
    extra = '''    for label,counts in (
            ('mixed_queries64',[1+i%3 for i in range(64)]),
            ('padded_q3_64_of128',[3]*64+[0]*64)):
        lengths=[n-61+(i%62) if count else 0 for i,count in enumerate(counts)]
        rows=torch.tensor([r for length,count in zip(lengths,counts,strict=True)
            for r in range(length-count,length)])
        check(label,lengths,counts,q0[rows].reshape(-1,8,512).cuda(),
            key,value,table[:len(lengths)],exact[rows-(n-64)],False)
'''
    tree = ast.parse(text)
    result = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                  and ast.unparse(node.targets[0]) == 'result')
    old_scope = next(k.value for k in result.value.keywords if k.arg == 'scope')
    worker = CODE / 'inference_adk_qat_query3_mixed_probe.py'
    proofs = [parent.derive(old_worker, worker, [(cases, extra),
        ('passed=len(reports)==9', 'passed=len(reports)==2'),
        ("operation='global_three_query_M32'", "operation='global_three_query_M32_mixed'"),
        (ast.get_source_segment(text, old_scope), repr('Numerical-only mixed1..3/64-context and '
            '128-slot/64-active/64-zero-query metadata on original representedBF16 near32K inputs. '
            'Exact parent kernel, FP64 limits and whole finite/own-graph-word gates. '
            'Parent nine cases and timings are reused, not repeated. No new timing, model, quality or MFU claim.'))])]
    old_closure = CODE / 'inference_adk_qat_query3_closure.py'
    text = old_closure.read_text()
    labels = text[text.index("    labels=['native_guard_q'"):text.index("    assert [r['label']")]
    expected = text[text.index("        if label.startswith('native_guard_q'):"):text.index('        errors,identical={},{}')]
    new_expected = '''        counts=([1+i%3 for i in range(64)] if label=='mixed_queries64' else [3]*64+[0]*64)
        assert label in ('mixed_queries64','padded_q3_64_of128')
        lengths=[n-61+i%62 if count else 0 for i,count in enumerate(counts)]
        rows=torch.tensor([r for length,count in zip(lengths,counts,strict=True) for r in range(length-count,length)])
        expected=fresh[rows-(n-64)]
'''
    closure = CODE / 'inference_adk_qat_query3_mixed_closure.py'
    proofs.append(parent.derive(old_closure, closure, [
        ('query3_M32_v502_cache', 'query3_M32_mixed_v502_cache'),
        ('runs_query3_M32_', 'runs_query3_M32_mixed_'),
        ('e2b-query3-close-', 'e2b-query3-mixed-close-'),
        (labels, "    labels=['mixed_queries64','padded_q3_64_of128']\n"),
        (expected, new_expected), ('len(cases)==9', 'len(cases)==2')]))
    shapes=[]
    for counts in ([1+i%3 for i in range(64)], [3]*64+[0]*64):
        lengths=[31485-61+i%62 if count else 0 for i,count in enumerate(counts)]
        rows=[r for length,count in zip(lengths,counts,strict=True) for r in range(length-count,length)]
        assert max(counts) == 3 and min(rows) >= 31485-64 and max(rows) < 31485
        assert len(rows) == sum(counts) and len(counts) in (64,128)
        shapes.append(dict(context_slots=len(counts), active_contexts=sum(c>0 for c in counts),
                           queries=len(rows), min_reference_row=min(rows), max_reference_row=max(rows)))
    parent.write(HERE / 'CPU_derivation.json', dict(passed=True, derivations=proofs,
        original_shared_numeric_gates_unchanged=True, original_case_timings_not_repeated=True,
        selector_tests_reused=10, rejection_tests_reused=7, actual_shapes=shapes))
    sources = [Path(__file__), Path(parent.__file__), HERE / 'README.md', HERE / 'CPU_derivation.json',
        worker, closure, old_worker, old_closure, PARENT / 'closed_operations_v502_cache.json',
        PARENT / 'CPU_regression.json', PARENT / 'closure_CPU_controls.json']
    extra_pins = {str(p): parent.sha(p) for p in sources}
    jobs, commands = [], []
    for arch,gpu in [('sm120',0),('sm89',2)]:
        old = parent.read(PARENT / (arch + '_spec.json'))
        spec = copy.deepcopy(old)
        spec.update(work=str(RUNTIME / arch), container='gemma-qat-query3-mixed-' + arch + '-v502-cache')
        spec['source_sha256'].update(extra_pins)
        fixture = copy.deepcopy(spec)
        fixture.update(work=str(RUNTIME / (arch + '_argv_fixture/work')), container='CPU-fixture-q3-mixed-' + arch)
        def fake_run(argv, **kwargs):
            commands.append(argv)
            if argv[:2] == ['docker','run']:
                assert argv[argv.index('--gpus')+1] == 'device=' + UUIDS[gpu]
                assert kwargs['timeout'] == 380 and '/code/' + worker.name in argv
                destination=Path(fixture['work'])/'results';destination.mkdir()
                parent.write(destination/'results.json',dict(passed=True,GPU_UUID=UUIDS[gpu],CPU_FIXTURE_ONLY=True))
            return type('Completed',(),dict(returncode=0))()
        with patch.dict(os.environ,CUDA_VISIBLE_DEVICES=UUIDS[gpu]),patch('subprocess.run',side_effect=fake_run):
            run(fixture,RUNTIME/(arch+'_argv_fixture/controller'),worker_script=worker.name)
        assert commands[-1] == ['docker','rm','-f',fixture['container']]
        parent.write(HERE/(arch+'_spec.json'),spec)
        job=copy.deepcopy(parent.read(PARENT/(arch+'_job.json')))
        job.update(label='adk-e2b-qat-query3-mixed-'+arch+'-20261020-v502-cache',
            command=[str(ROOT/'benchmarks/.venv/bin/python'),str(worker),'--spec',str(HERE/(arch+'_spec.json')),'--output','{output}'],
            decision=(HERE/'README.md').read_text())
        job['source_sha256'].update(extra_pins)
        job['source_sha256'][str(HERE/(arch+'_spec.json'))]=parent.sha(HERE/(arch+'_spec.json'))
        jobs.append((arch,job))
    parent.write(HERE/'argv_CPU.json',dict(passed=True,actual_controller_paths=2,Docker_execution_mocked=True,commands=commands,GPU_executed=False))
    pins={}
    for arch,job in jobs:
        job['source_sha256'][str(HERE/'argv_CPU.json')]=parent.sha(HERE/'argv_CPU.json')
        validate(job);parent.write(HERE/(arch+'_job.json'),job)
        pins.update(job['source_sha256']);pins[str(HERE/(arch+'_job.json'))]=parent.sha(HERE/(arch+'_job.json'))
    job=dict(label='adk-e2b-qat-query3-mixed-closure-CPU-20261020-v502-cache',kind='cpu',gpus=[],
        cpu_threads=1,worker_threads=1,max_ram_gib=8,timeout_seconds=480,source_sha256=pins,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(closure),'--output','{output}'],decision=(HERE/'README.md').read_text())
    validate(job);parent.write(HERE/'closure_job.json',job)
    print(json.dumps(dict(prepared=True,new_numeric_cases=2,actual_controller_paths=2,
        reused_byte_verified_selector_tests=10,GPU_job_pins=len(jobs[0][1]['source_sha256']),GPU_admitted=False)))
