"""Qualify unchanged q3 attention on the context counts near current occupancy."""
import ast
import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / 'query3_M32_v502_cache'
MIXED = HERE.parent / 'query3_M32_mixed_v502_cache'
ROOT = HERE.parents[5]
CODE = ROOT / 'benchmarks/training_perf'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/query3_M32_range_v502_cache')
s = importlib.util.spec_from_file_location('q3_range_deriver', PARENT / 'prepare.py')
parent = importlib.util.module_from_spec(s); s.loader.exec_module(parent)


if __name__ == '__main__':
    sys.path.insert(0, str(CODE))
    from gpu_queue import UUIDS, validate
    from inference_adk_qat_attention_probe import run
    assert all(r['operation_numerical_passed'] for r in parent.read(PARENT/'closed_operations_v502_cache.json')['per_architecture'])
    assert parent.read(MIXED/'complete_operation_retention.json')['passed']
    regression = parent.read(PARENT/'CPU_regression.json')
    assert regression['passed_tests'] == 10 and all(parent.sha(p)==d for p,d in regression['source_sha256'].items())
    old_worker = CODE/'inference_adk_qat_query3_probe.py'; text=old_worker.read_text()
    cases=text[text.index('    for count in (1,2,4,5):'):text.index('    result=dict(passed=len(reports)==9')]
    new_cases='''    for contexts in range(95,129):
        lengths=[n-61+(i%62) for i in range(contexts)]
        rows=torch.tensor([r for length in lengths for r in range(length-3,length)])
        check('current_q3_contexts'+str(contexts),lengths,[3]*contexts,q0[rows].reshape(-1,8,512).cuda(),
            key,value,table[:contexts],exact[rows-(n-64)],True)
'''
    result=next(n for n in ast.walk(ast.parse(text)) if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='result')
    scope=next(k.value for k in result.value.keywords if k.arg=='scope')
    worker=CODE/'inference_adk_qat_query3_range_probe.py'
    proofs=[parent.derive(old_worker,worker,[(cases,new_cases),
        ("save_file(saved,output/'sampled_outputs.safetensors')","save_file(saved,output/('sampled_'+label+'.safetensors')); saved.clear()"),
        ('passed=len(reports)==9','passed=len(reports)==34'),
        ("operation='global_three_query_M32'","operation='global_three_query_M32_range'"),
        ("sampled_outputs_sha256=sha(output/'sampled_outputs.safetensors')","sampled_output_files={p.name:sha(p) for p in sorted(output.glob('sampled_*.safetensors'))}"),
        (ast.get_source_segment(text,scope),repr('Unchanged q3 helper/kernel/represented-BF16/FP64/finite/own-graph gates at counts95..128. Parent control cases are reused, not repeated. Ten alternating warm/evicted timings follow numerics. No model, actual dispatch, quality, power or MFU claim.'))])]
    old_closure=CODE/'inference_adk_qat_query3_closure.py';text=old_closure.read_text()
    labels=text[text.index("    labels=['native_guard_q'"):text.index("    assert [r['label']")]
    expected=text[text.index("        if label.startswith('native_guard_q'):"):text.index('        errors,identical={},{}')]
    new_expected='''        contexts=int(label.removeprefix('current_q3_contexts'))
        assert 95<=contexts<=128
        lengths=[n-61+i%62 for i in range(contexts)]
        rows=torch.tensor([r for length in lengths for r in range(length-3,length)])
        expected=fresh[rows-(n-64)]
'''
    closure=CODE/'inference_adk_qat_query3_range_closure.py'
    proofs.append(parent.derive(old_closure,closure,[
        ('query3_M32_v502_cache','query3_M32_range_v502_cache'),('runs_query3_M32_','runs_query3_M32_range_'),
        ('e2b-query3-close-','e2b-query3-range-close-'),
        (labels,"    labels=['current_q3_contexts'+str(c) for c in range(95,129)]\n"),
        (expected,new_expected),("    samples=load_file(output/'sampled_outputs.safetensors')","    samples=None"),
        ("        label=row['label']","        label=row['label']\n        samples=load_file(output/('sampled_'+label+'.safetensors'))"),
        ("result['sampled_outputs_sha256']==sha(output/'sampled_outputs.safetensors')","result['sampled_output_files']=={p.name:sha(p) for p in sorted(output.glob('sampled_*.safetensors'))}"),
        ('len(cases)==9','len(cases)==34'),('near32k_q3_contexts','current_q3_contexts'),('len(ratios) == 6','len(ratios) == 68'),
        ("        (record / 'closed_audit_v502_cache.json').write_text", "        parent_report = read(PREP.parent/'query3_M32_v502_cache/closed_operations_v502_cache.json')\n        parent_row = next(r for r in parent_report['per_architecture'] if r['architecture']==arch)\n        if 128 in report['shortlisted_context_counts'] and 128 not in parent_row['shortlisted_context_counts']:\n            report['shortlisted_context_counts'].remove(128)\n        report['count128_requires_both_original_and_current_gate']=True\n        (record / 'closed_audit_v502_cache.json').write_text")]))
    tests=CODE/'test_inference_adk_qat_query3_range_closure.py'
    proofs.append(parent.derive(CODE/'test_inference_adk_qat_query3_closure.py',tests,[
        ('inference_adk_qat_query3_closure','inference_adk_qat_query3_range_closure')]))
    process=subprocess.run([sys.executable,'-B','-m','unittest',tests.stem],cwd=CODE,capture_output=True,text=True,timeout=30)
    (HERE/'CPU_rejection_tests.log').write_text(process.stdout+process.stderr);process.check_returncode()
    assert 'Ran 7 tests' in process.stderr
    parent.write(HERE/'CPU_derivation.json',dict(passed=True,derivations=proofs,
        selector_tests_byte_verified_and_reused=10,rejection_tests=7,new_counts=list(range(95,129)),
        original_numerical_and_110percent_gates_preserved=True,count128_requires_both_cohorts=True))
    sources=[Path(__file__),Path(parent.__file__),HERE/'README.md',HERE/'CPU_derivation.json',HERE/'CPU_rejection_tests.log',
        worker,closure,tests,old_worker,old_closure,PARENT/'closed_operations_v502_cache.json',PARENT/'CPU_regression.json',
        MIXED/'complete_operation_retention.json',MIXED/'closed_operations_v502_cache.json']
    extra={str(p):parent.sha(p) for p in sources};jobs=[];commands=[]
    for arch,gpu in [('sm120',0),('sm89',2)]:
        spec=copy.deepcopy(parent.read(PARENT/(arch+'_spec.json')))
        spec.update(work=str(RUNTIME/arch),container='gemma-qat-q3-range-'+arch+'-v502-cache');spec['source_sha256'].update(extra)
        fixture=copy.deepcopy(spec);fixture.update(work=str(RUNTIME/(arch+'_argv_fixture/work')),container='CPU-fixture-q3-range-'+arch)
        def fake_run(argv,**kwargs):
            commands.append(argv)
            if argv[:2]==['docker','run']:
                assert argv[argv.index('--gpus')+1]=='device='+UUIDS[gpu] and kwargs['timeout']==380
                assert '/code/'+worker.name in argv
                p=Path(fixture['work'])/'results';p.mkdir();parent.write(p/'results.json',dict(passed=True,GPU_UUID=UUIDS[gpu],CPU_FIXTURE_ONLY=True))
            return type('Completed',(),dict(returncode=0))()
        with patch.dict(os.environ,CUDA_VISIBLE_DEVICES=UUIDS[gpu]),patch('subprocess.run',side_effect=fake_run):
            run(fixture,RUNTIME/(arch+'_argv_fixture/controller'),worker_script=worker.name)
        assert commands[-1]==['docker','rm','-f',fixture['container']]
        parent.write(HERE/(arch+'_spec.json'),spec)
        job=copy.deepcopy(parent.read(PARENT/(arch+'_job.json')))
        job.update(label='adk-e2b-qat-query3-range-'+arch+'-20261020-v502-cache',command=[str(ROOT/'benchmarks/.venv/bin/python'),str(worker),'--spec',str(HERE/(arch+'_spec.json')),'--output','{output}'],decision=(HERE/'README.md').read_text())
        job['source_sha256'].update(extra);job['source_sha256'][str(HERE/(arch+'_spec.json'))]=parent.sha(HERE/(arch+'_spec.json'));jobs.append((arch,job))
    parent.write(HERE/'argv_CPU.json',dict(passed=True,actual_controller_paths=2,Docker_execution_mocked=True,commands=commands,GPU_executed=False))
    pins={}
    for arch,job in jobs:
        job['source_sha256'][str(HERE/'argv_CPU.json')]=parent.sha(HERE/'argv_CPU.json');validate(job);parent.write(HERE/(arch+'_job.json'),job)
        pins.update(job['source_sha256']);pins[str(HERE/(arch+'_job.json'))]=parent.sha(HERE/(arch+'_job.json'))
    job=dict(label='adk-e2b-qat-query3-range-closure-CPU-20261020-v502-cache',kind='cpu',gpus=[],cpu_threads=1,worker_threads=1,max_ram_gib=8,timeout_seconds=480,source_sha256=pins,command=[str(ROOT/'benchmarks/.venv/bin/python'),str(closure),'--output','{output}'],decision=(HERE/'README.md').read_text())
    validate(job);parent.write(HERE/'closure_job.json',job)
    print(json.dumps(dict(prepared=True,new_counts=34,CPU_rejection_tests=7,controller_paths=2,GPU_pins=len(jobs[0][1]['source_sha256']),GPU_admitted=False)))
