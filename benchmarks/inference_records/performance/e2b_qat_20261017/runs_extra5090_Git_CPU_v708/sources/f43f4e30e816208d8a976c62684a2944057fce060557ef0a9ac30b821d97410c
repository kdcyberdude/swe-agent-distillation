"""Preserve preparation failures and bind exact816capacity and outside-disk fixtures."""
import ast
from copy import deepcopy
import importlib.util
from pathlib import Path
import shutil
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
CODE=ROOT/'benchmarks/training_perf'
LOAD=HERE/'native_MTP2_extra5090_144_128_fd_v668'
STAGE=HERE/'global_attention_M32_S1_v678'


if __name__=='__main__':
    spec=importlib.util.spec_from_file_location('derive',HERE/'query3_M32_v502_cache/prepare.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    script=HERE/'retain_and_audit_v686_extra5090.py'
    proof=helper.derive(HERE/'retain_and_audit_v670_extra5090.py',script,[("ready['capacity'] == 768","ready['capacity'] == 816")])
    guards=[node for node in ast.walk(ast.parse(script.read_text())) if isinstance(node,ast.Assert)
            and "ready['capacity']" in ast.unparse(node.test)]
    assert len(guards)==1
    code=compile(ast.fix_missing_locations(ast.Module(body=guards,type_ignores=[])),str(script),'exec')
    checks=0
    for ready,expected in [(dict(threads=1,cuda_initialized=False,capacity=816),True),
                           (dict(threads=1,cuda_initialized=False,capacity=768),False),
                           (dict(threads=2,cuda_initialized=False,capacity=816),False),
                           (dict(threads=1,cuda_initialized=True,capacity=816),False)]:
        try:exec(code,dict(ready=ready));passed=True
        except AssertionError:passed=False
        assert passed==expected;checks+=1
    helper.write(LOAD/'capacity_correction_v686.json',dict(passed=True,derivation=proof,
        original_actual_capacity_guard_fixture_cases=checks,expected_actor_lanes=816,
        original_failed_CPU670_preserved=True,no_workload_or_numerical_or_error_guard_change=True))
    job=deepcopy(helper.read(LOAD/'closure_job_v670.json'))
    job['label']='adk-e2b-qat-MTP2-extra5090-144-128-closure-CPU-20261020-v686'
    job['command'][job['command'].index('--script')+1]=str(script)
    for path in (Path(__file__),script,LOAD/'capacity_correction_v686.json'):
        job['source_sha256'][str(path)]=helper.sha(path)
    job['decision']+=' Original CPU670 failed a leftover768capacity assertion. Require exact816 instead, matching the already declared/verified descriptor and actor vector; original single-thread/no-CUDA and all source/work/hardware/context/task/preemption guards remain. Four actual-assert CPU fixtures pass. No GPU replay or performance/quality promotion.'
    sys.path.insert(0,str(CODE));from gpu_queue import validate
    validate(job);helper.write(LOAD/'closure_job_v686.json',job)
    failed=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-e2b-qat-global-M32-S1-compile-CPU-20261020-v678'
    receipt=helper.read(failed/'receipt.json');assert receipt['exit_code']==1 and not receipt['timed_out']
    assert not (failed/'worker').exists()
    archive=STAGE/'CPU_failed_v678';archive.mkdir()
    for name in ('job.json','launch.json','receipt.json','log.txt','CPU_tests_v678.log'):shutil.copyfile(failed/name,archive/name)
    shutil.copytree(failed/'sources',archive/'sources')
    assert 'Ran 9 tests' in (archive/'CPU_tests_v678.log').read_text()
    assert 'FAILED (failures=2)' in (archive/'CPU_tests_v678.log').read_text()
    for path,digest in helper.read(failed/'job.json')['source_sha256'].items():
        assert helper.sha(path)==helper.sha(archive/'sources'/digest)==digest
    helper.write(archive/'worker_output_absence.json',dict(expected=True,
        reason='CPU regression failure occurs before compiler Docker/output creation. Native source and generated candidate remain unchanged.'))
    entry=CODE/'inference_adk_qat_global_s1_compile_v2.py'
    entry_proof=helper.derive(CODE/'inference_adk_qat_global_s1_compile.py',entry,[
        ('test_inference_adk_qat_global_s1_compile.py','test_inference_adk_qat_global_s1_compile_v2.py'),
        ('CPU_tests_v678.log','CPU_tests_v687.log')])
    override='''    def test_outside_artifact_disk_rejected_before_docker(self):
        with tempfile.TemporaryDirectory() as temporary:
            calls=[]
            with self.assertRaises(AssertionError):
                self.invoke(Path(temporary),Path('/tmp/rejected_M32_stage1_compile'),calls=calls)
            self.assertEqual(calls,[])

'''
    test_proof=helper.derive(CODE/'test_inference_adk_qat_global_s1_compile.py',
        CODE/'test_inference_adk_qat_global_s1_compile_v2.py',[
        ('import inference_adk_qat_global_s1_compile as candidate','import inference_adk_qat_global_s1_compile_v2 as candidate'),
        ('from test_inference_adk_qat_global_small_compile import Admission as OriginalAdmission',
         'import test_inference_adk_qat_global_small_compile as original_tests'),
        ('class Admission(OriginalAdmission):','class Admission(original_tests.Admission):'),
        ('    def test_exact_declaration_inverse_and_live_guard_rejection(self):',
         override+'    def test_exact_declaration_inverse_and_live_guard_rejection(self):')])
    helper.write(STAGE/'regression_fixture_correction_v687.json',dict(prepared=True,entry_derivation=entry_proof,
        test_derivation=test_proof,original_failed_CPU678_preserved=True,expected_cases=5,
        explanation='Fixture scratch remains on Alex; only the asserted rejected work path points outside Alex and must fail before creation. Import the base test module rather than exposing a duplicate standalone base TestCase. Candidate/compiler/native source and all production guards unchanged.',
        regression_execution_pending=True))
    plan=deepcopy(helper.read(STAGE/'compile_plan.json'))
    plan['work']='/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/global_M32_S1_compile_v687'
    for path in (Path(__file__),entry,CODE/'test_inference_adk_qat_global_s1_compile_v2.py',STAGE/'regression_fixture_correction_v687.json'):
        plan['source_sha256'][str(path)]=helper.sha(path)
    helper.write(STAGE/'compile_plan_v687.json',plan)
    job=deepcopy(helper.read(STAGE/'CPU_job.json'))
    job.update(label='adk-e2b-qat-global-M32-S1-compile-CPU-20261020-v687',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(entry),'--plan',str(STAGE/'compile_plan_v687.json'),'--output','{output}'],
        source_sha256={**plan['source_sha256'],str(STAGE/'compile_plan_v687.json'):helper.sha(STAGE/'compile_plan_v687.json')},
        decision=job['decision']+' Original CPU678 stopped before compilation because the outside-disk fixture itself used Alex. Preserve that receipt and require the corrected five CPU regressions before the unchanged compiler gate. No source-policy or numerical-threshold change.')
    validate(job);helper.write(STAGE/'CPU_job_v687.json',job)
    closure=helper.derive(STAGE/'close.py',STAGE/'close_v687.py',[
        ("HERE/'CPU_job.json'","HERE/'CPU_job_v687.json'"),
        ("HERE/'compile_plan.json'","HERE/'compile_plan_v687.json'"),
        ('runs_global_M32_S1_compile_CPU_v678','runs_global_M32_S1_compile_CPU_v687'),
        ("    artifacts = [work/'result.json']","    test_log=job/'CPU_tests_v687.log'\n    assert 'Ran 5 tests' in test_log.read_text() and test_log.read_text().rstrip().endswith('OK')\n    artifacts = [work/'result.json']"),
        ("[(str(path),'compiler_outputs/'+str(path.relative_to(work))) for path in artifacts])",
         "[(str(path),'compiler_outputs/'+str(path.relative_to(work))) for path in artifacts]+[(str(test_log),'CPU_tests_v687.log')])")])
    helper.write(STAGE/'closure_derivation_v687.json',dict(passed=True,derivation=closure,
        original_four_target_BF16_FP32_no_GPU_shared_limit_guards_unchanged=True))
    print('Prepared exact816capacity audit and unchanged stage compiler with corrected outside-disk fixture. No jobs enqueued.')
