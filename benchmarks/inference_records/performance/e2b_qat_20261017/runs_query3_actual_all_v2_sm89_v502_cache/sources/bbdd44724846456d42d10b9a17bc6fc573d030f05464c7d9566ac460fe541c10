"""Prepare the exact three-phase q3 witness after operation and CPU admission."""
import ast
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
BASE = HERE.parents[1]
CODE = ROOT/'benchmarks/training_perf'
PRIOR = HERE.parent/'MTP2_M32_current_v502_cache'
OPERATIONS = HERE.parent/'query3_M32_range_v502_cache'
sys.path.insert(0,str(CODE))
from gpu_queue import validate


if __name__ == '__main__':
    loader = importlib.util.spec_from_file_location('exact_derivation',PRIOR/'prepare.py')
    helper = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(helper)
    read,sha,derive = helper.read,helper.sha,helper.derive
    assert read(OPERATIONS/'complete_operation_retention.json')['passed']
    assert read(OPERATIONS/'policy_import_closed.json')['passed']
    selection = read(OPERATIONS/'shortlist_v502_cache.json')
    assert selection['operation_qualified']
    assert all(120 in selection['qualified_context_counts'][arch] for arch in ('sm120','sm89'))
    old = CODE/'inference_adk_qat_mtp_query5_witness.py'
    old_spec = read(HERE.parent/'mtp4_M32_query5_v349/sm120_spec_v351.json')
    assert sha(old)==old_spec['source_sha256'][str(old)]
    worker = CODE/'inference_adk_qat_mtp_query3_witness.py'
    changes = [
        ('MTP4','MTP2'),('query5','query3'),('QUERY5','QUERY3'),
        ('MtpQuery5WorkerExtension','MtpQuery3WorkerExtension'),
        ('Mtp4ObservedScheduler','MtpObservedScheduler'),
        ('num_speculative_tokens=4','num_speculative_tokens=2'),
        ('draft_tokens=4','draft_tokens=2'),
        ('from inference_adk_qat_query3_policy import QUALIFIED_CONTEXT_COUNTS',
         'from inference_adk_qat_query3_policy import QUALIFIED_QUERY3_COUNTS'),
        ('    validate_device_identity(torch.cuda.get_device_properties(0), visible)',
         '    prop = torch.cuda.get_device_properties(0)\n'
         '    validate_device_identity(prop, visible)\n'
         '    QUALIFIED_CONTEXT_COUNTS = QUALIFIED_QUERY3_COUNTS[(prop.major,prop.minor)]\n'
         '    assert 120 in QUALIFIED_CONTEXT_COUNTS'),
        ("QUERY3_HELPER_SHA = '78c21971bb934556a536e881c32dce341f852acb7cd6fdc07f1d5a8735414c4b'",
         'QUERY3_HELPER_SHA = '+repr(sha(CODE/'inference_adk_qat_query3_tile.py'))),
        ("SELECTION_SHA = 'a8a703056fb7d1fa82952fbd1dd6969a726b9760aac087ca79fd4e2925d26191'",
         'SELECTION_SHA = '+repr(sha(OPERATIONS/'shortlist_v502_cache.json'))),
        ('range(64)','range(120)'),('== 69','== 125'),('== 207','== 375'),
        ("expected_active = enabled and query_policy['capability'] == [12, 0]",'expected_active = bool(enabled)'),
        ('assert 64 in selected_counts','assert 120 in selected_counts'),
        ('native-q5','native-q3'),('guarded-q5','guarded-q3'),
        ('then64concurrent','then120concurrent'),('q5 count64','q3 count120'),
        ('selection on5090 and zero selections on4090','selection onboth5090and4090'),
        ('for207responses','for375responses'),
    ]
    derivations = [derive(old,worker,changes)]
    derivations.append(derive(CODE/'test_inference_adk_qat_mtp_query5_witness.py',
        CODE/'test_inference_adk_qat_mtp_query3_witness.py',[
            ('inference_adk_qat_mtp_query5_witness','inference_adk_qat_mtp_query3_witness'),
            ('== 64','== 120')]))
    closure = HERE/'close_model.py'
    derivations.append(derive(HERE.parent/'mtp4_M32_query5_v349/close_GPU_v352.py',closure,[
        ('MTP4','MTP2'),('query5','query3'),
        ('_job_v351.json','_job.json'),('_spec_v351.json','_spec.json'),
        ('runs_MTP2_M32_query3_{arch}_v351','runs_MTP2_M32_query3_{arch}_v502_cache'),
        ("result['draft_tokens'] == 4","result['draft_tokens'] == 2"),
        ('draft_tokens=4','draft_tokens=2'),
        ('query3_range_v346/shortlist_v348.json','query3_M32_range_v502_cache/shortlist_v502_cache.json'),
        ("['qualified_context_counts']\n        assert result",
         "['qualified_context_counts'][arch]\n        assert result"),
        ("active = enabled and arch == 'sm120'",'active = bool(enabled)'),
        ('(64 in counts)','(120 in counts)'),('== 69','== 125'),('== 207','== 375'),
        ("header['speculation'] == 'mtp4'","header['speculation'] == 'mtp2'"),
        ('all207 emitted','all375 emitted'),('closed_audit_v352.json','closed_audit_v502_cache.json'),
    ]))
    # Execute the actual constructor assignment with only the external LLM mocked.
    original_args,new_args = helper.llm_binding(old),helper.llm_binding(worker)
    inverse = deepcopy(new_args)
    for name in ('worker_extension_cls','scheduler_cls'):
        inverse[name]=original_args[name]
    inverse['speculative_config']['num_speculative_tokens']=4
    assert inverse==original_args
    assert new_args['speculative_config']['num_speculative_tokens']==2
    assert new_args['worker_extension_cls']=='inference_adk_qat_mtp_query3_worker.MtpQuery3WorkerExtension'
    assert new_args['scheduler_cls']=='inference_adk_qat_mtp_scheduler.MtpObservedScheduler'
    tree = ast.parse(worker.read_text())
    assert any(isinstance(node,ast.Call) and ast.unparse(node)==
        'worker(args.capture, args.reference, args.output)' for node in ast.walk(tree))
    helper.write(HERE/'source_and_constructor_derivation.json',dict(passed=True,
        derivations=derivations,actual_LLM_arguments=new_args,constructor_exact_inverse=True,
        original_five_controls_and_three_phase_comparison_preserved=True,
        original_output_stop_source_runtime_and_work_guards_preserved=True,
        diagnostic_contexts=120,responses=375,GPU_execution_qualified=False))
    extras = [Path(__file__),HERE/'README.md',HERE/'source_and_constructor_derivation.json',
        closure,worker,CODE/'test_inference_adk_qat_mtp_query3_witness.py',
        CODE/'inference_adk_qat_mtp_query3_close.py',
        CODE/'inference_adk_qat_mtp_query3_worker.py',CODE/'inference_adk_qat_query3_policy.py',
        CODE/'inference_adk_qat_query3_tile.py',
        OPERATIONS/'policy_import_closed.json',OPERATIONS/'shortlist_v502_cache.json',
        OPERATIONS/'closed_operations_v502_cache.json',OPERATIONS/'complete_operation_retention.json']
    all_pins = {str(path):sha(path) for path in extras}
    for arch in ('sm120','sm89'):
        spec,job = read(PRIOR/f'{arch}_spec.json'),read(PRIOR/f'{arch}_job.json')
        assert all(sha(path)==digest for path,digest in spec['source_sha256'].items())
        spec.update(work='/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/MTP2_M32_query3_v502_cache/'+arch,
                    container='e2b-MTP2-M32-query3-'+arch+'-v502-cache')
        assert not Path(spec['work']).exists()
        spec['source_sha256'].update(all_pins)
        helper.write(HERE/f'{arch}_spec.json',spec)
        job.update(label='adk-e2b-qat-MTP2-q3-model-'+arch+'-20261020-v502-cache',
            command=[str(ROOT/'benchmarks/.venv/bin/python'),str(worker),'--spec',str(HERE/f'{arch}_spec.json'),'--output','{output}'],
            decision=(HERE/'README.md').read_text())
        job['source_sha256'].update({path:digest for path,digest in spec['source_sha256'].items()
                                    if Path(path).is_relative_to(ROOT)})
        job['source_sha256'][str(HERE/f'{arch}_spec.json')]=sha(HERE/f'{arch}_spec.json')
        validate(job)
        helper.write(HERE/f'{arch}_job.json',job)
        all_pins.update(job['source_sha256'])
        all_pins[str(HERE/f'{arch}_job.json')]=sha(HERE/f'{arch}_job.json')
        print(json.dumps(dict(prepared=True,label=job['label'],source_pins=len(job['source_sha256']),enqueued=False)))
    cpu = dict(label='adk-e2b-qat-MTP2-q3-model-closure-CPU-20261020-v502-cache',kind='cpu',
        gpus=[],cpu_threads=1,worker_threads=1,max_ram_gib=4,timeout_seconds=300,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(CODE/'inference_adk_qat_mtp_query3_close.py'),'--output','{output}'],
        source_sha256=all_pins,decision='Retain both original terminal attempts, including failures/partials, before independent native repetition, q3 selection, emitted-ID/stop and all375response/cache/committed-work checks. Preserve original guards; no task-quality, serving or sustained qualification.')
    validate(cpu)
    helper.write(HERE/'closure_job.json',cpu)
