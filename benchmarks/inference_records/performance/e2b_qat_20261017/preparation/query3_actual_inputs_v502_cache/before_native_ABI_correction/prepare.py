"""Freeze the actual-decode capture after preserving the failed token witnesses."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[5]
BASE=HERE.parents[1]
CODE=ROOT/'benchmarks/training_perf'
PARENT=HERE.parent/'MTP2_M32_query3_v502_cache'
sys.path.insert(0,str(CODE))
from gpu_queue import validate


if __name__=='__main__':
    loader=importlib.util.spec_from_file_location('exact_derivation',HERE.parent/'MTP2_M32_current_v502_cache/prepare.py')
    helper=importlib.util.module_from_spec(loader)
    loader.loader.exec_module(helper)
    read,sha=helper.read,helper.sha
    closed=read(PARENT/'closed_audit_v502_cache.json')
    assert not closed['witness_passed'] and not closed['serving_trial_admitted']
    assert read(PARENT/'complete_model_retention.json')['passed']
    assert read(PARENT/'Git_retention_verified.json')['passed']
    source=CODE/'inference_adk_qat_mtp_query3_worker.py'
    worker=CODE/'inference_adk_qat_query3_actual_worker.py'
    derivation=helper.derive(source,worker,[
        ('import inference_adk_qat_query3_tile as query3',
         'import inference_adk_qat_query3_tile as query3\nimport inference_adk_qat_query3_actual_capture as actual_capture'),
        ('query3.build(prefill._NATIVE))',
         'actual_capture.wrap(query3.build(prefill._NATIVE),prefill._NATIVE))'),
        ('class MtpQuery3WorkerExtension','class MtpQuery3ActualWorkerExtension')])
    original=helper.llm_binding(CODE/'inference_adk_qat_mtp_query3_witness.py')
    current=helper.llm_binding(CODE/'inference_adk_qat_query3_actual_model.py')
    inverse=deepcopy(current)
    inverse['worker_extension_cls']=original['worker_extension_cls']
    assert inverse==original
    assert current['worker_extension_cls']=='inference_adk_qat_query3_actual_worker.MtpQuery3ActualWorkerExtension'
    assert read(HERE/'CPU_controls.json')['passed']
    helper.write(HERE/'CPU_source_and_constructor.json',dict(passed=True,worker_derivation=derivation,
        actual_LLM_arguments=current,constructor_exact_inverse=True,
        candidate_return_and_existing_policy_MTP_paths_preserved=True,
        actual_capture_source_sha256=sha(CODE/'inference_adk_qat_query3_actual_capture.py'),
        source_operand_scalar_metadata_explicit=True,GPU_qualification=False))
    cpu_source=CODE/'inference_adk_qat_query3_actual_cpu.py'
    cpu_derivation=helper.derive(CODE/'inference_adk_qat_mtp_query3_cpu.py',cpu_source,[
        ('inference_adk_qat_mtp_query3_cpu.py','inference_adk_qat_query3_actual_cpu.py'),
        ('inference_adk_qat_mtp_query3_worker','inference_adk_qat_query3_actual_worker'),
        ('MtpQuery3WorkerExtension','MtpQuery3ActualWorkerExtension'),
        ("'inference_adk_qat_query3_tile.py')",
         "'inference_adk_qat_query3_tile.py','inference_adk_qat_query3_actual_capture.py')"),
        ('MTP2_M32_query3_joint_CPU_v502_cache','query3_actual_import_CPU_v502_cache'),
        ('MTP2-M32-query3-CPU-v502-cache','q3-actual-import-CPU-v502-cache')])
    helper.write(HERE/'CPU_import_derivation.json',dict(passed=True,derivation=cpu_derivation,
        original_import_native_forwarding_dtype_shared_target_and_toggle_guards_preserved=True))
    extras=[Path(__file__),HERE/'README.md',HERE/'CPU_source_and_constructor.json',
        PARENT/'ACTUAL_INPUT_DIAGNOSTIC.md',PARENT/'closed_audit_v502_cache.json',
        PARENT/'complete_model_retention.json',PARENT/'Git_retention_verified.json',
        worker,CODE/'inference_adk_qat_query3_actual_model.py',cpu_source,HERE/'CPU_import_derivation.json',
        HERE/'CPU_controls.json',HERE/'CPU_reference_tests.log',
        CODE/'inference_adk_qat_query3_actual_audit.py',CODE/'test_inference_adk_qat_query3_actual_reference.py',
        CODE/'inference_adk_qat_query3_actual_capture.py',CODE/'test_inference_adk_qat_query3_actual_capture.py']
    sources={str(path):sha(path) for path in extras}
    all_pins=dict(sources)
    for arch in ('sm120','sm89'):
        spec,job=read(PARENT/f'{arch}_spec.json'),read(PARENT/f'{arch}_job.json')
        assert all(sha(path)==digest for path,digest in spec['source_sha256'].items())
        spec.update(work='/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/query3_actual_inputs_v502_cache/'+arch,
                    container='e2b-q3-actual-'+arch+'-v502-cache')
        assert not Path(spec['work']).exists()
        spec['source_sha256'].update(sources)
        helper.write(HERE/f'{arch}_spec.json',spec)
        job.update(label='adk-e2b-qat-q3-actual-inputs-'+arch+'-20261020-v502-cache',
            command=[str(ROOT/'benchmarks/.venv/bin/python'),str(CODE/'inference_adk_qat_query3_actual_model.py'),
                     '--spec',str(HERE/f'{arch}_spec.json'),'--output','{output}'],
            decision=(HERE/'README.md').read_text())
        job['source_sha256'].update({path:digest for path,digest in spec['source_sha256'].items()
                                    if Path(path).is_relative_to(ROOT)})
        job['source_sha256'][str(HERE/f'{arch}_spec.json')]=sha(HERE/f'{arch}_spec.json')
        validate(job)
        helper.write(HERE/f'{arch}_job.json',job)
        all_pins.update(job['source_sha256'])
        all_pins[str(HERE/f'{arch}_job.json')]=sha(HERE/f'{arch}_job.json')
        print(json.dumps(dict(prepared=True,label=job['label'],source_pins=len(job['source_sha256']),enqueued=False)))
    cpu=read(HERE.parent/'query3_M32_range_v502_cache/policy_CPU_job.json')
    cpu.update(label='adk-e2b-qat-q3-actual-import-CPU-20261020-v502-cache',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(cpu_source),'--output','{output}'],
        decision='Require actual pinned-image CPU-only capture-worker import/native forwarding/toggles '
            'before capture admission. Native bodies and device properties use explicit CPU fixtures. '
            'CUDA stays hidden.1CPU/6GiBqueue/300s, original4GiB Docker/240s child+15s cleanup. '
            'Existing forwarding/BF16/standard-verifier/shared-target guards remain; no model/quality proof.')
    cpu['source_sha256'].update(sources)
    validate(cpu)
    helper.write(HERE/'import_CPU_job.json',cpu)
    closure=dict(label='adk-e2b-qat-q3-actual-inputs-closure-CPU-20261020-v502-cache',kind='cpu',gpus=[],
        cpu_threads=1,worker_threads=1,max_ram_gib=8,timeout_seconds=300,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(CODE/'inference_adk_qat_query3_actual_audit.py'),
                 '--output','{output}'],source_sha256=all_pins,
        decision='Retain both terminal actual-input captures including failures, verify original '
            'native MTP2/runtime/source and121-response accounting, then independently recompute '
            'four fixed-context/all-valid-KV FP64 metrics and own graph words. Original numerical '
            'thresholds remain.1CPU/8GiB/300s whole; per-card pinned-image GPU-hidden/read-only '
            '1CPU6GiB120s plus15s scoped cleanup. Original failed token witnesses stay failed.')
    validate(closure)
    helper.write(HERE/'closure_job.json',closure)
