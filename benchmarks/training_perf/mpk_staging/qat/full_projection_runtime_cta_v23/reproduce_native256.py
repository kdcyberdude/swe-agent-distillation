"""Minimal CPU source-selected256 incompatibility; no GPU dispatch observation."""
from pathlib import Path
import importlib.util,hashlib,json,argparse
from make_patch import BASE
p=Path(__file__).parent.parent/'full_projection_integration_v11/plan.py';s=importlib.util.spec_from_file_location('qat_native256_reproduction_v23',p);plan=importlib.util.module_from_spec(s);s.loader.exec_module(plan)
def reproduce():
    actual=plan.native.native.configuration(5376,21504,128,101376)
    try:plan.prepare(5376,21504,128,101376,symbolic=True)
    except NotImplementedError as e:failure=str(e)
    else:raise ValueError('Selected256 must not silently force128')
    paths=[BASE/'src/kernel/task_register.cc',BASE/'python/mirage/mpk/persistent_kernel.py',BASE/'include/mirage/persistent_kernel/persistent_kernel.cuh',BASE/'include/mirage/persistent_kernel/tasks/ampere/gemma31b_native_cta_rows_v11.cuh',Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_cpu_qat_device_v2/native_marlin/marlin.cu'),Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_cpu_qat_device_v2/native_marlin/marlin_template.h')]
    return dict(CPU_only=True,expected_failure=True,N=5376,K=21504,M=1,SM89_metadata_sms=128,native_source_selected=actual,MPK_target_worker_threads=128,error=failure,source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},exact_locations={'native_priority':'marlin.cu76-83 {K128,N128,threads256}; override339-350 doesnottriggerbecause42Ntiles*4=168>128SMS','native_CTA_pipeline':'marlin_template.h217 threads template; localwarpFP32reduction1202-1255 requiresnativefullCTA','MPK_worker':'persistent_kernel.cuh76-84 defaultSM89/120 WORKER_NUM_THREADS128','CPP_dispatch_guard':'task_register.cc504 requirethreads128','Python_guard':'persistent_kernel.py1094 native-selected256reject','native_callback_guard':'gemma31b_native_cta_rows_v11.cuh static_assertthreads128'},missing='Native256 fullCTA backend and correct256worker scheduling/barriers/resources; nativeCUDA256 implementation itself exists and runsnativebaseline. Noarchitectureflag or forced128dispatch substitutes.',actual_GPU_dispatch_observed=False,assigned_owner='/root/e2b_persistent_graph qat/native256_backend_v25',gates='Originalprecision/numerical/fullmodelquality unchanged; layer35BF16floor remainsbinding')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();x=reproduce();a.output.write_text(json.dumps(x,indent=2)+'\n');print(json.dumps(dict(selected=x['native_source_selected'],expected_failure=x['error'])))
