"""CPU fake-module proof of after-load binding/restoration and actual PREP routes."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType,SimpleNamespace

H=Path(__file__).resolve().parent;ROOT=H.parents[2];P='baseline32k-vllm-head-gap-'


def load(name):
    path=H/(P+name+'-v2.py');spec=importlib.util.spec_from_file_location('_CPU_binding_'+name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def check(ok,message):
    if not ok:raise ValueError(message)


def run():
    runtime=load('runtime');original_execute=lambda *args:None;original_sample=lambda *args:None
    runner=SimpleNamespace(lora_manager=SimpleNamespace(list_adapters=lambda:[]),execute_model=original_execute,sample=original_sample)
    native=ModuleType('CPU_ONLY_FAKE_NATIVE')
    native.torch=SimpleNamespace(Tensor=type('Tensor',(),{}),inference_mode=lambda:lambda function:function,cuda=SimpleNamespace())
    for name in ('SchedulerOutput','IntermediateTensors','ModelRunnerOutput','InputBatch','GrammarOutput','SamplerOutput'):
        setattr(native,name,type(name,(),{}))
    head=ModuleType('CPU_ONLY_FAKE_CURRENT_HEAD');tap=ModuleType('CPU_ONLY_FAKE_ACTUAL_Q')
    original_head=lambda *args:None;original_post=lambda *args:None;original_write=lambda *args:None
    head.observe_native_call=original_head;head.capture_postprocess=original_post
    head._manifest={'current_head_capture':{'policy_version':'base'}}
    head._artifact=ROOT/'grpo_workstation_lab/experiments/RESUMHEADPP1BATCH12C'
    tap.capture_postprocess=original_post;tap._write=original_write
    replacements={'vllm.v1.worker.gpu.model_runner':native,'native_current_head_capture_v1':head,'vllm30_v2_capture_tap_v2':tap}
    saved={name:sys.modules.get(name) for name in replacements}
    calls=[]
    try:
        sys.modules.update(replacements)
        runtime.attach_profile(runner)
        actual_guard=runner._grpo31_decode_profile
        check(actual_guard.begin(None,None,None,None,True) is None
            and actual_guard.error is None and actual_guard.event_objects==0 and not actual_guard.rows,
            'After-load actual observer handles original None dummy batch without events')
        check(type(runner._grpo31_decode_profile).__name__=='HeadGapProfile','Actual after-load route binds new observer')
        check(runner.execute_model is not original_execute and runner.sample is not original_sample,'Both original methods passively wrapped')
        check(head.observe_native_call is not original_head and tap.capture_postprocess is not original_post,'Installed base observer closure globals and exported postprocess bound')
        check(tap._write is not original_write,'Same durable writer passively wrapped')
        check(runner._grpo31_decode_profile.manifest_source_bytes==(head._artifact/'manifest.json').stat().st_size,
            'Actual manifest hash byte scope bound before collection')
        def existing_export(r):
            calls.append('existing_owned_completion_export')
            r.execute_model=r._grpo31_profile_original_method
            del r._grpo31_decode_profile;del r._grpo31_profile_original_method
        runtime._old_export=existing_export
        runtime.export_profile(runner)
        check(calls==['existing_owned_completion_export'] and runner.execute_model is original_execute
            and runner.sample is original_sample,'Original export exactly once and methods restored')
        check(head.observe_native_call is original_head and head.capture_postprocess is original_post
            and tap.capture_postprocess is original_post and tap._write is original_write
            and not hasattr(head,'_grpo31_head_probe'),'All phase/writer bindings restored')
    finally:
        for name,value in saved.items():
            if value is None:sys.modules.pop(name,None)
            else:sys.modules[name]=value
    assembly=load('assembly');actual_runtime=assembly.runtime()
    check(actual_runtime.PROFILE.name==P+'observer-v2.py','Actual private assembly resolves new runtime through PREP')
    parent=load('parent');parent_runtime=parent.runtime_support()
    check(parent_runtime.PROFILE.name==P+'observer-v2.py','Actual parent resolves same runtime through PREP')
    authority=parent.authority()
    check(authority.ASSEMBLY.name==P+'assembly-v2.py' and P+'worker-v2.py' in authority._repaired_command_source,
        'Actual unchanged root command resolves new assembly/worker')
    helper=load('helper');current=helper.current();bindings=current.current_bindings()
    check(bindings['boot_id']==parent.BOOT and current.ASSEMBLY.name==P+'assembly-v2.py',
        'Actual model builder keeps earned identity2/currentboot3 and new assembly')
    proposal=load('root-proposals').propose(dict(schema='grpo31_profile_root_proposal_inputs_v1',
        manifest_id='RESUMHEADPP1HEAD14B',port=18824,child_CPU_affinity=[0,1],parent_CPU_affinity=2,
        isolated_queue_GPU_indices=list(range(6)),root_authority_output_prefix=str(H/(P+'root-v2-')),existing_root_refs={}))
    check(proposal['admission_issued'] is False and proposal['enqueue_performed'] is False
        and all(proposal['current_stat_checks'][k] is True for k in ('native','model','interpreter'))
        and proposal['current_stat_checks']['payload_bytes_read']==0,'Actual original proposal passes fresh stat gates with authority off')
    check(not any(name=='torch' or name.startswith('vllm.') for name in sys.modules),'No framework imports after fake-module cleanup')
    return dict(schema='baseline32k_native_M2_head_gap_after_load_CPUproof_v1',status='PASS',
        scopes=['CPU-only fake native modules verify real after-load bind/export/restore route',
            'Actual source/PREP/provider/root-command routes and fresh identity stat guards execute on CPU'],
        source_union_count=proposal['source_union_count'],current_stat_checks=proposal['current_stat_checks'],
        retained_identity_scope='Earned identity2 native/interpreter full hashes and historical model full hash plus fresh stat/header bridge; BOOT3 remains fixed',
        actor_or_GPU_execution=False,framework_imports=False,model_or_DSO_payload_reads=False,
        real_CUDA_or_numerical_or_performance_qualified=False,
        runtime_sha256=hashlib.sha256((H/(P+'runtime-v2.py')).read_bytes()).hexdigest())


if __name__=='__main__':
    result=run()
    with (H/(P+'CPUbindingproof-v2.json')).open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(result))
