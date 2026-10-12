"""CPU profile-only source inverse and actual Unsloth clone-context lifecycle proof."""
import ast
import copy
from contextlib import contextmanager
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

H=Path(__file__).resolve().parent
B=H.parents[1]/'results/training_perf'
WORKER=H/'baseline32k-unsloth-large-GRPO32K-sharded-worker-v10.py'
OLD=H/'baseline32k-unsloth-large-GRPO32K-sharded-worker-v9.py'
PROOF=H/'baseline32k-unsloth-large-GRPO32K-sharded-CPUproof-v10.json'
PREP=H/'baseline32k-unsloth-large-GRPO32K-sharded-PREP-v10.json'
HELPER=H/'baseline32k-unsloth103-functional-to-sustained-PREP-v4.py'
HELPER_PROOF=H/'baseline32k-unsloth103-functional-to-sustained-PREP-v4.json'
API=B/'unsloth103-profiler-source-v1/profiler.py'
RL=B/'unsloth103-RL-wrapper-source-v1/rl.py'

def pin(p):
    raw=p.read_bytes();return dict(path=str(p),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def load(p,name):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def node(text,name):
    return next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name)

def main():
    began=time.monotonic();assert os.sched_getaffinity(0)=={43} and not PROOF.exists() and not PREP.exists()
    worker=load(WORKER,'_large_profile10');text=WORKER.read_text();old=OLD.read_text()
    block=text[text.index('GENERATION_PROFILE_HELPER_SHA='):text.index('FUNCTIONAL_GUARD_AST_SHA=')]
    inverse=text.replace(block,'',1).replace(';restore_generation_profile=None','',1)
    inverse=inverse.replace("            restore_generation_profile=bind_generation_profile_from_pinned_source(scope['torch'],model,result)\n",'',1)
    assert inverse.count('        if restore_generation_profile is not None:restore_generation_profile()\n')==2
    inverse=inverse.replace('        if restore_generation_profile is not None:restore_generation_profile()\n','')
    inverse=inverse.replace('LARGE_SHARDED_V10_ROOT_ALLOWED','LARGE_SHARDED_V9_ROOT_ALLOWED').replace('large_GRPO32K_sharded_actual_v10','large_GRPO32K_sharded_actual_v9')
    assert inverse==old
    assert text.index('heldout(scope,model,tokenizer,torch,result,\'before\')')<text.index('restore_generation_profile=bind_generation_profile_from_pinned_source')
    assert text.index('restore_generation_profile=bind_generation_profile_from_pinned_source')<text.index('train_result=trainer.train()')
    assert text.index('if restore_generation_profile is not None:restore_generation_profile()',text.index('train_result=trainer.train()'))<text.index('model.generate=original_generate')
    terminal=text[text.rindex('    finally:'):]
    assert terminal.index('restore_generation_profile()')<terminal.index('restore_guards()')<terminal.index('restore_head()')
    for name in ('program','native_method_sources','bind_native_stops','packed_audit','install_gradient_audit','functional_loss_metadata_route','functional_forward_with_guard','functional_cuda_boundary','activation_guard'):
        assert ast.dump(node(text,name),include_attributes=False)==ast.dump(node(old,name),include_attributes=False)
    oldproof=H/'baseline32k-unsloth-large-GRPO32K-sharded-CPUproof-v9.json';report=copy.deepcopy(json.loads(oldproof.read_text()))
    assert report['passed'] and report['worker']['sha256']==pin(OLD)['sha256']
    helperproof=json.loads(HELPER_PROOF.read_text());assert helperproof['passed'] and helperproof['source']['sha256']==pin(HELPER)['sha256']==worker.GENERATION_PROFILE_HELPER_SHA
    assert pin(API)['sha256']=='2e7e248cba6f46787aeb693cd3fb82a1328936dc37e41be86a8e490ea1051eb9'
    assert helperproof['actual_RL_clone_source']['sha256']==pin(RL)['sha256']=='ffdc3afe332bfa3304b7bcf293ee9dd590fbba3c0fcb4d7e8be2194851869d1c'
    cm=next(n for n in ast.walk(ast.parse(RL.read_text())) if isinstance(n,ast.FunctionDef) and n.name=='unsloth_unwrap_model_for_generation')
    @contextmanager
    def unwrap(model,*a,**k):yield model
    actualPath=worker.Path;actualOutput=worker.OUTPUT;getfile=inspect.getfile;cases=[]
    try:
        for case in ('normal32_with_posttrain_detach','early_generation','native_error','profiler_error'):
            events=[];returned=object()
            class Profiler:
                def __init__(self,**kwargs):assert not any(kwargs[k] for k in ('record_shapes','profile_memory','with_stack','with_flops'))
                def start(self):events.append('start')
                def stop(self):
                    events.append('stop')
                    if case=='profiler_error':raise RuntimeError('fixture profiler')
                def export_chrome_trace(self,path):Path(path).write_text('{}');events.append('export')
            fake=SimpleNamespace(Tensor=type('Tensor',(),{}),profiler=SimpleNamespace(profile=Profiler,ProfilerActivity=SimpleNamespace(CPU='CPU',CUDA='CUDA')),is_grad_enabled=lambda:False)
            owner=type('Gemma4TextModel',(),{})()
            def forward(*a,**k):
                if case=='native_error':raise RuntimeError('fixture native')
                return returned
            owner.forward=forward
            def generate(*a,**k):
                for _ in range(3 if case=='early_generation' else 40):assert owner.forward(input_ids=SimpleNamespace(shape=(2,1))) is returned
                return returned
            model=SimpleNamespace(modules=lambda:[owner],named_modules=lambda:[('text',owner)],generate=generate)
            scope=dict(contextmanager=contextmanager,unwrap_model_for_generation=unwrap,FastLanguageModel=SimpleNamespace(for_inference=lambda *a,**k:None,for_training=lambda *a,**k:None),torch=fake)
            exec(compile(ast.Module(body=[cm],type_ignores=[]),str(RL)+':actualCM','exec'),scope)
            inspect.getfile=lambda value:str(API) if value is Profiler else getfile(value)
            worker.Path=lambda value:HELPER if str(value)=='/input/generation-profiler-helper.py' else actualPath(value)
            with tempfile.TemporaryDirectory(prefix='large-profile10-actualTRL-') as tmp:
                worker.OUTPUT=Path(tmp)/'reference.json';result={};restore=worker.bind_generation_profile_from_pinned_source(fake,model,result);helper_outer=model.generate
                try:
                    with scope['unsloth_unwrap_model_for_generation'](model) as unwrapped:
                        clone_outer=unwrapped.generate;assert unwrapped.generate() is returned
                        assert model.generate is clone_outer and owner.forward is forward
                        if case=='normal32_with_posttrain_detach':assert unwrapped.generate() is returned and model.generate is clone_outer
                except RuntimeError:assert case in ('native_error','profiler_error')
                else:assert case in ('normal32_with_posttrain_detach','early_generation')
                assert model.generate is helper_outer
                restore();assert model.generate is generate and owner.forward is forward
                model.generate=generate  # Exact original worker success-path detach remains intact.
                restore();restore();assert result['generation_profile']['restored']
                assert result['generation_profile_binding']['aggregate_output_limit_bytes']==2*2**30
                cases.append(dict(case=case,actual_RL_context_source_executed=True,outer_preserved_until_CM_exit=True,posttrain_detach_safe=True,terminal_idempotent=True,events=events))
    finally:worker.Path=actualPath;worker.OUTPUT=actualOutput;inspect.getfile=getfile
    default=subprocess.run([sys.executable,'-B',str(WORKER)],capture_output=True,text=True,timeout=5);assert default.returncode==0 and json.loads(default.stdout)['frameworks_GPU_Docker_calls']==0
    report.update(worker=pin(WORKER),protected_worker9=pin(OLD),reused_routing_CPUproof9=pin(oldproof),
        exact_worker9_inverse_except_profile_only_and_identity=True,large_STOP_PAD_410packed_r32_G2_100schedule_stop2_900s_2GiB_math_unchanged=True,
        profile_helper=pin(HELPER),profile_helper_CPUproof=pin(HELPER_PROOF),actual_Torch_profiler_source=pin(API),actual_RL_clone_source=pin(RL),
        actual_binder_helper_RL_lifecycle_CPU_cases=cases,profile_only_after_heldout_initial_checkpoint=True,
        profile_success_restore_aftertrain_before_generate_detach=True,profile_terminal_restore_before_computational_and_head=True,
        cached_Python_quantstate_witness_no_property_or_values=True,actual_CUDA_kernel_route_profiler_capture_and_whole_pipeline_quality_held=True,seconds=time.monotonic()-began)
    PROOF.write_text(json.dumps(report,indent=2)+'\n')
    prior=H/'baseline32k-unsloth-large-GRPO32K-sharded-PREP-v9.json';prep=copy.deepcopy(json.loads(prior.read_text()))
    prep.update(schema='baseline32k_unsloth_large_GRPO32K_sharded_PREP_v10',worker=pin(WORKER),CPU_source_proof=pin(PROOF),CPU_source_proof_script=pin(Path(__file__).resolve()),protected_v9=pin(OLD),
        status='GENERATION_PROFILE_ONLY_SOURCE_AND_ACTUAL_CLONE_LIFECYCLE_CPU_PROVED_RUNTIME_HELD',
        source_changes='Profile-only helperload/install/aftertrain+terminalrestore and versionidentity. Native31BSTOP/PAD/packed410/model/math/learners/strictguards originallarge9 unchanged.',
        decision='Attribute nativeG2 generation GPUstages/launchgaps/kernelroute and actualcachedInt4state. Diagnostic only; no MFU/speed/numericalquality promotion.')
    env=prep['runtime']['environment'];env.pop('BASELINE32K_UNSLOTH_LARGE_SHARDED_V9_ROOT_ALLOWED');env['BASELINE32K_UNSLOTH_LARGE_SHARDED_V10_ROOT_ALLOWED']='1'
    for key in ('HF_HOME','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR'):env[key]=env[key].replace('large-sharded-v9-cache','large-sharded-v10-cache')
    prep['future_root_basis'].update(candidate_worker_sha256=pin(WORKER)['sha256'],unused_metadata_route_CPUproof_sha256=pin(PROOF)['sha256'])
    prep['unused_metadata_route_input_mount']=dict(host_path=str(PROOF),inside_path='/input/unused-metadata-routing-proof.json')
    mounts=prep['runtime']['read_only_inputs'];mounts[:]=[x for x in mounts if x.get('inside_path')!='/input/unused-metadata-routing-proof.json']
    mounts.extend([prep['unused_metadata_route_input_mount'],dict(host_path=str(HELPER),inside_path='/input/generation-profiler-helper.py')])
    sources=[WORKER,OLD,PROOF,Path(__file__).resolve(),prior,oldproof,HELPER,HELPER_PROOF,API,RL,H/'baseline32k-unsloth-E2B-GRPO32K-sharded-worker-v9.py']
    prep['source_sha256'].update({str(x):pin(x)['sha256'] for x in sources})
    prep['generation_profile']=dict(helper_source=pin(HELPER),helper_CPUproof=pin(HELPER_PROOF),actual_profiler_source=pin(API),actual_RL_clone_source=pin(RL),
        maximum_completed_text_calls=32,soft_stop_after_return_seconds=30,trace_max_bytes=16*2**20,additional_output_max_bytes=32*2**20,aggregate_output_limit_bytes=2*2**30,
        record_shapes=False,profile_memory=False,with_stack=False,with_flops=False,
        cached_quantstate_scope='First andthreshold-last observedTextModel return insideactualgeneration; vars(module) cachedInt4state only. Module/qs training/layout/fastcacheNone/bits/dtype/grad enabled. Earlycompletionlastunknown. Kernelbranch requires actualtrace.',
        restore_scope='Capturestop restoresownedinnerforward only; temporaryTRLcloneouter preserved. Subsequentgenerate passthrough. Successrestore aftertrainbeforeoriginalgenerate detach, plus idempotentterminalfinallybeforeexistingguards/head.',
        scope='Concurrent diagnostic nativegeneration prefill/compile/decode. Profiler overhead/intrinsicstop synchronization, not controlledperformance or sustainedMFU evidence.')
    prep['held_runtime_gates'].insert(0,'Freshparent13/admission/allocation/currentowner/sourcepin review; actualprofilerGPUtrace complete+size, helper4/TRLrestoration andInt4state snapshots are outcomes. Do not infernativefusedW4frompackedcheckpoint.')
    PREP.write_text(json.dumps(prep,indent=2)+'\n');print(json.dumps(dict(worker=pin(WORKER),CPUproof=pin(PROOF),PREP=pin(PREP))))

if __name__=='__main__':main()
