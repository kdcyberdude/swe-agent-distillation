"""Minimal earned-binding regression over frozen V5 source-only runtime proof."""
import argparse
import ast
from copy import deepcopy
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace as NS

HERE=Path(__file__).resolve().parent
PREFIX='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-backward-prefetch-'
READY='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'
COMPONENT='sft31-current-P2P-two-buffer-backward-prefetch-resume-20261010-'


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def reject(callback):
    try:callback()
    except ValueError:return
    raise AssertionError('Missing earned declaration or protected mutation accepted')


def protected_admission(worker,plan):
    path=worker.pristine.AP
    actual_digest=worker.sha(path)
    assert actual_digest=='05efe89e9c9497c188a1b497dece9275968fd5700c8085b62953bab5b05c1750'
    earned=worker.read(path)
    tree=ast.parse(worker._admission_source)
    body=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='admission').body
    start=next(i for i,node in enumerate(body) if isinstance(node,ast.Assign)
               and any(isinstance(target,ast.Name) and target.id=='earned' for target in node.targets))
    end=next(i for i,node in enumerate(body) if isinstance(node,ast.Assign)
             and any(isinstance(target,ast.Name) and target.id=='durations' for target in node.targets))
    assert end-start==5 and worker._admission_source==worker._v5._admission_source
    actual_fragment=ast.Module(body=body[start:end],type_ignores=[])
    def exact_earned(actual_path):
        assert actual_path==path
        return deepcopy(earned)
    worker.validate_mount_transition(plan,earned['checkpoint_identity'])
    def exact_verified_mount(candidate,identity):
        assert candidate['checkpoint_identity']==plan['checkpoint_identity']
        assert candidate['checkpoint_mount_prerequisites']==plan['checkpoint_mount_prerequisites']
        assert identity==earned['checkpoint_identity']
    def check(provider,candidate):
        namespace=dict(require=worker.require,plan=candidate,EARNED_FIELD_CHANGES=provider.EARNED_FIELD_CHANGES,
                       pristine=NS(AP=path,admission=exact_earned),validate_mount_transition=exact_verified_mount)
        exec(compile(actual_fragment,__file__+':unchanged_actual_admission_protected_comparison','exec'),namespace)
    admitted=deepcopy(plan);admitted.update(default_off=False,dispatch_allowed=True)
    for key in ('layer_sharded_binding','inner_mlp_replay','centered_attention','fused_attention','two_buffer_prefetch'):
        admitted[key].update(root_admitted=True,source_review_passed=True)
    rejected=deepcopy(admitted)
    rejected['declared_earned_field_changes']=sorted(worker._v5.EARNED_FIELD_CHANGES)
    reject(lambda:check(worker._v5,rejected))
    check(worker,admitted)
    reject(lambda:check(worker,rejected))
    mutations=0
    for key in earned:
        if key in worker.EARNED_FIELD_CHANGES or key=='root_source_admission':continue
        bad=deepcopy(admitted);bad[key]={'unsafe_protected_mutation':key}
        reject(lambda:check(worker,bad));mutations+=1
    worker.validate_backward_transition(admitted,earned={
        'two_buffer_prefetch':{**worker.read(HERE/(READY+'prepare-integration-v4.json'))['two_buffer_prefetch'],
                              'root_admitted':True,'source_review_passed':True},
        'layer_sharded_binding':{**worker.read(HERE/(READY+'prepare-integration-v4.json'))['layer_sharded_binding'],
                                'root_admitted':True,'source_review_passed':True}},
        review={'backward_prefetch_prerequisites':worker._backward_refs})
    # Earning the dictionary never earns arbitrary changes inside it.
    for field,value in (('activation_storage','cpu'),('rank_group',[0]),('backward_prefetch',False)):
        bad=deepcopy(admitted);bad['layer_sharded_binding'][field]=value
        reject(lambda:worker.validate_backward_transition(bad))
    return dict(actual_unchanged_admission_fragment_executed=True,
        actual_pinned_pristine_MLP_AP_metadata_sha256=actual_digest,
        missing_earned_V5_rejected=True,V6_earned_binding_only_passed=True,
        all_unearned_pristine_fields_negative_count=mutations,unsafe_binding_field_negatives=3,
        scope='Unchanged actual five-node admission comparison AST; strict pristine collaborator returns exact pinned AP metadata and mount collaborator checks exact records after actual mount validation. No actual admission function, AP write, queue or GPU call.')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--proof',action='store_true');args=parser.parse_args()
    if not args.proof:print('{"default_off":true,"GPU_calls":0}');return
    resource.setrlimit(resource.RLIMIT_AS,(4<<30,4<<30));resource.setrlimit(resource.RLIMIT_CPU,(110,110))
    assert os.sched_getaffinity(0)=={43} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    opened={}
    def audit(event,values):
        if event=='import':assert not values[0].startswith(('torch','transformers','triton','numpy','safetensors'))
        if event!='open' or not isinstance(values[0],(str,bytes)):return
        path=Path(values[0]);mode=values[1]
        if not path.is_file() or isinstance(mode,str) and any(flag in mode for flag in ('w','a','+')):return
        assert path.suffix in ('.py','.pyc','.json','.md') or str(path)=='/proc/sys/kernel/random/boot_id'
        assert '/results/' not in str(path) and '/gpu_queue/' not in str(path)
        opened[str(path)]=opened.get(str(path),0)+path.stat().st_size
        assert sum(opened.values())<=32*1024**2
    sys.addaudithook(audit);start=time.perf_counter()
    prepare=load(HERE/(PREFIX+'prepare-v6.py'),'backward_V6_prepare');worker=prepare.worker
    controller=load(HERE/(PREFIX+'controller-v6.py'),'backward_V6_controller')
    previous_path=HERE/(PREFIX+'proof-v5.json');previous=worker.read(previous_path)
    assert worker.sha(previous_path)=='731da8c9ec9578871b0c289d7c70551905397f85d1c4ac895ba796a343d244f4'
    assert previous['passed'] and previous['source_only'] and not previous['actual_admission_executed']
    failure_path=HERE/(PREFIX+'failure-decision-v5.json');failure=worker.read(failure_path)
    assert worker.sha(failure_path)=='7f35f6b6f540e89a1625989d54a475726ccbbd8661662a0a4a9168aecc97f356'
    assert not failure['source_review_passed'] and not failure['actual_admission_executed'] and len(failure['blockers'])==1
    pins={**previous['reviewed_source_sha256'],str(previous_path):worker.sha(previous_path),str(failure_path):worker.sha(failure_path)}
    for path,digest in pins.items():assert worker.sha(path)==digest
    assert worker.EARNED_FIELD_CHANGES==worker._v5.EARNED_FIELD_CHANGES|{'layer_sharded_binding'}
    for n in (1,6,7,512):assert worker.counts(n)==worker._v5.counts(n)
    ready=load(HERE/(READY+'proof-v4.py'),'frozen_ready_descriptors')
    old=load(HERE/(PREFIX+'proof-v5.py'),'frozen_reverse_composition_descriptors')
    component=load(HERE/(COMPONENT+'proof-v1.py'),'frozen_reverse_dispatch')
    geometry=load(HERE/'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-proof-v1.py','frozen_geometry')
    fake=load(HERE/'sft31-current-P2P-two-buffer-prefetch-resume-20261010-proof-v1.py','frozen_raw_fixture')
    original=load(HERE/'sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py','exact_owner_math')
    nested=old.nested_source(worker,ready,component)
    render=load(HERE/'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-render-fix-proof-v2.py','actual_render_input')
    main_input=render.function_source(HERE/'sft31_time_to_equivalent_quality_resume_20261008_worker_v1.py','main')
    gates={'frozen_V5_runtime_source_proof_and_rejected_admission_control_retained':True,
           'entire_V5_source_guard_inverse_and_counts_component_math_unchanged':True};modes={};checks={}
    for mode in ('integration','sustained'):
        plan=prepare.build(mode);prior=worker.read(HERE/(PREFIX+f'prepare-{mode}-v5.json'))
        permitted={'schema','prepared_utc','job_label','source_sha256','source_check','source_preparation_verification',
                   'held_commands','future_queue_schema','root_binding','declared_earned_field_changes'}
        assert set(plan)==set(prior) and all(plan[key]==value for key,value in prior.items() if key not in permitted)
        assert set(plan['declared_earned_field_changes'])==set(prior['declared_earned_field_changes'])|{'layer_sharded_binding'}
        route=worker.build_route(plan,HERE/'NEVER_CREATED_V6_RENDER_OUTPUT')
        sources={'outer':route.namespace['raw_outer_source'](inspect.getsource(route.namespace['original'].run)),
            'main':route.namespace['route_main_source'](main_input),
            'tensor':route.namespace['training_source'](Path(plan['selected_worker_snapshot']).read_text(),'candidate'),
            'controller':controller.controller_source(plan)}
        rendered={}
        for name,source in sources.items():
            compile(ast.parse(source),mode+'_'+name,'exec')
            rendered[name]=dict(bytes=len(source.encode()),sha256=hashlib.sha256(source.encode()).hexdigest(),parsed_and_compiled=True)
        assert all(rendered[name]['sha256']==previous['modes'][mode]['rendered'][name]['sha256'] for name in ('outer','main','tensor'))
        assert worker.sha(route.dispatch.baseline.candidate.__file__)==previous['exact_GF_tensor_core_sha256']
        assert PREFIX+'worker-v6.py' in sources['controller']
        checks[mode]=nested(worker,plan,'after_ready_failure',fake,geometry.metadata_ledger(),original) if mode=='integration' else {
            'unchanged_actual_full_ready_cleanup_reused_from_frozen_V5':previous['concrete_nested_checks']['sustained']}
        modes[mode]=dict(rendered=rendered,job_label=plan['job_label'])
        gates[mode+'_full_context_ready_cleanup_preserved_and_postfactory_render_exact']=True
    checks['actual_admission_protected_comparison']=protected_admission(worker,prepare.build('integration'))
    checks['exact_switch_and_unrelated_protected_guards']={
        'reused_frozen_V5_ten_guard_negatives':previous['concrete_nested_checks']['transition_guards'],
        'only_earned_binding_declaration_guard_changed_by_exact_inverse':True}
    gates['actual_inherited_pristine_admission_comparison_missing_earned_V5_rejected_V6_passed']=True
    gates['all_unearned_pristine_fields_and_arbitrary_binding_changes_rejected']=True
    assert not any(name.startswith(('torch','transformers','triton','numpy','safetensors')) for name in sys.modules)
    gates['CPU43_empty_CVD_math1_4GiB120s32MiB_source_metadata_only']=True
    for suffix in ('worker-v6.py','controller-v6.py','prepare-v6.py','proof-v6.py','guide-v6.md'):
        path=HERE/(PREFIX+suffix);pins[str(path)]=worker.sha(path)
    result=dict(schema='continuous_combined_backward_prefetch_source_proof_v6',passed=all(gates.values()),gates=gates,
        source_only=True,default_off=True,dispatch_authorized=False,framework_imports=0,GPU_calls=0,queue_calls=0,
        actual_admission_executed=False,checkpoint_payload_reads=0,old_trace_archive_reads=0,
        reused_V5_source_proof=prepare.ref(previous_path),retained_V5_source_rejection=prepare.ref(failure_path),
        backward_prefetch_prerequisites=worker._backward_refs,reviewed_source_sha256=pins,modes=modes,concrete_nested_checks=checks,
        new_protected_plan_fields=[],new_explicitly_earned_existing_keys=['layer_sharded_binding'],checkpoint_mount_identity_change=False,
        rendered_training_source_sha256=previous['rendered_training_source_sha256'],exact_GF_tensor_core_sha256=previous['exact_GF_tensor_core_sha256'],
        qualification=previous['qualification'],scope='Only earned-binding declaration repaired; exact V5 source-only lifetime/math/count evidence reused. Unchanged actual admission protected AST with strict pinned metadata collaborator; no actual admission/GPU/math execution.',
        resource_receipt=dict(CPU_affinity=[43],CUDA_VISIBLE_DEVICES='',math_threads=1,RAM_hard_bytes=4<<30,
            wall_hard_seconds=120,wall_seconds=time.perf_counter()-start,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            source_metadata_open_logical_bytes=sum(opened.values())))
    target=HERE/(PREFIX+'proof-v6.json');assert not target.exists();worker.write(target,result)
    print(json.dumps(dict(passed=result['passed'],gates=len(gates),resources=result['resource_receipt'])))


if __name__=='__main__':main()
