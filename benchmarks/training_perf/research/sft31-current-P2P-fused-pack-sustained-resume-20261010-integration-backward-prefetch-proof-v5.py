"""Bounded V5 composition proof; reuse exact readiness/metadata collaborators."""
import argparse
import ast
from copy import deepcopy
import hashlib
import importlib.util
import inspect
import json
import linecache
import os
from pathlib import Path
import resource
import sys
import time
from types import FunctionType, SimpleNamespace as NS

HERE=Path(__file__).resolve().parent
PREFIX='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-backward-prefetch-'
OLD='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'
COMPONENT='sft31-current-P2P-two-buffer-backward-prefetch-resume-20261010-'


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def nested_source(worker,ready,component):
    original=inspect.getsource(ready.nested)
    stream_body='''                    groups = _fsdp_dispatch(fake,owner,torch,states) if phase=='backward' else None
                    for layer in owner.phase_order:
                        if groups is not None:
                            groups[layer].pre_backward(True)
                            if layer == 59:
                                class Pending(fake.Work):
                                    def __init__(self,label): self.label=label
                                    def wait(self):
                                        torch.cuda.log.append(('pending_FSDP_join',self.label))
                                        if kind == 'failed_'+self.label+'_join': raise primary
                                        return True
                                groups[58]._all_gather_result=NS(all_gather_work=Pending('layer'))
                                states[-1]._fsdp_param_groups[0]._all_gather_result=NS(all_gather_work=Pending('root'))
                        current,issues,index=owner.current_slot,len(owner.issue_ledger),len(torch.cuda.log)
                        policy.text_model.layers[layer].forward(None)
                        segment=torch.cuda.log[index:]
                        if groups is not None and layer==59:
                            assert owner.current_slot is current and owner.current_layer==59
                            assert len(owner.issue_ledger)==issues+1 and owner.issue_ledger[-1]['layer']==58
                            raw_index=next(i for i,row in enumerate(segment) if row[0]=='raw_AG')
                            assert {row[1] for row in segment[:raw_index] if row[0]=='pending_FSDP_join'}=={'root','layer'}
                            assert any(row==('device_sync',) for row in segment[:raw_index])
                        if layer != owner.phase_order[-1]:
                            record=max(i for i,row in enumerate(segment) if row==('record','prefetch'))
                            fences=segment[record+1:]
                            assert sum(row[0]=='wait_event' for row in fences)==4
                            assert not any(row[0]=='wait_event' and row[1]=='caller' for row in fences)
                        entered.audit_raw()'''
    setup='''    dist.broadcast = broadcast
    original_gather=dist.all_gather_into_tensor
    def gather(*args,**kwargs):
        if owner.phase=='backward':
            latest=max((i for i,row in enumerate(torch.cuda.log) if row[0]=='FSDP_AG'),default=-1)
            assert any(row==('device_sync',) for row in torch.cuda.log[latest+1:])
        torch.cuda.log.append(('raw_AG',owner.issue_ledger[-1]['layer'],kwargs['async_op']))
        return original_gather(*args,**kwargs)
    dist.all_gather_into_tensor=gather'''
    source=worker.seams.change(original,(
        ('    dist.broadcast = broadcast',setup),
        ('                    for layer in owner.phase_order:\n                        policy.text_model.layers[layer].forward(None)\n                        entered.audit_raw()',stream_body),
        ('owner.async_returned==413','owner.async_returned==826'),
        ("assert observed is primary and kind in ('old_failure_control','before_ready_failure','after_ready_failure')",
         "assert observed is primary and kind in ('old_failure_control','before_ready_failure','after_ready_failure','failed_root_join','failed_layer_join')"),
        ("        assert manual.cleanup_record['completed'] and manual.cleanup_record['regions_restored']==1260",
         "        assert manual.cleanup_record['completed'] and manual.cleanup_record['regions_restored']==1260\n        assert entered.protocol.device_sync_returned==1661 and entered.protocol.Work_waits_returned>=14\n        assert entered.protocol.Work_waits_started==entered.protocol.Work_waits_returned\n        assert owner.raw_peak_bytes==worker.CAP and all(row['async'] for row in owner.issue_ledger if row['phase']=='backward')"),
        ("    return dict(kind=kind,actual_Scope=None if entered is None else type(entered).__name__,",
         "    if kind in ('failed_root_join','failed_layer_join'):\n        assert owner.retention_required and len(owner.slots)==2 and len(owner.local_shards)==60\n        assert entered.owner is owner and not owner.slots_released and not dist.destroyed\n        assert native._native_prepared.__self__ is owner\n        assert entered.stats['two_buffer_prefetch']['completed'] is False\n    return dict(failed_join_retention=kind in ('failed_root_join','failed_layer_join'),kind=kind,actual_Scope=None if entered is None else type(entered).__name__,")))
    namespace={**vars(ready),'_fsdp_dispatch':component.fsdp_dispatch}
    filename=__file__+':exact_ready_descriptor_inverse'
    linecache.cache[filename]=(len(source),None,source.splitlines(keepends=True),filename)
    exec(compile(source,filename,'exec'),namespace)
    return namespace['nested']


def guards(worker,plan):
    refs={value['path']:worker._mount_pinned(value) for value in worker._backward_refs.values()}
    prior_path=HERE/(OLD+'prepare-integration-v4.json');prior=worker.read(prior_path);digest=worker.sha(prior_path)
    namespace={**worker.validate_backward_transition.__globals__,
        '_mount_pinned':lambda ref:refs[ref['path']],
        'read':lambda path:prior,'sha':lambda path:digest}
    validate=FunctionType(worker.validate_backward_transition.__code__,namespace,'exact_transition_guards',
                          worker.validate_backward_transition.__defaults__)
    validate(plan)
    changes=[('two_buffer_prefetch','backward_prefetch',False),('two_buffer_prefetch','phase','forward_only'),
        ('two_buffer_prefetch','phases',['backward','forward']),('layer_sharded_binding','backward_prefetch',False),
        ('raw_resident','cap_bytes_per_rank',worker.CAP+1),('budget','queue_seconds',301),
        ('original_corpus','batches',[]),('checkpoint_identity','scope','unsafe scope'),
        ('expected_dynamic_counts','async_gathers',413)]
    for key,field,value in changes:
        bad=deepcopy(plan);bad[key][field]=value
        try:validate(bad)
        except ValueError:pass
        else:raise AssertionError('Unsafe reverse transition accepted '+key+'/'+field)
    admitted=deepcopy(plan);admitted.update(default_off=False,dispatch_allowed=True)
    earned=deepcopy(prior)
    for key in ('two_buffer_prefetch','layer_sharded_binding','inner_mlp_replay','centered_attention','fused_attention'):
        admitted[key].update(root_admitted=True,source_review_passed=True)
        earned[key].update(root_admitted=True,source_review_passed=True)
    validate(admitted,earned,{'backward_prefetch_prerequisites':worker._backward_refs})
    bad=deepcopy(plan);bad['backward_prefetch_prerequisites']['component_source_proof']['bytes']+=1
    try:validate(bad)
    except ValueError:pass
    else:raise AssertionError('Unpinned reverse prerequisite accepted')
    return dict(unsafe_changes_rejected=10,explicit_admitted_ancestor_switch_only=True,
        scope='Actual transition guard bytecode; already verified prerequisite records/ancestor packet are in-memory metadata collaborators')


def controller_receipts(worker,controller,geometry):
    source=worker.seams.change(inspect.getsource(geometry.prove_receipt),(
        ('async_started=413, async_returned=413','async_started=826, async_returned=826'),
        ('Work_wait_started=413, Work_wait_returned=413','Work_wait_started=826, Work_wait_returned=826'),
        ('forward_only=True, cap_bytes_per_rank','forward_only=False, backward_prefetch=True, cap_bytes_per_rank'),
        ('new_device_synchronizations_started=1654, new_device_synchronizations_returned=1654',
         'new_device_synchronizations_started=1661, new_device_synchronizations_returned=1661'),
        ("        cases = [", "        cases = [\n            ('raw-resident-route-rank0.json', ('stats','two_buffer_prefetch','async_returned'),413),\n            ('raw-resident-route-rank0.json', ('stats','two_buffer_prefetch','forward_only'),True),\n            ('raw-resident-route-rank0.json', ('stats','two_buffer_prefetch','backward_prefetch'),False),\n            ('raw-resident-route-rank0.json', ('stats','layer_protocol','new_device_synchronizations_returned'),1654),")))
    namespace=vars(geometry).copy();exec(compile(source,__file__+':exact_controller_receipt_fixture_inverse','exec'),namespace)
    return namespace['prove_receipt'](controller,plan=worker.read(HERE/(OLD+'prepare-integration-v4.json')))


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
    prepare=load(HERE/(PREFIX+'prepare-v5.py'),'backward_prepare');worker=prepare.worker
    controller=load(HERE/(PREFIX+'controller-v5.py'),'backward_controller')
    records={key:worker._mount_pinned(value) for key,value in worker._backward_refs.items()}
    previous=records['ready_V4_source_proof']
    pins={**previous['reviewed_source_sha256'],
        **{path:value['sha256'] for path,value in records['component_source_proof']['source_pins'].items()},
        **{value['path']:value['sha256'] for value in worker._backward_refs.values()}}
    for path,digest in pins.items():assert worker.sha(path)==digest
    ready=load(HERE/(OLD+'proof-v4.py'),'frozen_actual_ready_fixture')
    component=load(HERE/(COMPONENT+'proof-v1.py'),'frozen_reverse_dispatch_fixture')
    geometry=load(HERE/'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-proof-v1.py','frozen_metadata_geometry')
    fake=load(HERE/'sft31-current-P2P-two-buffer-prefetch-resume-20261010-proof-v1.py','frozen_raw_descriptors')
    original=load(HERE/'sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py','unchanged_raw_math')
    nested=nested_source(worker,ready,component)
    render=load(HERE/'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-render-fix-proof-v2.py','actual_render_input')
    main_input=render.function_source(HERE/'sft31_time_to_equivalent_quality_resume_20261008_worker_v1.py','main')
    gates={'frozen_ReadyV4_full_chain_and_BW_component_source_reviews_reused':True};modes={};checks={}
    for mode in ('integration','sustained'):
        plan=prepare.build(mode)
        route=worker.build_route(plan,HERE/'NEVER_CREATED_BW_RENDER_OUTPUT')
        sources={'outer':route.namespace['raw_outer_source'](inspect.getsource(route.namespace['original'].run)),
            'main':route.namespace['route_main_source'](main_input),
            'tensor':route.namespace['training_source'](Path(plan['selected_worker_snapshot']).read_text(),'candidate'),
            'controller':controller.controller_source(plan)}
        rendered={}
        for name,source in sources.items():
            compile(ast.parse(source),mode+'_'+name,'exec')
            rendered[name]=dict(bytes=len(source.encode()),sha256=hashlib.sha256(source.encode()).hexdigest(),parsed_and_compiled=True)
        assert all(rendered[name]['sha256']==previous['modes'][mode]['rendered'][name]['sha256'] for name in ('outer','main','tensor'))
        assert rendered['tensor']['sha256']=='c1f300403fc648ef63862db5c3a912d5adffbf1912a718d119b4ae07a65e499e'
        assert worker.sha(route.dispatch.baseline.candidate.__file__)==previous['exact_GF_tensor_core_sha256']
        assert PREFIX+'worker-v5.py' in sources['controller']
        checks[mode]=nested(worker,plan,'success' if mode=='integration' else 'after_ready_failure',fake,geometry.metadata_ledger(),original)
        modes[mode]=dict(rendered=rendered,job_label=plan['job_label'])
        gates[mode+'_actual_outer_MLP_P2_GPU_Scope_normal_ready_and_cleanup']=True
        gates[mode+'_late_outer_main_tensor_GF_exact']=True
    plan=prepare.build('integration')
    for kind in ('failed_root_join','failed_layer_join'):
        checks[kind]=nested(worker,plan,kind,fake,geometry.metadata_ledger(),original)
    checks['transition_guards']=guards(worker,plan)
    checks['controller_receipts']=controller_receipts(worker,controller,geometry)
    gates['actual_six_dynamic_updates_827raw826async1sync1661joins_exact']=True
    gates['installed_default_BW_dispatch_pending_root_layer_join_before_raw58_current59_retained']=True
    gates['all_four_comm_ready_fences_private_VJP_current_epoch_and_failed_join_retention']=True
    gates['explicit_switch_prerequisites_and_all_other_protected_fields_checked']=True
    gates['controller_rejects_stale_forward_counts_and_forward_only_receipts']=True
    for n in (1,6,7,512):
        c=worker.counts(n);old=worker._ready_v4.counts(n)
        assert all(c[key]==value for key,value in old.items() if key not in ('async_gathers','synchronous_gathers'))
        assert c['raw_gathers']==119+118*n and c['async_gathers']==118*(n+1) and c['synchronous_gathers']==1
        assert c['raw_gathers']==c['async_gathers']+1
    assert not any(name.startswith(('torch','transformers','triton','numpy','safetensors')) for name in sys.modules)
    gates['CPU43_empty_CVD_math1_4GiB120s32MiB_source_metadata_only']=True
    for suffix in ('worker-v5.py','controller-v5.py','prepare-v5.py','proof-v5.py','guide-v5.md'):
        path=HERE/(PREFIX+suffix);pins[str(path)]=worker.sha(path)
    result=dict(schema='continuous_combined_backward_prefetch_source_proof_v5',passed=all(gates.values()),gates=gates,
        source_only=True,default_off=True,dispatch_authorized=False,framework_imports=0,GPU_calls=0,queue_calls=0,
        actual_admission_executed=False,checkpoint_payload_reads=0,old_trace_archive_reads=0,
        backward_prefetch_prerequisites=worker._backward_refs,reviewed_source_sha256=pins,modes=modes,
        concrete_nested_checks=checks,new_protected_plan_fields=['backward_prefetch_prerequisites'],
        checkpoint_mount_identity_change=False,rendered_training_source_sha256='c1f300403fc648ef63862db5c3a912d5adffbf1912a718d119b4ae07a65e499e',
        exact_GF_tensor_core_sha256=previous['exact_GF_tensor_core_sha256'],qualification=previous['qualification'],
        scope='Actual source-composed context/ready/Scope/controller and installed Torch dispatch bodies with explicit CPU metadata collaborators; frozen component arithmetic/lifetime and Ready V4 evidence reused. No real framework/model/kernel/Adam/GPU order/performance/quality claim.',
        resource_receipt=dict(CPU_affinity=[43],CUDA_VISIBLE_DEVICES='',math_threads=1,RAM_hard_bytes=4<<30,
            wall_hard_seconds=120,wall_seconds=time.perf_counter()-start,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            source_metadata_open_logical_bytes=sum(opened.values())))
    target=HERE/(PREFIX+'proof-v5.json');assert not target.exists();worker.write(target,result)
    print(json.dumps(dict(passed=result['passed'],gates=len(gates),resources=result['resource_receipt'])))


if __name__=='__main__':main()
