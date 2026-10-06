"""Additive conditional eagernorm25/BW20 CPU closure; no live admission."""
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'; REPORTS = LAB / 'reports'
sys.path.insert(0, str(LAB / 'adapters'))
import qat_recomputed_serial_update_v25 as update


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(name): return json.loads((REPORTS / name).read_text())
def link(path): return {'path': str(path), 'sha256': sha(path)}
def publish(name, value):
    path = REPORTS / name
    with path.open('x') as stream: json.dump(value, stream, indent=2, sort_keys=True); stream.write('\n')
    return path


def namespace(value):
    for old,new in (('qat_recomputed_serial_update_v22','qat_recomputed_serial_update_v25'),
        ('k6_restore_only_v22','k6_restore_only_v25'),('qat_bf16_recomputed_policy_v22','qat_bf16_recomputed_policy_v25'),
        ('qat_bf16_context32k_backward_v18','qat_bf16_context32k_backward_v20'),
        ('BF16CONTEXT32KBACKWARD18','BF16CONTEXT32KBACKWARD20'),('bf16context32kbackward18','bf16context32kbackward20'),
        ('K6MATCHEDCASTUPDATE22','K6MATCHEDCASTUPDATE25'),('K6RESTOREONLY22','K6RESTOREONLY25'),
        ('k6_matched_cast22','k6_matched_cast25'),('admissions_v22','admissions_v25')):
        value=value.replace(old,new)
    return value


def rebound(value):
    if isinstance(value,str): return namespace(value)
    if isinstance(value,list): return [rebound(item) for item in value]
    if isinstance(value,dict): return {namespace(k):rebound(v) for k,v in value.items() if k not in ('source_sha256','exact_source_sha256')}
    return value


def refresh_links(value):
    if isinstance(value,dict):
        if set(value)=={'path','sha256'} and value['path'] is not None:
            path=Path(value['path']);path=path if path.is_absolute() else ROOT/path
            if path.exists():value['sha256']=sha(path)
        else:
            for item in value.values():refresh_links(item)
    elif isinstance(value,list):
        for item in value:refresh_links(item)


def port(command,value):
    command=list(command)
    if '--master-port' in command:command[command.index('--master-port')+1]=str(value)
    else:
        indices=[i for i,item in enumerate(command) if item.startswith('--master-port=')];assert len(indices)==1
        command[indices[0]]='--master-port='+str(value)
    return command


def main():
    runtime_path=REPORTS/'k6_matched_cast25_actual_runtime_contract_CPU_v1.json';runtime=read(runtime_path.name)
    assert all(runtime.get(k)==v for k,v in update.CONTRACT.items())
    assert runtime['maximum_segment_tokens']==32768 and runtime['backward_only'] is False
    pins={}
    for name in ('qat_recomputed_serial_update_v22_CPU_candidate.json','qat_bf16_context32k_backward_v18_CPU_candidate.json',
                 'qat_actor_eager_native_norm_forward_v2_CPU_candidate.json'):
        old=read(name)
        for relative,digest in old['source_sha256'].items():
            assert relative not in pins or pins[relative]==digest,relative
            assert sha(ROOT/relative)==digest,relative
            pins[relative]=digest
        pins[str((REPORTS/name).relative_to(ROOT))]=sha(REPORTS/name)
    review=REPORTS/'qat_actor_eager_native_norm_forward_v1_independent_CPU_source_review24_v1.json'
    new=[Path(__file__),runtime_path,review,
        LAB/'adapters/qat_recomputed_serial_update_v25.py',LAB/'adapters/k6_restore_only_v25.py',
        LAB/'adapters/qat_bf16_context32k_backward_v20.py',LAB/'tests/test_k6_matched_cast25_bindings.py',
        LAB/'tests/test_qat_bf16_context32k_backward_v20.py']
    for prefix in ('k6_matched_cast25_bindings','qat_bf16_context32k_backward_v20'):
        for suffix in ('stdout','stderr'):new.append(REPORTS/(prefix+'_CPU.'+suffix))
    new.extend([REPORTS/'k6_matched_cast25_runtime_generation_CPU_receipt_v1.json',
        REPORTS/'actor_eager_native_norm32768_component_v1_CPU_candidate.json',
        REPORTS/'actor_eager_native_norm32768_component_v1_root_template.json',
        REPORTS/'actual_C_native_norm32768_component_verified_v1.json',
        REPORTS/'qat_actor_literal_norm_forward_v1_independent_CPU_source_review_v1.json'])
    for name in ('actor_eager_native_norm32768_component_v1_CPU_candidate.json',
                 'actual_C_native_norm32768_component_verified_v1.json'):
        for relative,digest in read(name)['source_sha256'].items():
            assert relative not in pins or pins[relative]==digest,relative
            pins[relative]=digest
    for path in new:pins[str(path.relative_to(ROOT))]=sha(path)
    helper=REPORTS/'qat_actor_eager_native_norm_forward_v2_CPU_candidate.json'
    delta='Factory22 nativeFW/denseinputVJP/cache/attention/schedule/objective unchanged. All421 normFW now calls actual eager installed _C.rms_norm; same previous localTorch normVJP explicitly retained; nativeGPUcache released before multi-piece normcat/localVJP. Actual newall6fullmodel32768 BW20 and unchanged numerical gate remain required.'
    reuse=publish('k6_matched_cast25_focused_CPU_source_reuse_v1.json',{
        'kind':'k6_matched_cast25_focused_CPU_source_reuse_v1','created_at_utc':datetime.now(timezone.utc).isoformat(),
        'source_delta':delta,'new_actual_CPU_checks':{'update_restore_bindings':5,'BW20_bindings':4,'eagernorm_helper_author':2,'cache_lifetime25_CPU':2,'previous_norm_independent_nested_checkpoint':4},
        'CPU_outputs_gradients_scope':'MocknativeFW directvalue and previousTorch VJP exact; no claim of nativeCUDA finiteprecision derivative or actualCUDAfullmodelBW.',
        'unchanged_review_reuse_scope':'Source-equal parallel objective/schedule/allactionaudit/export/all6restore and attention8/CPUoffload/FSDP math only.',
        'eager_norm_independent_review':link(review),'optimizer_admission':False,'CUDA_initialized':False})
    pins[str(reuse.relative_to(ROOT))]=sha(reuse)
    common_pins=dict(sorted(pins.items()))
    packets=[]
    for oldname,newname,count,seconds in (
        ('qat_recomputed_serial_update_v22_CPU_candidate.json','qat_recomputed_serial_update_v25_CPU_candidate.json',5,.600),
        ('k6_restore_only_v22_CPU_candidate.json','k6_restore_only_v25_CPU_candidate.json',5,.600),
        ('qat_bf16_context32k_backward_v18_CPU_candidate.json','qat_bf16_context32k_backward_v20_CPU_candidate.json',4,.229)):
        value=rebound(read(oldname));value.update(source_sha256=dict(common_pins),source_count=len(common_pins),runtime_contract=runtime,
            CPU_guards_passed=count,CPU_elapsed_seconds=seconds,CUDA_initialized=False,optimizer_admission=False,
            status='conditional_eagernorm25_CPU_pass_actualnumerical_andall6BW20_pending',source_delta=delta,
            norm_author_CPU_candidate=link(helper),norm_CPU_candidate=link(helper),
            eager_norm_independent_review=link(review),focused_source_reuse=link(reuse),
            actual_eagernorm25_fullmodel32768_backward_verified=False,
            actual_eagernorm25_numerical_fixed_gate_passed=False)
        if 'contract' in value:value['contract']=update.CONTRACT
        if 'conditional_release' in value:value['conditional_release']='Fixed .02mean/.10max all44754actor-action audit must pass BEFORE oneAdamWstep; actualall6factory25 full32768BW20 required. Export/reload andall6restore exactfirstgenuine segment/step1/RNG/zeroextrastep then serving.'
        if count==4:
            value.update(CPU_stdout=link(REPORTS/'qat_bf16_context32k_backward_v20_CPU.stdout'),
                CPU_stderr=link(REPORTS/'qat_bf16_context32k_backward_v20_CPU.stderr'),proposed_not_reserved_port=29766,
                backward_proof_scope='Old factory9 full32768 proves unchanged attention/storage only. Nativecache component6 and normCPUsource checks do not qualify new eagernorm wholemodel; all6BW20 pending.')
            value['resource_request_template']['ports']=[29766]
        else:
            value.update(CPU_stdout=link(REPORTS/'k6_matched_cast25_bindings_CPU.stdout'),CPU_stderr=link(REPORTS/'k6_matched_cast25_bindings_CPU.stderr'))
            if 'pending_execution' in value:
                value['pending_execution']['command_argv']=port(value['pending_execution']['command_argv'],29768)
                value['pending_execution']['proposed_root_port_requires_live_free_check_and_lease']=29768
        refresh_links(value);packets.append(publish(newname,value))
    broad_pins={**common_pins,**{str(p.relative_to(ROOT)):sha(p) for p in packets}}
    root=rebound(read('qat_bf16_context32k_backward_v18_root_template_v1.json'))
    manifest=root['manifest_template'];resource=read(packets[2].name)['resource_request_template']
    manifest.update(source_sha256=dict(broad_pins),resource_request=resource,training_runtime_contract=runtime,
        update_runtime_contract_path=str(runtime_path),eager_norm_forward=update.CONTRACT['eager_norm_forward'],
        eager_norm_count=421,eager_norm_token_chunk=1024,eager_norm_input_gradient=update.CONTRACT['eager_norm_input_gradient'],
        norm_GPU_cache_release_before_cat_and_VJP=True,
        admission='Root-authorized actualfull32768 backward capacity diagnostic only, zerooptimizer; numerical failure preserved. Source/CPU/eagernorm independent review +originalowner/customattention gates required.',
        repairs=delta,scope='Actualentire32768 fullmodel P16384/A16384/world6 withfactory25nativebase+eager421normFW, retainedpreviouslocalVJP; nooptimizer/numericaladmission.',
        serving_parity_qualified=False,GRPO_update_qualified=False)
    manifest['command']=port(manifest['command'],29766)
    for key in ('weighted_norm_arithmetic','weighted_norm_preweight_dtype','unweighted_v_norm_arithmetic','actor_arithmetic_candidate','qk_arithmetic','decoder_arithmetic'):
        manifest[key]=runtime[key]
    root['existing_reviews_reused']['eager_native_norm_FW_review24']=link(review)
    root['actual_C_native_norm_component_candidate']=link(REPORTS/'actor_eager_native_norm32768_component_v1_CPU_candidate.json')
    component=read('actual_C_native_norm32768_component_verified_v1.json')
    assert component['actual_CUDA'] is True and component['all3ranks_passed'] is True
    assert component['fullmodel32768_backward_qualified'] is False and component['optimizer_steps']==0
    root['actual_C_native_norm_component_verified']=link(REPORTS/'actual_C_native_norm32768_component_verified_v1.json')
    root['actual_C_native_norm_component_GPU_result_pending']=False
    manifest['resource_request'].update(cpu_threads=32,host_ram_peak_gib_estimate=160,host_ram_reserve_gib=40)
    root.update(CPU_candidate=link(packets[2]),created_units_leases_or_registry=False,status='CPU4_and_eagernormCPU2_independentCPU4_pass_actualall6BW20_pending',
        new_source_delta=delta,eager_norm_independent_review=link(review),
        required_result='All6actualwhole32768passfinite/nonzeroqB/vBgrads,initialA0,frozenbasegrad0/sentinelsunchanged/native410/eager421/False/nooptimizer; rawcache/normreadouts; sourcebindrawmanifest/results beforeupdate25.')
    for key in ('parent_focused_verification_v1_template','parent_custom_backward_review_admission_v1_template'):
        root[key]['eager_norm_independent_review']=link(review)
        root[key]['eager_norm_CPU_candidate']=link(helper)
        root[key]['eager_norm_previous_local_VJP_CPU_verified']=True
    root['parent_focused_verification_v1_template']['review_reuse_scope']='Unchanged attention8/ownership/capacity12 setup/nativebaseVJP only; eagernormFW has newsource+CPUreview, actualall6BW20 pending.'
    refresh_links(root);bw_template=publish('qat_bf16_context32k_backward_v20_root_template_v1.json',root)
    broad_pins[str(bw_template.relative_to(ROOT))]=sha(bw_template)
    update_root=rebound(read('k6_matched_cast22_root_binding_template_v1.json'))
    update_root.update(actual_runtime_contract=runtime,exact_source_sha256=dict(common_pins),
        ancillary_root_source_sha256=dict(broad_pins),update_source_record=link(packets[0]),restore_CPU_packet=link(packets[1]),
        proposed_ports_not_reserved={'update':29768,'restore':29769},optimizer_admission=False,
        status='conditional_eagernorm25_CPU_pass_numericalfail_preserved_actualBW20_pending',
        source_record_registry_review_equality_required=True)
    for key,p in (('update_command_argv',29768),('restore_command_argv',29769)):update_root[key]=port(update_root[key],p)
    for admission in update_root['admission_registry_template']['admissions'].values():
        admission['runtime_contract']=runtime;admission['source_sha256']=dict(common_pins)
    update_root['execution_review_template'].update(runtime_contract=runtime,source_sha256=dict(common_pins),
        new_norm_source_CPU_candidate=link(helper),eager_norm_independent_review=link(review),
        new_norm_qualification='Actualfactory25fixednumericalgate .02mean/.10max and all6BW20 required; currenttwo-case maxgatefails',
        status='pending_actual_prerequisites_androot_exact_invocation_binding')
    refresh_links(update_root);update_template=publish('k6_matched_cast25_root_binding_template_v1.json',update_root)
    broad_pins[str(update_template.relative_to(ROOT))]=sha(update_template)
    # Learner source-record/registry/execution-review dictionaries must be equal;
    # ancillary capacity/packet hashes stay outside this immutable execution set.
    assert read(packets[0].name)['source_sha256']==update_root['exact_source_sha256']
    for admission in update_root['admission_registry_template']['admissions'].values():assert admission['source_sha256']==common_pins
    assert update_root['execution_review_template']['source_sha256']==common_pins
    for relative,digest in broad_pins.items():assert sha(ROOT/relative)==digest,relative
    handoff=publish('k6_matched_cast25_conditional_CPU_handoff_v1.json',{
        'kind':'k6_matched_cast25_conditional_CPU_handoff_v1','status':'update_restoreCPU5_BWCPU4_normauthorCPU2_independentCPU4_pass_no_optimizer',
        'source_packets':{p.name:link(p) for p in [runtime_path,helper,review,*packets,bw_template,update_template]},
        'source_sha256':broad_pins,'source_count':len(broad_pins),'optimizer_admission':False,'root_authorized':False,
        'new_eager_norm_forward':True,'packed_GPU_cache_release_before_cat_and_VJP':True,'previous_norm_local_VJP_retained':True,
        'actual_all6_fullmodel32768_backward_pending':True,'actual_numerical_gate_pending':True,'postupdate25_preparation_pending':True,
        'learner_source_record_registry_review_exact_pins':len(common_pins),'source_record_registry_review_equality_verified_CPU':True})
    print(json.dumps({'handoff':link(handoff),'BW20_template':link(bw_template),'BW20_candidate':link(packets[2]),'runtime':link(runtime_path),'update_root':link(update_template)},sort_keys=True))


if __name__=='__main__':main()
