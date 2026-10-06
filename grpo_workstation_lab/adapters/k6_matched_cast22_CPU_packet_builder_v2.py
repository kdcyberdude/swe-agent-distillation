"""Finish cache22 templates from sealed CPU packets; preserve V1 assembly failure."""
import json
from pathlib import Path
import k6_matched_cast22_CPU_packet_builder_v1 as prior

ROOT, LAB, REPORTS = prior.ROOT, prior.LAB, prior.REPORTS
sha, link, publish, read = prior.sha, prior.link, prior.publish, prior.read
rebound, refresh_links = prior.rebound, prior.refresh_links


def port(command, value):
    command = list(command)
    if '--master-port' in command: command[command.index('--master-port')+1] = str(value)
    else:
        indices = [i for i,item in enumerate(command) if item.startswith('--master-port=')]
        assert len(indices)==1
        command[indices[0]] = '--master-port='+str(value)
    return command


def main():
    helper=REPORTS/'qat_actor_native_marlin_linear_v4_CPU_candidate.json'
    runtime_path=REPORTS/'k6_matched_cast22_actual_runtime_contract_CPU_v1.json';runtime=read(runtime_path.name)
    packets=[REPORTS/name for name in ('qat_recomputed_serial_update_v22_CPU_candidate.json',
        'k6_restore_only_v22_CPU_candidate.json','qat_bf16_context32k_backward_v18_CPU_candidate.json')]
    pins=dict(read(packets[2].name)['source_sha256'])
    for path in [helper,runtime_path,*packets,Path(__file__)]: pins[str(path.relative_to(ROOT))]=sha(path)
    root=rebound(read('qat_bf16_context32k_backward_v15_root_template_v1.json'))
    manifest=root['manifest_template'];resource=read(packets[2].name)['resource_request_template']
    manifest.update(source_sha256=dict(pins),resource_request=resource,training_runtime_contract=runtime,
        update_runtime_contract_path=str(runtime_path),
        admission='Root-authorized synthetic32768 backward diagnostic only; numerical failure preserved, zero optimizer. Cache source/CPU plus component6 evidence; originalowner/review/resource gates mandatory.',
        repairs='Native19 unchangedFW/VJP; evict one-layer CPU cache. No geometry/norm/operator math change.',
        scope='Actual32768 combined fullpolicy; P16384/A16384/world6. No optimizer or numerical gate override.',
        serving_parity_qualified=False,GRPO_update_qualified=False)
    manifest['command']=port(manifest['command'],29756)
    manifest['original_owner_scope']='Exact originalowner/all6/noSwap32CPU200GiB3600+90 caps beforeCUDA; no numerical admission.'
    root.update(CPU_candidate=link(packets[2]),created_units_leases_or_registry=False,
        status='CPU4_and_cacheCPU3_pass_root_synthetic32768_admission_pending')
    refresh_links(root)
    bw_template=publish('qat_bf16_context32k_backward_v18_root_template_v1.json',root)
    pins[str(bw_template.relative_to(ROOT))]=sha(bw_template)
    update_root=rebound(read('k6_matched_cast19_root_binding_template_v1.json'))
    update_root.update(actual_runtime_contract=runtime,exact_source_sha256=dict(pins),
        update_source_record=link(packets[0]),restore_CPU_packet=link(packets[1]),
        proposed_ports_not_reserved={'update':29757,'restore':29758},optimizer_admission=False,
        status='conditional_cache22_CPU_pass_native19_numerical_failure_preserved')
    for key,p in (('update_command_argv',29757),('restore_command_argv',29758)):
        update_root[key]=port(update_root[key],p)
    for admission in update_root['admission_registry_template']['admissions'].values():
        admission['runtime_contract']=runtime;admission['source_sha256']=dict(pins)
    update_root['execution_review_template']['runtime_contract']=runtime
    update_root['execution_review_template']['source_sha256']=dict(pins)
    refresh_links(update_root)
    update_template=publish('k6_matched_cast22_root_binding_template_v1.json',update_root)
    pins[str(update_template.relative_to(ROOT))]=sha(update_template)
    for relative,expected in pins.items(): assert sha(ROOT/relative)==expected,relative
    handoff=publish('k6_matched_cast22_conditional_CPU_handoff_v1.json',{
        'kind':'k6_matched_cast22_conditional_CPU_handoff_v1','status':'cacheCPU3_update_restoreCPU5_BWCPU4_pass_no_optimizer_admission',
        'source_packets':{p.name:link(p) for p in [runtime_path,helper,*packets,bw_template,update_template]},
        'source_sha256':pins,'source_count':len(pins),'optimizer_admission':False,'root_authorized':False,
        'native19_numerical_failure_preserved':link(REPORTS/'actual_matched_cast_native_marlin_two_case_world3_5090_v1_verified_readout_v1.json'),
        'cache_delta_only':True,'actual32768_backward_pending':True,'postupdate22_preparation_pending':True,
        'V1_partial_assembly_failure_preserved':'--master-port=VALUE shape versus split flag; existing CPU packets remained valid. V2 only finishes templates and handoff.'})
    print(json.dumps({'handoff':link(handoff),'BW18_template':link(bw_template),'BW18_candidate':link(packets[2]),'helper':link(helper)},sort_keys=True))


if __name__=='__main__':main()
