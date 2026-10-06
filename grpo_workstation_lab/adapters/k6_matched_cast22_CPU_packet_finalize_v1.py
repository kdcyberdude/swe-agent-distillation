"""Finalize only unadmitted new22/18 report metadata and topological source links."""
from datetime import datetime, timezone
import json
from pathlib import Path
import k6_matched_cast22_CPU_packet_builder_v2 as controls

ROOT, LAB, REPORTS = controls.ROOT, controls.LAB, controls.REPORTS
sha, link = controls.sha, controls.link
NOW = datetime.now(timezone.utc).isoformat()
DELTA = ('Native19 forward/inputVJP AST unchanged. New cache22 evicts preceding-layer CPU packed/scales '
    'before next-layer staging; CPU/GPU bound306561024B each. No norm/operator or Mgeometry change.')


def load(name): return json.loads((REPORTS/name).read_text())
def write(name, value):
    (REPORTS/name).write_text(json.dumps(value, sort_keys=True, indent=2)+'\n')
def update_pins(pins):
    for relative in list(pins):
        if relative.startswith('grpo_workstation_lab/reports/') and ('cast22' in relative or 'v22_' in relative or 'backward_v18_' in relative or 'linear_v4_' in relative):
            pins[relative] = sha(ROOT/relative)
    for path in (Path(__file__), REPORTS/'actual_actor93_one_layer_CPU_GPU_cache32768_component_verified_v1.json',
        REPORTS/'k6_matched_cast22_focused_CPU_source_reuse_v1.json'):
        pins[str(path.relative_to(ROOT))] = sha(path)
    for relative, digest in pins.items(): assert sha(ROOT/relative)==digest,relative


def main():
    controls.prior.publish('k6_matched_cast22_focused_CPU_source_reuse_v1.json', {
        'kind':'k6_matched_cast22_focused_CPU_source_reuse_v1','created_at_utc':NOW,
        'status':'actual_new_CPU3_cache_CPU5_update_restore_CPU4_capacity_pass', 'source_delta':DELTA,
        'actual_new_tests':{'helper_cache_meta_AST':3,'update_restore_bindings':5,'capacity_bindings':4},
        'CUDA_initialized':False,'actual_checkpoint_weights_loaded':False,
        'new_CPU_test_stdout_stderr': [link(REPORTS/(prefix+'_CPU.'+suffix)) for prefix in
            ('qat_actor_native_marlin_linear_v4','k6_matched_cast22_bindings','qat_bf16_context32k_backward_v18')
            for suffix in ('stdout','stderr')],
        'prior_review_reuse_scope':'Unchanged native forward/inputVJP, parallel objective/all-action audit/export/restore and attention8 math. Cache lifecycle source checked by new CPU tests plus actual component6; no old fullmodel capacity proof admits new22.',
        'actual_component6':link(REPORTS/'actual_actor93_one_layer_CPU_GPU_cache32768_component_verified_v1.json'),
        'optimizer_admission':False,'actual_fullmodel32768_backward_qualified':False})
    for name in ('qat_actor_native_marlin_linear_v4_CPU_candidate.json','qat_recomputed_serial_update_v22_CPU_candidate.json',
        'k6_restore_only_v22_CPU_candidate.json','qat_bf16_context32k_backward_v18_CPU_candidate.json'):
        value=load(name);value['created_at_utc']=NOW;value['source_delta']=DELTA;value['new_source_delta']=DELTA
        value['CPU_proof_scope']='New tests actually executed on current source. Source-equal previous math reviews reused explicitly; no GPU fullmodel claim from CPU tests.'
        value['actual_component6']=link(REPORTS/'actual_actor93_one_layer_CPU_GPU_cache32768_component_verified_v1.json')
        if 'backward_proof_scope' in value:
            value['backward_proof_scope']='Old factory9 full32768 proof covers unchanged attention/chunk/storage. Actual native19 BW15 failed host memory; cache22 component6 passes but entire all6fullmodel BW18 remains required.'
        if 'review_scope_reused' in value: value['review_scope_reused']='Unchanged native19 arithmetic, objective/parallel schedule/audit/export/restore and attention8 reviews only; new cache lifecycle CPU3 + actual component6. Numerical gates unchanged.'
        if 'pending_execution' in value:
            pending=value['pending_execution'];pending['proposed_root_port_requires_live_free_check_and_lease']=29757
            command=pending['command_argv'];pending['command_argv']=controls.port(command,29757)
        if 'actual_new_norm_fullmodel32768_backward_verified' in value:
            value.pop('actual_new_norm_fullmodel32768_backward_verified');value['actual_cache22_fullmodel32768_backward_verified']=False
        if 'source_sha256' in value:
            update_pins(value['source_sha256']);value['source_count']=len(value['source_sha256'])
        controls.refresh_links(value);write(name,value)
    for name in ('qat_bf16_context32k_backward_v18_root_template_v1.json','k6_matched_cast22_root_binding_template_v1.json',
        'k6_matched_cast22_conditional_CPU_handoff_v1.json'):
        value=load(name);value['created_at_utc']=NOW
        def visit(item):
            if isinstance(item,dict):
                for k,v in item.items():
                    if k in ('source_sha256','exact_source_sha256'):update_pins(v)
                    elif k not in ('runtime_contract','training_runtime_contract','actual_runtime_contract'):visit(v)
            elif isinstance(item,list):
                for v in item:visit(v)
        visit(value);controls.refresh_links(value)
        if 'source_sha256' in value:value['source_count']=len(value['source_sha256'])
        write(name,value)
    names=('qat_actor_native_marlin_linear_v4_CPU_candidate.json','k6_matched_cast22_actual_runtime_contract_CPU_v1.json',
        'qat_recomputed_serial_update_v22_CPU_candidate.json','k6_restore_only_v22_CPU_candidate.json',
        'qat_bf16_context32k_backward_v18_CPU_candidate.json','qat_bf16_context32k_backward_v18_root_template_v1.json',
        'k6_matched_cast22_root_binding_template_v1.json','k6_matched_cast22_conditional_CPU_handoff_v1.json')
    print(json.dumps({name:link(REPORTS/name) for name in names},sort_keys=True))


if __name__=='__main__':main()
