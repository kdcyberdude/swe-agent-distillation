"""Root-only typed engineering26 dispatch. Default dry run creates nothing."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import sys
import time
R=Path(__file__).resolve().parents[2];G=R/'grpo_workstation_lab'
sys.path.insert(0,str(G/'orchestration'))
import launch_context32k13_parent_v1 as c
p,lease=c.p,c.lease
PACKET=G/'reports/qatrecomputed_engineering_update_v27_CPU_candidate.json'
PACKET_SHA='f785169352055750ba14737586863f568855a499b431d28abdeffb00ab922397'
TEMPLATE=G/'reports/genuine_K6_engineering27_serializer_retry_root_binding_template_v1.json'
TEMPLATE_SHA='78a6ec20935c882d2da31cceafb2db68d4c5f1024259b2ede5450d96657460ce'
HANDOFF=G/'reports/genuine_K6_engineering26_conditional_CPU_handoff_v1.json'
HANDOFF_SHA='8c9f2ebc901ca8ba8d588a4abec32db11a1f5ae5657083d2e96d8a2e07ab0e7c'
O=G/'experiments/K6ENGINEERINGUPDATE26B'
REGISTRY=G/'orchestration/genuine_K6_engineering_admissions_v27.json'
BACKWARD_OUT=G/'experiments/BF16CONTEXT32KBACKWARD20'


def link(path):return {'path':str(path),'sha256':p.sha(path)}


def backward_gate(path,sha,source):
    cert=c.checked(path,sha)
    c.require(cert.get('kind')=='genuine_K6_engineering_backward32k_prerequisite_v26'
        and cert.get('status')=='pass' and cert.get('actual_full_model_backward') is True
        and cert.get('combined_tokens')==32768 and cert.get('ranks')==list(range(6))
        and cert.get('optimizer_steps')==0 and cert.get('policy_factory')=='qat_bf16_recomputed_policy_v25',
        'Matching actual factory25 capacity certificate required')
    raw=cert['raw_verified_readout'];raw_path=Path(raw['path']).resolve()
    c.require(raw_path.is_relative_to(R),'Actual raw readout must be local')
    report=c.checked(raw_path,raw['sha256'])
    pins=c.source_links(report)
    paths=[BACKWARD_OUT/'manifest.json',*(BACKWARD_OUT/f'rank_{r}_result.json' for r in range(6))]
    for file in paths:c.require(pins.get(str(file.relative_to(R)))==p.sha(file),'BW20 actual raw pin missing')
    manifest=c.load(paths[0]);c.verify_pins(manifest['source_sha256'])
    c.require(manifest.get('factory')=='qat_bf16_recomputed_policy_v25'
        and manifest.get('prompt_tokens')==16384 and manifest.get('action_tokens')==16384
        and manifest.get('optimizer_steps')==0,'Actual BW20 context/backend differs')
    for relative,digest in manifest['source_sha256'].items():
        if relative in source:c.require(source[relative]==digest,'Capacity/update common source differs: '+relative)
    for rank,file in enumerate(paths[1:]):
        row=c.load(file);gradient=row['gradients']
        c.require(row.get('rank')==rank and row.get('status')=='synthetic_capacity_backward_pass'
            and row.get('source_sha256')==manifest['source_sha256']
            and row.get('sequence_tokens')==32768 and row.get('prompt_tokens')==16384
            and row.get('action_tokens')==16384 and row.get('optimizer_steps')==0
            and row.get('capacity_factory')=='qat_bf16_recomputed_policy_v25'
            and row.get('eager_norm_count')==421 and row.get('native_base_projection_count')==410
            and row.get('norm_GPU_cache_release_before_cat_and_VJP') is True
            and row.get('bf16_reduced_precision_reduction') is False
            and row.get('frozen_base_sentinels_unchanged') is True
            and gradient['frozen_base_parameters_with_grad']==0 and gradient['nonfinite_adapter_gradients']==0
            and gradient['lora_A_grad_norm']==0
            and all(math.isfinite(gradient[key]) and gradient[key]>0 for key in ('q_lora_B_grad_norm','v_lora_B_grad_norm'))
            and math.isfinite(row['loss']),'Actual BW20 rank/context/gradient/base gate failed')
    extras={str(file.relative_to(R)):p.sha(file) for file in paths}
    extras.update({str(Path(path).relative_to(R)):sha,str(raw_path.relative_to(R)):raw['sha256']})
    return cert,extras


def independent_review(path,sha,packet):
    report=c.checked(path,sha)
    c.require(report.get('kind')=='genuine_K6_engineering_update_v26_independent_CPU_source_review_v1'
        and report.get('status')=='pass' and report.get('source_sha256')==c.load(G/'reports/qatrecomputed_engineering_update_v26_CPU_candidate.json')['source_sha256']
        and report.get('runtime_contract')==packet['runtime_contract']
        and report.get('canonical_matched_policy_qualified') is False,
        'Independent engineering admission/audit/restore source/runtime review required')
    delta=c.checked(Path(packet['focused_serializer_delta']['path']),packet['focused_serializer_delta']['sha256'])
    c.require(delta.get('status')=='pass' and delta.get('actual_new_audit_write_executed') is True and delta.get('training_state_rank_alpha_base_injection_preserved') is True and delta.get('same_runtime_contract')==packet['runtime_contract'], 'Focused actual serializer regression check required')
    return report


def build(args):
    packet=c.checked(PACKET,PACKET_SHA);template=c.checked(TEMPLATE,TEMPLATE_SHA);c.checked(HANDOFF,HANDOFF_SHA)
    c.require(packet['CPU_tests_passed']==2 and packet['serializer_only_delta_verified'] is True and packet['CUDA_initialized'] is False
        and packet['runtime_contract']==template['actual_runtime_contract']
        and packet['source_sha256']==template['exact_source_sha256']
        and packet['runtime_contract']['mode']=='engineering_diagnostic_only'
        and packet['runtime_contract']['canonical_matched_policy_qualified'] is False,
        'Exact immutable engineering26 CPU/source/runtime closure required')
    c.verify_pins(packet['source_sha256'])
    worker=['/usr/bin/python3',str(Path(__file__).resolve()),'--release-worker',str(O),'--',*template['update_command_argv']]
    command=[*template['launch_command_prefix'],*template['launch_env_required'],*worker]
    extras={str(file.relative_to(R)):p.sha(file) for file in (PACKET,TEMPLATE,HANDOFF,Path(__file__),Path(c.__file__),
        G/'orchestration/qatservicev90_eval_parent_support_v1.py',G/'orchestration/lease_run_parallel_v1.py')}
    if args.execute:
        c.require(all((args.backward_certificate,args.backward_certificate_sha256,args.engineering_review,args.engineering_review_sha256)),
            'Execute requires exact backward certificate and independent engineering review links')
        args.backward_certificate=args.backward_certificate.resolve();args.engineering_review=args.engineering_review.resolve()
        c.require(args.backward_certificate.is_relative_to(R) and args.engineering_review.is_relative_to(R),'Root linked evidence must be local')
        _,capacity=backward_gate(args.backward_certificate,args.backward_certificate_sha256,packet['source_sha256'])
        independent_review(args.engineering_review,args.engineering_review_sha256,packet)
        extras.update(capacity);extras[str(args.engineering_review.relative_to(R))]=args.engineering_review_sha256
    manifest={'schema_version':1,'kind':'genuine_K6_engineering_update_parent_manifest_v26','id':O.name,
        'unit':'grpo-lab-k6engineeringupdate26b.service','command':command,
        'source_sha256':{**packet['source_sha256'],**extras},'resource_request':template['update_resource_request'],
        'runtime_contract':packet['runtime_contract'],'mode':'engineering_diagnostic_only',
        'canonical_matched_policy_qualified':False,'finite_initial_mismatch_recorded_and_accepted':True,
        'all44754_real_actions_audited_before_optimizer':True,'optimizer_steps_authorized':1}
    return manifest,packet,template,worker


def release_worker(artifact,command):
    c.require(artifact==O and command,'Exact root engineering worker required')
    path=artifact/'parent_worker_release_v1.json';deadline=time.monotonic()+30
    while not path.exists() and time.monotonic()<deadline:time.sleep(.05)
    row=c.load(path);owner=c.load(artifact/'parent_owned_v1.json')
    c.require(row.get('root_authorized_once') is True and row['invocation_id']==os.environ.get('INVOCATION_ID')
        and owner['invocation_id']==row['invocation_id'] and owner['main_pid']==os.getpid()
        and owner['main_start_ticks']==p.Ops().start_ticks(os.getpid())
        and row['owner_sha256']==p.sha(artifact/'parent_owned_v1.json')
        and row['registry_sha256']==p.sha(REGISTRY) and row['manifest_sha256']==p.sha(artifact/'manifest.json'),
        'Exact original-owner engineering worker release differs')
    manifest=c.load(artifact/'manifest.json')
    c.require(command==manifest['command'][manifest['command'].index('--')+1:],'Released learner command differs')
    os.execvpe(command[0],command,os.environ.copy())


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true')
    parser.add_argument('--backward-certificate',type=Path);parser.add_argument('--backward-certificate-sha256')
    parser.add_argument('--engineering-review',type=Path);parser.add_argument('--engineering-review-sha256')
    parser.add_argument('--release-worker',type=Path);parser.add_argument('command',nargs=argparse.REMAINDER)
    args=parser.parse_args()
    if args.release_worker:
        release_worker(args.release_worker,args.command[1:] if args.command[:1]==['--'] else args.command);return
    manifest,packet,template,worker=build(args)
    if not args.execute:
        print(json.dumps({'status':'CPU_typed_engineering_dispatch_dry_only','launch_admitted':False,
            'id':O.name,'source_count':len(packet['source_sha256']),'canonical_matched_policy_qualified':False,
            'pending':['actualBW20certificate','independentengineeringreview','rootliveowner/resources/registry']}));return
    c.require(not REGISTRY.exists(),'Create-only engineering registry already exists')
    resources=c.live_preflight(manifest,O)
    O.mkdir(mode=0o700);p.create(O/'manifest.json',manifest);mh=p.sha(O/'manifest.json')
    p.create(O/'parent_current_resources_v1.json',{**resources,'resource_request':manifest['resource_request'],'no_swap':True})
    p.create(O/'parent_engineering_decision_v26.json',template['engineering_decision_template'])
    links={'tiled_cuda':link(args.backward_certificate),'backward32k':link(args.backward_certificate),
        'resources':link(O/'parent_current_resources_v1.json'),
        'engineering_decision':link(O/'parent_engineering_decision_v26.json'),
        'genuine_behavior_provenance':packet['prepared_provenance']}
    review=copy.deepcopy(template['execution_review_template'])
    review.update(status='pass',prerequisite_sha256={k:v['sha256'] for k,v in links.items()},
        author='/root',independent_CPU_source_review=link(args.engineering_review),
        review_scope='Root reuses unchanged26 independent source/runtime review plus focused27 actual inherited JSON serializer/progress check, bound to immutable actualBW20, originalbehavior and currentowner/resources. Canonical parity remains unqualified; no independent GPU or numerical pass is invented.')
    p.create(O/'parent_typed_engineering_execution_review_v26.json',review)
    p.create(O/'parent_admission_v1.json',{'root_authorized_once':True,'manifest_sha256':mh,
        'mode':'engineering_diagnostic_only','canonical_matched_policy_qualified':False,
        'finite_initial_mismatch_recorded_and_accepted':True,'actual_factory25_backward32768_passed':True})
    output=str(O/'updated')
    def bind(owner):
        record=copy.deepcopy(template['admission_registry_template']['admissions'][output])
        record.update(status='approved',invocation_id=owner['invocation_id'],launcher_manifest_path=str(O/'manifest.json'),
            launcher_manifest_sha256=mh,prerequisites=links,
            independent_review=link(O/'parent_typed_engineering_execution_review_v26.json'))
        p.create(REGISTRY,{'kind':'genuine_K6_engineering_admissions_v26','admissions':{output:record}})
    tail=template['update_command_argv'];allowed=[worker,tail,[str(R/'benchmarks/.venv/bin/python'),*tail]]
    owner=c.launch_owned(manifest,O,bind,allowed)
    try:p.create(O/'parent_worker_release_v1.json',{'root_authorized_once':True,'invocation_id':owner['invocation_id'],
        'owner_sha256':p.sha(O/'parent_owned_v1.json'),'registry_sha256':p.sha(REGISTRY),'manifest_sha256':mh})
    except BaseException:c.cleanup(owner,O);raise
    print(json.dumps({'launched_once':True,'original_owner':owner,'engineering_only':True,
        'canonical_matched_policy_qualified':False,'one_step_after_complete_finite_audit':True}),flush=True)

if __name__=='__main__':main()
