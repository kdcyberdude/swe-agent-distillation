"""Root-only zero-step engineering26 restore; default dry creates nothing."""
import argparse
import copy
import json
from pathlib import Path
import sys
import subprocess
R=Path(__file__).resolve().parents[2];G=R/'grpo_workstation_lab'
sys.path.insert(0,str(G/'orchestration'))
import launch_genuine_K6_minibatch28_parent_v1 as update
c,p=update.c,update.p
O=G/'experiments/K6MINIBATCHENGINEERINGRESTOREONLY28'
UPDATED=update.O/'updated'
RESTORE_PACKET=G/'reports/k6_minibatch_engineering_restore_only_v28_CPU_candidate.json'
RESTORE_PACKET_SHA='301d845b16f7bf97a731c9c67320af987c030944e8b73f0b5e97c798170ddcaa'


RESTORE_TEMPLATE=G/'reports/genuine_K6_minibatch28_restore_root_binding_template_v1.json'
RESTORE_TEMPLATE_SHA='dc726854e399d98e3d77dacd110cc5ddf047d9de5fed343c0db6ccf3ed5642db'


def build(require_actual=False):
    packet=c.checked(update.PACKET,update.PACKET_SHA);template=c.checked(RESTORE_TEMPLATE,RESTORE_TEMPLATE_SHA)
    restore_packet=c.checked(RESTORE_PACKET,RESTORE_PACKET_SHA)
    c.require(restore_packet['runtime_contract']==packet['runtime_contract']
        and restore_packet['source_sha256']==packet['source_sha256']
        and restore_packet['optimizer_steps']==0 and restore_packet['canonical_matched_policy_qualified'] is False,
        'Exact engineering26 zero-step restore CPU scope required')
    c.verify_pins(packet['source_sha256'])
    c.verify_pins(restore_packet['restore_source_additions_sha256'])
    manifest=copy.deepcopy(template['restore_manifest_template'])
    manifest['command']=[*template['launch_command_prefix'],*template['launch_env_required'],*template['restore_command_argv']]
    extras={str(path.relative_to(R)):p.sha(path) for path in (update.PACKET,RESTORE_PACKET,RESTORE_TEMPLATE,update.TEMPLATE,
        update.HANDOFF,Path(__file__),Path(update.__file__),Path(c.__file__),
        G/'orchestration/qatservicev90_eval_parent_support_v1.py',G/'orchestration/lease_run_parallel_v1.py')}
    if require_actual:
        c.require(UPDATED.is_dir() and not (update.O/'updated.partial').exists(),'Exactly one published engineering update required')
        registry=c.load(update.REGISTRY);record=registry['admissions'][str(UPDATED)]
        c.require(registry.get('kind')=='genuine_K6_minibatch_engineering_admissions_v28'
            and record['source_sha256']==packet['source_sha256'] and record['runtime_contract']==packet['runtime_contract'],
            'Original typed engineering update provenance differs')
        paths=[UPDATED/name for name in ('training_state.json','adapter_model.safetensors','adapter_config.json','adapter_manifest.json')]
        paths += [UPDATED/f'{name}-rank{rank}.{suffix}' for rank in range(6)
            for name,suffix in (('update','json'),('optimizer','pt'),('rng','pt'))]
        paths += [update.O/'initial_behavior_audit'/f'audit-rank{rank}.json' for rank in range(6)]
        paths += [update.O/name for name in ('manifest.json','parent_owned_v1.json','parent_admission_v1.json',
            'parent_worker_release_v1.json','parent_minibatch_engineering_decision_v28.json',
            'parent_typed_minibatch_engineering_execution_review_v28.json','parent_current_resources_v1.json')]
        paths.append(update.REGISTRY)
        for link in record['prerequisites'].values():
            path=Path(link['path']);c.require(p.sha(path)==link['sha256'],'Original engineering prerequisite changed');paths.append(path)
        review=c.load(update.O/'parent_typed_minibatch_engineering_execution_review_v28.json')['independent_CPU_source_review']
        c.require(p.sha(Path(review['path']))==review['sha256'],'Independent engineering review changed');paths.append(Path(review['path']))
        for path in paths:
            c.require(path.is_file(),'Required published update/audit/state artifact absent: '+str(path))
            extras[str(path.relative_to(R))]=p.sha(path)
    manifest['source_sha256'].update(restore_packet['restore_source_additions_sha256'])
    manifest['source_sha256'].update(extras)
    manifest['mode']='engineering_diagnostic_only';manifest['canonical_matched_policy_qualified']=False
    return manifest


def validate_manifest_without_writing(manifest):
    # System Python retains pidfd support. Run only the CPU preflight in the
    # existing framework environment, with a read-only manifest path fixture.
    code = """import json,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import k6_minibatch_engineering_restore_only_v28 as restore
manifest=json.load(sys.stdin);expected=Path(sys.argv[2]);original=restore.controls.read_json
restore.controls.read_json=lambda path:manifest if Path(path).resolve()==expected else original(path)
restore.preflight(expected)
import torch
assert not torch.cuda.is_initialized()
print(json.dumps({'status':'actual_published_engineering_restore_CPU_preflight_pass','CUDA_initialized':False}))
"""
    result=subprocess.run([str(R/'benchmarks/.venv/bin/python'),'-c',code,str(G/'adapters'),str(O/'manifest.json')],
        input=json.dumps(manifest),capture_output=True,text=True,timeout=180,
        env={**update.os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
    c.require(result.returncode==0,'Actual engineering restore CPU preflight failed: '+result.stderr)
    return {'returncode':result.returncode,'stdout':result.stdout,'stderr':result.stderr}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true')
    args=parser.parse_args();manifest=build(require_actual=args.execute)
    if not args.execute:
        print(json.dumps({'status':'CPU_engineering_restore_dispatch_dry_only','launch_admitted':False,
            'id':O.name,'published_update_pending':str(UPDATED),'optimizer_steps':0,
            'canonical_matched_policy_qualified':False}));return
    cpu_proof=validate_manifest_without_writing(manifest)
    resources=c.live_preflight(manifest,O)
    O.mkdir(mode=0o700);p.create(O/'parent_actual_published_restore_CPU_preflight_v1.json',cpu_proof)
    p.create(O/'manifest.json',manifest);mh=p.sha(O/'manifest.json')
    p.create(O/'parent_admission_v1.json',{'root_authorized_once':True,'manifest_sha256':mh,
        'mode':'engineering_diagnostic_only','canonical_matched_policy_qualified':False,
        'root_zero_step_restore_only':True,**resources})
    owner=c.launch_owned(manifest,O,lambda owner:None)
    print(json.dumps({'launched_once':True,'original_owner':owner,'optimizer_steps':0,
        'canonical_matched_policy_qualified':False,'fullfirstsegment_exact_resume_required':True}),flush=True)

if __name__=='__main__':main()
