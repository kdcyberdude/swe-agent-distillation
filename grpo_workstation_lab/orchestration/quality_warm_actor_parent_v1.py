"""Root-only fresh warmactor neutral sync then four fixed900s engineering pilots."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

R=Path(__file__).resolve().parents[2];G=R/'grpo_workstation_lab'
sys.path[:0]=[str(G/'orchestration'),str(G/'adapters')]
import launch_long32k_summary_actor_parent_v1 as actors
import launch_postupdate27_parallel_parent_v1 as old

PACKET=G/'reports/quality_warm_actor_v1_CPU_candidate.json'
ACTOR_PACKET_SHA='b854de3335c3db70fda653ef33f2ce359a29aa241a9507d775b7432e1c7772cd'
SYNC=G/'experiments/QUALITYWARMACTORSYNC1';QUALITY=G/'experiments/QUALITYWARMACTORPILOT1'
MODEL=actors.actor.controls.MODEL;ALIAS=actors.actor.controls.ALIAS
EXPORT_SHA='fbe4a3c31644e3c1b6cf340b232b2637a6d09a43d03efc3efc51c6ba561ab83c'
NEW=('adapters/quality_warm_sync_v1.py','adapters/quality_warm_capture_v1.py',
    'adapters/quality_warm_episode_queue_v1.py','orchestration/quality_warm_actor_parent_v1.py',
    'tests/quality_warm_actor_v1.py')
load,require,p=old.load,old.require,old.p


def duration_seconds(raw):
    units={'us':1e-6,'ms':.001,'s':1,'min':60,'h':3600,'d':86400,'w':604800}
    pieces=re.findall(r'(\d+(?:\.\d+)?)(us|ms|min|s|h|d|w)',raw)
    require(pieces and ''.join(x+y for x,y in pieces)==raw.replace(' ',''),'Finite explicit RuntimeMax required')
    value=sum(float(number)*units[unit] for number,unit in pieces)
    require(math.isfinite(value) and value>0,'Finite positive RuntimeMax required');return value


def runtime_remaining(owner):
    text=subprocess.check_output(['systemctl','--user','show',owner['unit'],'-p','ActiveState','-p','MainPID',
        '-p','InvocationID','-p','ControlGroup','-p','RuntimeMaxUSec','-p','ActiveEnterTimestampMonotonic'],text=True,timeout=8)
    props=dict(line.split('=',1) for line in text.splitlines() if '=' in line)
    require(props['ActiveState']=='active' and int(props['MainPID'])==owner['main_pid']
        and props['InvocationID']==owner['invocation_id'] and props['ControlGroup']==owner['control_group'],
        'Original warmactor changed during remaining-runtime check')
    maximum=duration_seconds(props['RuntimeMaxUSec']);elapsed=time.monotonic()-int(props['ActiveEnterTimestampMonotonic'])/1e6
    require(elapsed>=0,'Warmactor active-enter monotonic time differs')
    return {'original_owner':owner,'actual_properties':props,'original_manifest_timeout_seconds':7200,
        'actual_runtime_max_seconds':maximum,'elapsed_seconds':elapsed,'remaining_seconds':maximum-elapsed,
        'required_remaining_seconds':4080,'runtime_property_changed_by_controller':False}


def commands(entries):
    rows=[]
    for _,candidate,_ in entries:
        for original in candidate['validation']['commands']:
            row=copy.deepcopy(original);ordinal=len(rows);argv=row['argv']
            argv[1]=str(G/'adapters/quality_warm_capture_v1.py')
            argv[argv.index('--base-url')+1]='http://127.0.0.1:8028/v1'
            argv[argv.index('--server-config')+1]=str(actors.actor.ARTIFACT/'server_config.json')
            argv[argv.index('--output-dir')+1]=str(QUALITY/row['instance_id']/row['arm']/f'attempt_{ordinal:02d}_seed_{row["seed"]}')
            row['argv']=[EXPORT_SHA if v=='__ACTUAL_EXPORTED_ADAPTER_TENSOR_SHA256__' else v for v in argv]
            row['required_environment']['GRPO_LAB_K6_EXPECTED_BASE_URL']='http://127.0.0.1:8028/v1'
            rows.append(row)
    return rows


def build(stage):
    actor_packet=old.parent.checked(actors.PACKET,ACTOR_PACKET_SHA);entries,oldpins=old.sources_and_entries()
    pins={**oldpins,**actor_packet['source_sha256'],str(actors.PACKET.relative_to(R)):ACTOR_PACKET_SHA}
    for relative in NEW:pins['grpo_workstation_lab/'+relative]=p.sha(G/relative)
    for relative in ('adapters/live_sampler_binding_v2.py','adapters/postupdate27_pair_entry_v1.py'):
        pins['grpo_workstation_lab/'+relative]=p.sha(G/relative)
    contract=load(G/'configs/evaluation_contract_v2.json');validation={x['instance_id']:x['task_number']
        for cluster in contract['partitions']['validation'] for x in cluster['tasks']}
    require(validation.get('rich_3471')==1 and validation.get('fastapi_14616')==78,'Exact validation tasks; finaltest closed')
    out=SYNC if stage=='sync' else QUALITY;ident=out.name;unit='grpo-lab-'+ident.lower()+'.service'
    entry=G/'adapters'/('quality_warm_sync_v1.py' if stage=='sync' else 'quality_warm_episode_queue_v1.py')
    m={'schema_version':1,'id':ident,'unit':unit,'command':['/usr/bin/env','CUDA_VISIBLE_DEVICES=',
        str(R/'benchmarks/.venv/bin/python'),str(entry),'--manifest',str(out/'manifest.json')],
        'resource_request':old.request(out,ram=2 if stage=='sync' else 12,cpu=1 if stage=='sync' else 4,
            docker=0 if stage=='sync' else 1,timeout=600 if stage=='sync' else 3900,service=actors.actor.UNIT),
        'source_sha256':pins,'mode':'engineering_heldout_diagnostic_only','validation_only':True,
        'optimizer_admission':False,'canonical_matched_policy_qualified':False,'base_url':'http://127.0.0.1:8028/v1',
        'adapter_tensor_sha256':EXPORT_SHA}
    if stage=='sync':m['root_authorized_once']=True
    else:m.update(quality_commands=commands(entries),episode_timeout_seconds=900,cleanup_timeout_seconds=60,
        sync_manifest=str(SYNC/'manifest.json'),sync_result=str(SYNC/'result.json'),
        protocol_delta={'prior_episode_seconds':1500,'new_episode_seconds':900,
            'prior_fastapi_pair_hardware':'4090','current_both_pair_hardware':'5090',
            'fixed_task_order_seeds_sampling_and_context_unchanged':True})
    return {'actor':actor_packet['actor']},m,pins,entries


def episode2_terminal(pins):
    out=G/'experiments/LONG32KSUMMARYEPISODE2'
    path=out/'parent_root_cause_abort_and_terminal_cleanup_v1.json'
    cleanup=old.parent.checked(path,'cf30d1c1fdef43246cc5abf798a5a308264a9cec753bebc767e32dbdb6f35f89')
    owner=load(out/'parent_owned_v1.json');manifest=load(out/'manifest.json')
    require(cleanup['status']=='owned_diagnostic_aborted_after_metadata_source_blowup_isolated'
        and cleanup['original_owner']==owner and owner['main_pid']==511588
        and owner['invocation_id']=='f2b1e48b889f4dddaadb603cfc7d5fc5'
        and cleanup['terminal']['unit']=='grpo-lab-long32ksummaryepisode2.service'
        and cleanup['terminal']['state']=='inactive' and cleanup['terminal']['main_pid']==0
        and cleanup['owned_Docker_cleanup']['reconciled'] is True
        and cleanup['raw_artifacts_preserved'] is True
        and manifest['id']=='LONG32KSUMMARYEPISODE2',
        'Exact recorded episode2 abort/owner/Docker reconciliation required')
    props=p.Ops().show('grpo-lab-long32ksummaryepisode2.service')
    require(props.get('ActiveState') in ('inactive','failed') and props.get('MainPID')=='0','Episode2 still active')
    require(not any(row['unit']==owner['unit'] and row.get('ended') is not True
        for row in load(old.lease.STATE)['leases']),
        'Episode2 identity lease must be closed before warmactor reuse')
    for name in ('parent_root_cause_abort_and_terminal_cleanup_v1.json','manifest.json','parent_owned_v1.json'):
        path=out/name;pins[str(path.relative_to(R))]=p.sha(path)


def bound(owner):
    subprocess.run(['systemctl','--user','set-property','--runtime',owner['unit'],'MemoryMax=4294967296',
        'CPUQuota=200%'],check=True,capture_output=True,text=True,timeout=8)
    text=subprocess.check_output(['systemctl','--user','show',owner['unit'],'-p','MemoryMax','-p','MemorySwapMax',
        '-p','CPUQuotaPerSecUSec','-p','KillMode','-p','Restart'],text=True,timeout=8)
    props=dict(line.split('=',1) for line in text.splitlines() if '=' in line)
    require(props.get('MemoryMax')=='4294967296' and props.get('MemorySwapMax')=='0'
        and props.get('CPUQuotaPerSecUSec')=='2s' and props.get('KillMode')=='control-group'
        and props.get('Restart')=='no','Actual pilot process bounds differ')
    p.create(QUALITY/'parent_quality_effective_bounds_v1.json',{'original_owner':owner,'actual_properties':props,
        'process_MemoryMax_bytes':4294967296,'Docker_memory_limit_bytes':8589934592,
        'aggregate_RAM_reservation_GiB':12,'aggregate_CPU_reservation':4,
        'process_CPU_quota':2,'Docker_CPU_limit':2,'episode_timeout_seconds':900,'cleanup_timeout_seconds':60})


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--stage',choices=('sync','quality'),default='sync')
    ap.add_argument('--execute',action='store_true');ap.add_argument('--packet-sha');ap.add_argument('--inspect-runtime',action='store_true');args=ap.parse_args()
    c,m,pins,entries=build(args.stage)
    if args.inspect_runtime:
        require(not args.execute,'Read-only runtime inspection required');print(json.dumps(runtime_remaining(old.actor_owner(c))));return
    if not args.execute:
        print(json.dumps({'status':'CPU_default_dry_no_actions','stage':args.stage,'source_count':len(pins),
            'manifest':{k:v for k,v in m.items() if k!='source_sha256'},'runtime_admission':False}));return
    packet=old.parent.checked(PACKET,args.packet_sha or '')
    require(packet['CPU_checks_status']=='pass' and packet['CUDA_initialized'] is False
        and packet['source_sha256']==pins,'Exact pilot CPU source packet required')
    old.parent.verify_pins(pins);pins[str(PACKET.relative_to(R))]=p.sha(PACKET);episode2_terminal(pins)
    export,actual=old.actual_export_gate(entries);require(export['adapter_tensor_sha256']==EXPORT_SHA,'Frozen exactexport changed');pins.update(actual)
    owner,selected=actors.selected_snapshot(c);runtime=runtime_remaining(owner)
    require(runtime['remaining_seconds']>=4080,'Insufficient warmactor runtime: '+json.dumps(runtime))
    m.update(original_service_owner=owner,workers=selected['workers'],server_config_sha256=p.sha(actors.actor.ARTIFACT/'server_config.json'))
    for name in ('parent_owned_v1.json','server_config.json','manifest.json'):
        path=actors.actor.ARTIFACT/name;pins[str(path.relative_to(R))]=p.sha(path)
    if args.stage=='quality':
        synced=load(SYNC/'result.json');sync_m=load(SYNC/'manifest.json')
        require(synced['request_count']==4 and synced['adapter_loaded_and_selected_on_all3PP_verified'] is True
            and synced['adapter_tensor_sha256']==EXPORT_SHA and sync_m['original_service_owner']==owner
            and sync_m['workers']==selected['workers'] and sync_m['server_config_sha256']==m['server_config_sha256'],
            'Fresh sameactor/all3PP activeadapter neutral4 sync required')
        for name in ('result.json','manifest.json','parent_owned_v1.json'):
            path=SYNC/name;pins[str(path.relative_to(R))]=p.sha(path)
        for name,d in synced['receipt_sha256'].items():
            path=SYNC/name;require(p.sha(path)==d,'Fresh neutral receipt changed');pins[str(path.relative_to(R))]=d
        require(p.Ops().show('grpo-lab-qualitywarmactorsync1.service').get('MainPID')=='0','Neutral probe must be terminal before pilot requests')
    resources=old.resource_preflight([m]);out=Path(m['resource_request']['artifact_root'])
    def callback(actual_owner):
        if args.stage=='quality':bound(actual_owner)
        p.create(out/'parent_original_actor_remaining_runtime_v1.json',runtime)
    actual_owner=old.launch(m,pins,resources,callback=callback,allowed=[m['command'][2:]])
    print(json.dumps({'launched_once':True,'stage':args.stage,'original_actor_owner':owner,
        'original_owner':actual_owner,'remaining_actor_seconds_at_launch':runtime['remaining_seconds'],
        'resources':resources,'canonical_matched_policy_qualified':False}),flush=True)


if __name__=='__main__':main()
