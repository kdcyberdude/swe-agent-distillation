"""Root-only one prespecified long32k VALIDATION base episode; dry by default."""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

R=Path(__file__).resolve().parents[2];G=R/'grpo_workstation_lab'
sys.path[:0]=[str(G/'orchestration'),str(G/'adapters')]
import launch_long32k_summary_actor_parent_v1 as actors
import launch_postupdate27_parallel_parent_v1 as old

ID='LONG32KSUMMARYEPISODE1';UNIT='grpo-lab-long32ksummaryepisode1.service'
O=G/'experiments'/ID;PACKET=G/'reports/long32k_summary_episode_v1_CPU_candidate.json'
ACTOR_PACKET_SHA='b854de3335c3db70fda653ef33f2ce359a29aa241a9507d775b7432e1c7772cd'
NEW=('adapters/long32k_summary_capture_runner_v1.py','adapters/long32k_summary_episode_entry_v1.py',
    'orchestration/launch_long32k_summary_episode_parent_v1.py','tests/test_long32k_summary_episode_v1.py')
load,require,p=old.load,old.require,old.p


def episode():
    return {'arm':'base','task_number':61,'instance_id':'fastapi_14349','seed':2026100302,
        'argv':[str(R/'benchmarks/agent-env/bin/python'),str(G/'adapters/long32k_summary_capture_runner_v1.py'),
        '--model',actors.actor.controls.MODEL,'--harness','mini-swe-agent','--instance','fastapi_14349',
        '--base-url','http://127.0.0.1:8028/v1','--output-dir',str(O/'base/attempt_00_seed_2026100302'),
        '--context','32768','--history-mode','summary','--max-output-tokens','2048','--temperature','1',
        '--top-p','1','--seed','2026100302','--max-steps','64','--tool-timeout-seconds','60',
        '--compaction-threshold','24576','--summary-max-tokens','2048','--capture-training-data',
        '--served-model-alias',actors.actor.controls.MODEL,'--summary-model-alias',actors.actor.controls.MODEL,
        '--server-config',str(actors.actor.ARTIFACT/'server_config.json')],
        'required_environment':{'GRPO_LAB_BOUNDED_DOCKER':'1','GRPO_LAB_EXACT_CONTEXT':'1',
        'GRPO_LAB_K6_EXPECTED_BASE_URL':'http://127.0.0.1:8028/v1'}}


def build():
    packet=old.parent.checked(actors.PACKET,ACTOR_PACKET_SHA);pins=dict(packet['source_sha256'])
    pins[str(actors.PACKET.relative_to(R))]=ACTOR_PACKET_SHA
    for relative in NEW:pins['grpo_workstation_lab/'+relative]=p.sha(G/relative)
    for path in (G/'configs/evaluation_contract_v2.json',R/'benchmarks/task_ids.json',
        G/'adapters/prepare_qat_rollouts.py',G/'adapters/postupdate27_pair_entry_v1.py'):
        pins[str(path.relative_to(R))]=p.sha(path)
    contract=load(G/'configs/evaluation_contract_v2.json')
    require(any(t['task_number']==61 and t['instance_id']=='fastapi_14349'
        for cluster in contract['partitions']['validation'] for t in cluster['tasks']),
        'Prespecified strict validation partition required; finaltest closed')
    candidate={'actor':packet['actor']}
    m={'schema_version':1,'id':ID,'unit':UNIT,'command':['/usr/bin/env','CUDA_VISIBLE_DEVICES=',
        str(R/'benchmarks/.venv/bin/python'),str(G/'adapters/long32k_summary_episode_entry_v1.py'),
        '--manifest',str(O/'manifest.json')],
        'resource_request':old.request(O,ram=12,cpu=4,docker=1,timeout=2100,service=actors.actor.UNIT),
        'source_sha256':pins,'episode':episode(),'episode_timeout_seconds':1800,
        'mode':'baseline_validation_compaction_diagnostic','validation_only_never_optimizer_input':True,
        'optimizer_admission':False,'canonical_matched_policy_qualified':False,
        'base_url':'http://127.0.0.1:8028/v1','task_number':61,'instance_id':'fastapi_14349'}
    return candidate,m,pins


def bound(owner):
    subprocess.run(['systemctl','--user','set-property','--runtime',UNIT,'MemoryMax=4294967296',
        'CPUQuota=200%'],check=True,capture_output=True,text=True,timeout=8)
    text=subprocess.check_output(['systemctl','--user','show',UNIT,'-p','MemoryMax','-p','MemorySwapMax',
        '-p','CPUQuotaPerSecUSec','-p','KillMode','-p','Restart'],text=True,timeout=8)
    props=dict(line.split('=',1) for line in text.splitlines() if '=' in line)
    require(props.get('MemoryMax')=='4294967296' and props.get('MemorySwapMax')=='0'
        and props.get('CPUQuotaPerSecUSec')=='2s' and props.get('KillMode')=='control-group'
        and props.get('Restart')=='no','Actual owned process bounds differ')
    p.create(O/'parent_episode_effective_bounds_v1.json',{'original_owner':owner,'actual_properties':props,
        'process_MemoryMax_bytes':4294967296,'Docker_memory_limit_bytes':8589934592,
        'aggregate_RAM_reservation_GiB':12,'Docker_CPU_limit':2,'process_CPU_quota':2,
        'aggregate_CPU_reservation':4,'episode_timeout_seconds':1800})


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--execute',action='store_true');ap.add_argument('--packet-sha');args=ap.parse_args()
    c,m,pins=build()
    if not args.execute:
        print(json.dumps({'status':'CPU_default_dry_no_actions','manifest':{k:v for k,v in m.items() if k!='source_sha256'},
            'source_count':len(pins),'runtime_admission':False,'optimizer_admission':False}));return
    packet=old.parent.checked(PACKET,args.packet_sha or '')
    require(packet['CPU_checks_status']=='pass' and packet['CUDA_initialized'] is False
        and packet['source_sha256']==pins,'Exact focused CPU packet required')
    old.parent.verify_pins(pins);pins[str(PACKET.relative_to(R))]=p.sha(PACKET)
    _,actual=old.actual_export_gate(old.sources_and_entries()[0]);pins.update(actual)
    original,selected=actors.selected_snapshot(c)
    m.update(original_service_owner=original,workers=selected['workers'],
        server_config_sha256=p.sha(actors.actor.ARTIFACT/'server_config.json'))
    for name in ('parent_owned_v1.json','server_config.json','manifest.json'):
        path=actors.actor.ARTIFACT/name;pins[str(path.relative_to(R))]=p.sha(path)
    resources=old.resource_preflight([m])
    owner=old.launch(m,pins,resources,callback=bound,allowed=[m['command'][2:]])
    print(json.dumps({'launched_once':True,'original_episode_owner':owner,'original_actor_owner':original,
        'task_number':61,'instance_id':'fastapi_14349','resources':resources,'validation_only_never_optimizer_input':True}),flush=True)


if __name__=='__main__':main()
