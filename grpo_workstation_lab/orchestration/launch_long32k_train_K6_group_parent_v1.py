"""Root-only six neutral TRAIN attempts; default dry and strict optimizer gate closed."""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys
import time
from types import FunctionType
ROOT=Path(__file__).resolve().parents[2];LAB=ROOT/'grpo_workstation_lab'
sys.path[:0]=[str(LAB/'adapters'),str(LAB/'orchestration')]
import launch_long32k_summary_episode_parent_v3 as previous
import launch_controlled_resum_4090_panel_parent_v2 as runtime
import long32k_train_K6_capture_runner_v1 as capture
import launch_long32k_summary_actor_parent_v2 as actors
ID='LONG32KTRAINK6COLLECT1';UNIT='grpo-lab-long32ktraink6collect1.service';O=LAB/'experiments'/ID
PACKET=LAB/'reports/long32k_train_K6_group_v1_CPU_candidate.json'
NEW=('adapters/long32k_train_K6_capture_runner_v1.py','adapters/long32k_train_K6_group_entry_v1.py',
    'orchestration/launch_long32k_train_K6_group_parent_v1.py','tests/test_long32k_train_K6_group_v1.py',
    'adapters/summary_fidelity_API_projection_v2.py','tests/test_summary_fidelity_API_projection_v2.py')
old=previous.previous.old;require=previous.require;p=previous.p


def build():
    _,base,pins=previous.build();m=copy.deepcopy(base)
    actor_packet=old.load(actors.PACKET);candidate={'actor':actor_packet['actor']}
    pins.update(actor_packet['source_sha256']);pins[str(actors.PACKET.relative_to(ROOT))]=p.sha(actors.PACKET)
    contract=old.load(LAB/'configs/evaluation_contract_v2.json')
    require(any(t['task_number']==19 and t['instance_id']=='rich_4070'
        for cluster in contract['partitions']['train'] for t in cluster['tasks']),'Prespecified lab TRAIN partition required')
    for relative in (*NEW,'orchestration/launch_controlled_resum_4090_panel_parent_v2.py',
        'orchestration/launch_long32k_summary_episode_parent_v3.py'):
        pins['grpo_workstation_lab/'+relative]=p.sha(LAB/relative)
    legacy=ROOT/'benchmarks/resum_task_splits.json';pins[str(legacy.relative_to(ROOT))]=p.sha(legacy)
    require('rich_4070' in old.load(legacy)['excluded_development_ids'],
        'Preserve exact legacy development exposure caveat')
    episodes=[]
    for index,seed in enumerate(capture.SEEDS):
        row=copy.deepcopy(base['episode']);argv=row['argv']
        argv[1]=str(LAB/'adapters/long32k_train_K6_capture_runner_v1.py')
        argv[argv.index('--instance')+1]='rich_4070';argv[argv.index('--seed')+1]=str(seed)
        argv[argv.index('--output-dir')+1]=str(O/'group'/('attempt_%02d_seed_%d'%(index,seed)))
        argv[argv.index('--server-config')+1]=str(actors.actor.ARTIFACT/'server_config.json')
        row.update(task_number=19,instance_id='rich_4070',seed=seed,attempt_index=index);episodes.append(row)
    m.pop('episode');m.pop('validation_only_never_optimizer_input')
    m.update(id=ID,unit=UNIT,command=['/usr/bin/env','CUDA_VISIBLE_DEVICES=',str(ROOT/'benchmarks/.venv/bin/python'),
        str(LAB/'adapters/long32k_train_K6_group_entry_v1.py'),'--manifest',str(O/'manifest.json')],
        resource_request=old.request(O,ram=12,cpu=4,docker=1,timeout=11400,service=actors.actor.UNIT),
        source_sha256=pins,episodes=episodes,episode_timeout_seconds=1800,cleanup_timeout_seconds=120,
        mode='neutral_TRAIN_collection_only_strict_optimizer_admission_closed',task_number=19,instance_id='rich_4070',
        task_partition='train',legacy_task_partition='development_excluded',retry_count=0,automatic_expansion=False,
        remaining_actor_runtime_required_seconds=11580,
        collection_actor_id=actors.actor.EXPERIMENT_ID,raw_to_API_validation_helper='summary_fidelity_API_projection_v2')
    m['resource_request']['timeout_stop_seconds']=120
    return candidate,m,pins


def runtime_gate(owner,path=None):
    artifact=actors.actor.ARTIFACT;manifest=old.load(artifact/'manifest.json');amendment=None
    if path is not None:
        path=path.resolve();require(path.is_relative_to(artifact),'Actual original actor runtime-only receipt required')
        amendment=old.load(path)
        require(amendment['unchanged_manifest_sha256']==p.sha(artifact/'manifest.json') and
            amendment['unchanged_server_config_sha256']==p.sha(artifact/'server_config.json'),'Runtime-only source binding differs')
    unit=actors.actor.UNIT
    bus='/org/freedesktop/systemd1/unit/'+unit.replace('_','_5f').replace('-','_2d').replace('.','_2e')
    timer=subprocess.check_output(['busctl','--user','get-property','org.freedesktop.systemd1',bus,
        'org.freedesktop.systemd1.Service','RuntimeMaxUSec'],text=True,timeout=8).split()
    require(len(timer)==2 and timer[0]=='t','Finite actual actor runtime required')
    active=int(subprocess.check_output(['systemctl','--user','show',unit,
        '--property=ActiveEnterTimestampMonotonic','--value'],text=True,timeout=8).strip())
    seconds=runtime.runtime_guard(int(timer[1]),active,time.monotonic_ns()//1000,
        manifest['resource_request']['timeout_seconds'],amendment,owner)
    state=old.load(old.lease.STATE)
    rows=[x for x in state['leases'] if x.get('id')==artifact.name and x.get('unit')==unit and
        not x.get('ended') and x.get('state_at_launch')!='ended']
    require(len(rows)==1 and rows[0].get('main_pid_at_launch')==str(owner['main_pid']) and
        rows[0].get('effective_timeout_seconds',rows[0]['timeout_seconds'])*1000000==int(timer[1]),
        'Actual actor runtime lease must be reconciled')
    return {'actual_actor_RuntimeMax_usec':int(timer[1]),'actual_actor_remaining_seconds':seconds,
        'original_actor_owner':owner,'runtime_only_amendment_sha256':p.sha(path) if path is not None else None},path


bound=FunctionType(previous.previous.bound.__code__,{**previous.previous.__dict__,'UNIT':UNIT,'O':O})


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true')
    parser.add_argument('--packet-sha');parser.add_argument('--actor-runtime-amendment',type=Path);args=parser.parse_args()
    candidate,m,pins=build()
    if not args.execute:
        print(json.dumps({'status':'CPU_default_dry_no_actions','tasks':[19],'seeds':capture.SEEDS,
            'episodes':6,'source_count':len(pins),'resource_request':m['resource_request'],
            'runtime_admission':False,'optimizer_admission':False}));return
    packet=old.parent.checked(PACKET,args.packet_sha or '')
    require(packet['CPU_checks_status']=='pass' and packet['CUDA_initialized'] is False and
        packet['source_sha256']==pins,'Exact focused CPU collector packet required')
    old.parent.verify_pins(pins)
    owner,selected=actors.selected_snapshot(candidate)
    gate,path=runtime_gate(owner,args.actor_runtime_amendment)
    if path is not None:pins[str(path.relative_to(ROOT))]=p.sha(path)
    pins[str(PACKET.relative_to(ROOT))]=p.sha(PACKET)
    m.update(original_service_owner=owner,workers=selected['workers'],actual_actor_runtime_gate=gate,
        server_config_sha256=p.sha(actors.actor.ARTIFACT/'server_config.json'))
    for name in ('parent_owned_v1.json','server_config.json','manifest.json'):
        path=actors.actor.ARTIFACT/name;pins[str(path.relative_to(ROOT))]=p.sha(path)
    resources=old.resource_preflight([m])
    owned=old.launch(m,pins,resources,callback=bound,allowed=[m['command'][2:]])
    print(json.dumps({'launched_once':True,'original_group_owner':owned,'original_actor_owner':owner,
        'task_number':19,'instance_id':'rich_4070','episodes':6,'optimizer_admission':False}),flush=True)


if __name__=='__main__':main()
