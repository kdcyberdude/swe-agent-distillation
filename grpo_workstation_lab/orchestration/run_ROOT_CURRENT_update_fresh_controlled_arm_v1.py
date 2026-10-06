"""ROOT wait for exact natural update, then original-factory fresh restore once."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

R=Path(__file__).resolve().parents[2];L=R/'grpo_workstation_lab'
IDS={'baseline':('RESUMNATIVEK6UPDATECURRENTBASE1','RESUMNATIVEK6RESTOREV6CURRENTBASE1'),
    'candidate':('RESUMNATIVEK6UPDATECURRENTFAST1','RESUMNATIVEK6RESTOREV6CURRENTFAST1')}

def require(value,message):
    if not value:raise RuntimeError(message)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def checked(ref):
    require(set(ref)=={'path','sha256'} and sha(ref['path'])==ref['sha256'],'Exact controller input changed')
    return json.loads(Path(ref['path']).read_text())

def link(path):return {'path':str(path),'sha256':sha(path)}

def create(path,value):
    with Path(path).open('x') as f:
        json.dump(value,f,sort_keys=True,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())

def anchor():return {'UTC':datetime.now(timezone.utc).isoformat(),'time_ns':time.time_ns(),'monotonic_ns':time.monotonic_ns()}

def wait_natural(owner):
    while True:
        result=subprocess.run(['systemctl','--user','show',owner['unit'],'-p','ActiveState','-p','MainPID','-p','InvocationID'],capture_output=True,text=True,check=True)
        properties=dict(line.split('=',1) for line in result.stdout.splitlines())
        terminal=properties['ActiveState'] in ('inactive','failed') and properties['MainPID']=='0'
        if terminal:
            require(properties['InvocationID'] in ('',owner['invocation_id']),'Natural terminal belongs to another invocation')
            require(properties['ActiveState']=='inactive','Original worker failed; inspect saved logs before any successor')
            print(json.dumps({'event':'exact_original_owner_naturally_inactive','unit':owner['unit'],'clock_anchor':anchor()}),flush=True)
            return
        require(properties['ActiveState']=='active' and properties['MainPID']==str(owner['main_pid'])
            and properties['InvocationID']==owner['invocation_id'],'Original active owner changed')
        print(json.dumps({'event':'waiting_original_owned_GPU_work','unit':owner['unit'],'UTC':datetime.now(timezone.utc).isoformat()}),flush=True)
        time.sleep(30)


def command_once(argv,path):
    start=anchor();stdout=path.with_suffix('.stdout.txt');stderr=path.with_suffix('.stderr.txt')
    with stdout.open('x') as out,stderr.open('x') as err:
        result=subprocess.run(argv,stdout=out,stderr=err,env=os.environ.copy())
    execution={'argv':argv,'returncode':result.returncode,'start':start,'end':anchor(),
        'stdout':link(stdout),'stderr':link(stderr)}
    if result.returncode==0:execution['result']=json.loads(stdout.read_text())
    create(path,execution)
    require(result.returncode==0,'ROOT controlled phase failed; original stdout/stderr and execution preserved: '+str(path))
    print(json.dumps({'event':'controlled_phase_complete','execution':link(path),'result':execution['result']}),flush=True)
    return execution


def execute(control_path):
    control_path=control_path.resolve();control=json.loads(control_path.read_text());arm=control['arm']
    require(control['kind']=='ROOT_CURRENT_update_fresh_controller_v1' and arm in IDS
        and control['controller_source']==link(Path(__file__)),'Exact ROOT controlled recipe/source required')
    update_id,fresh_id=IDS[arm];artifact=L/'experiments'/update_id
    manifest=checked(control['update_manifest']);owner=checked(control['update_owner'])
    require(manifest['id']==update_id and manifest['controlled_arm']==arm
        and manifest['production_admission'] is False and manifest['new_rollouts']==manifest['campaign_counter_mutations']==0
        and owner['unit']==manifest['unit'],'Exact CURRENT update owner/workload required')
    for key in ('update_closure_CPU_peer','fresh_source_CPU_peer','fresh_closure_CPU_peer'):
        review=checked(control[key]);require(review['status']=='pass' and review['independent_review'] is True,'Actual source peer check required: '+key)
    for key in ('update_closure_helper','fresh_parent','fresh_CPU_packet','fresh_closure_helper'):checked_source=control[key];require(sha(checked_source['path'])==checked_source['sha256'],'Phase helper source changed')
    require(not (L/'experiments'/fresh_id).exists(),'Fresh ROOT exactonce namespace already exists')
    wait_natural(owner)
    command_once(['/usr/bin/python3',control['update_closure_helper']['path'],'--artifact',str(artifact),'--execute'],artifact/'ROOT_actual_update_natural_closure_execution_v1.json')
    argv=['/usr/bin/python3',control['fresh_parent']['path'],'--execute','--parent-packet-sha',control['fresh_CPU_packet']['sha256'],
        '--id',fresh_id,'--update',str(artifact/'updated')]
    for cli,key in (('restore-review','fresh_source_CPU_peer'),('V6-review','independent_launch_review'),('first-cycle','first_actual_cycle')):
        spec=control[key] if key in control else manifest[key]
        argv.extend(['--'+cli,spec['path'],'--'+cli+'-sha',spec['sha256']])
    launch=command_once(argv,artifact/'ROOT_actual_original_factory_fresh_launch_execution_v1.json')
    fresh=L/'experiments'/fresh_id;fresh_owner=json.loads((fresh/'parent_owned_v1.json').read_text())
    require(launch['result']['original_owner']==fresh_owner,'Fresh original owner differs from actual parent return')
    wait_natural(fresh_owner)
    closure=command_once(['/usr/bin/python3',control['fresh_closure_helper']['path'],'--artifact',str(fresh),'--execute'],fresh/'ROOT_actual_original_factory_fresh_closure_execution_v1.json')
    value={'kind':'ROOT_actual_CURRENT_matched_arm_complete_v1','status':'pass','arm':arm,'control':link(control_path),
        'update_manifest':control['update_manifest'],'update_owner':control['update_owner'],
        'actual_update_launch_execution':control['actual_update_launch_execution'],
        'update_closure':link(artifact/'root_actual_complete_update_export_v1.json'),
        'fresh_closure':closure['result']['proof'],'end_UTC':closure['end']['UTC'],'phase_end_clock_anchor':closure['end'],
        'all_GPU_phases_complete':True,'new_rollouts':0,'campaign_counter_mutations':0,'optimizer_update_diagnostic_only':1}
    path=artifact/'ROOT_actual_update_export_original_factory_fresh_complete_v1.json';create(path,value)
    print(json.dumps({'event':'actual_matched_arm_complete','proof':link(path),'arm':arm}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--control',type=Path);parser.add_argument('--execute',action='store_true');args=parser.parse_args()
    if args.execute:execute(args.control)
    else:print(json.dumps({'status':'CPU_dry_exact_owner_update_then_fresh','GPU_actions':0,'service_actions':0,'lease_mutations':0}))

if __name__=='__main__':main()
