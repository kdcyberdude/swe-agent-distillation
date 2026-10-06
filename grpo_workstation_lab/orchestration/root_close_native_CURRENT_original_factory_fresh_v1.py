"""ROOT-only natural fresh closure; never stops a live service."""
import argparse
from datetime import datetime,timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import time

R=Path(__file__).resolve().parents[2];L=R/'grpo_workstation_lab'
IDS={'RESUMNATIVEK6RESTOREV6CURRENTBASE1':'baseline','RESUMNATIVEK6RESTOREV6CURRENTFAST1':'candidate'}

def require(value,message):
    if not value:raise RuntimeError(message)

def load(path):return json.loads(Path(path).read_text())

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*2**20),b''):h.update(block)
    return h.hexdigest()

def link(path):return {'path':str(path),'sha256':sha(path)}

def create(path,value):
    with Path(path).open('x') as f:
        json.dump(value,f,sort_keys=True,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())

def validate_rank(rank,row,started,manifest,owner,metadata,manifest_sha):
    require(row['status']=='restore_only_full_genuine_segment_complete'
        and row['rank']==started['rank']==rank and row['manifest_sha256']==started['manifest_sha256']==manifest_sha
        and row['invocation_id']==started['invocation_id']==owner['invocation_id']
        and row['source_sha256']==started['source_sha256']==manifest['source_sha256']
        and row['optimizer_steps']==started['optimizer_steps']==0
        and row['optimizer_admission'] is started['optimizer_admission'] is False
        and row['updates_completed_unchanged']==5 and row['adapter_sha256']==metadata['adapter_sha256']
        and row['consumed_prepared_sha256']==metadata['applied_prepared_sha256'][-1]
        and row['CPU_CUDA_RNG_exact'] is row['exported_vs_restored_scores_exact'] is row['frozen_base_sentinels_unchanged'] is True
        and row['custom_forward_native_actor_parity_claim'] is False
        and row['input_tokens']==1597 and row['sampled_actions']==len(row['sampled_action_scores'])==295
        and row['evaluation_source']==started['evaluation_source']
        and row['evaluation_source']['full_segment'] is True
        and row['evaluation_source']['prepared_rollout_index']==row['evaluation_source']['segment_index']==0
        and row['optimizer_state']['tensor_count']>0 and set(row['optimizer_state']['optimizer_step_values'])=={5.}
        and all(math.isfinite(v) for v in row['sampled_action_scores'])
        and math.isfinite(row['selected_negative_log_likelihood']) and row['elapsed_seconds']>0,
        'Exact actual full-call six-rank fresh checkpoint5 identity/state required')

def close(artifact):
    artifact=Path(artifact).resolve();require(artifact.parent==L/'experiments' and artifact.name in IDS,'Exact CURRENT fresh namespace required')
    manifest=load(artifact/'manifest.json');owner=load(artifact/'parent_owned_v1.json');manifest_sha=sha(artifact/'manifest.json')
    require(manifest['kind']=='resum_native_K6_restore_parent_v3' and manifest['id']==artifact.name
        and manifest['unit']==owner['unit']=='grpo-lab-'+artifact.name.lower()+'.service'
        and manifest['fresh_execution_profile']=='original_factory25_original_V8_strict_COMMON_no_shared_readers'
        and manifest['shared_backing_readers']==manifest['optimizer_steps']==0
        and manifest['optimizer_admission'] is False and manifest['resource_request']['physical_gpu_indices']==list(range(6)),
        'Exact original-factory fresh manifest/owner required')
    import qatservicev90_eval_parent_support_v1 as owned
    ops=owned.Ops();terminal=owned.terminal_owned(ops,owner)
    require(terminal['state']=='inactive' and terminal['main_pid']==0,'Natural successful terminal required')
    result=ops.run(['systemctl','--user','show',owner['unit'],'-p','Result','-p','ExecMainStatus'],timeout=8)
    require(result.returncode==0 and dict(line.split('=',1) for line in result.stdout.splitlines())=={'Result':'success','ExecMainStatus':'0'},'Fresh unit must naturally succeed')
    for relative,digest in manifest['source_sha256'].items():require(sha(R/relative)==digest,'Actual fresh source/artifact changed: '+relative)
    export=Path(manifest['update_dir']);metadata=load(export/'training_state.json')
    rows={}
    for rank in range(6):
        row=load(artifact/f'rank_{rank}_result.json');started=load(artifact/f'rank_{rank}_started.json')
        validate_rank(rank,row,started,manifest,owner,metadata,manifest_sha)
        require(ops.start_ticks(row['worker_pid'])!=row['worker_start_ticks'],'Actual fresh worker remains live')
        rows[str(rank)]=row
    selected=set(manifest['resource_request']['gpu_uuids'])
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
    require(not any(line.split(',')[0].strip() in selected for line in apps.splitlines()),'Selected GPU processes remain')
    anchor={'UTC':datetime.now(timezone.utc).isoformat(),'time_ns':time.time_ns(),'monotonic_ns':time.monotonic_ns()}
    terminal_path=artifact/'root_actual_fresh_terminal_v1.json'
    create(terminal_path,{'kind':'ROOT_actual_CURRENT_original_factory_fresh_terminal_v1','original_owner':owner,'actual_terminal':terminal,
        'original_worker_epochs_gone':True,'selected_GPU_apps_absent':True,'service_actions':0,'phase_clock_anchor':anchor,'closure_helper':link(Path(__file__))})
    state_path=L/'orchestration/state.json'
    with (L/'orchestration/lease.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);state=load(state_path)
        def matches(row):return row.get('id')==artifact.name and row.get('unit')==owner['unit'] and row.get('main_pid_at_launch')==str(owner['main_pid'])
        leases=[row for row in state['leases'] if matches(row)]
        require(len(leases)==1 and leases[0]['state_at_launch']=='active','Exact one active fresh lease required')
        leases[0].update(state_at_launch='ended',ended=True,ended_utc=datetime.now(timezone.utc).isoformat(),terminal_proof=str(terminal_path),terminal_proof_sha256=sha(terminal_path))
        ended=dict(leases[0]);state['active_lab_jobs']=[row for row in state['active_lab_jobs'] if not matches(row)]
        temporary=state_path.with_name('state.CURRENT_fresh_close_v1.tmp');create(temporary,state)
        os.chmod(temporary,stat.S_IMODE(state_path.stat().st_mode));os.replace(temporary,state_path)
    end=datetime.now(timezone.utc).isoformat()
    proof={'kind':'ROOT_actual_CURRENT_original_factory_fresh_natural_terminal_v1','status':'pass','manifest':link(artifact/'manifest.json'),
        'owner':link(artifact/'parent_owned_v1.json'),'terminal':link(terminal_path),
        'all6_restore_rank':{str(rank):link(artifact/f'rank_{rank}_result.json') for rank in range(6)},
        'all6_started_rank':{str(rank):link(artifact/f'rank_{rank}_started.json') for rank in range(6)},
        'actual_terminal':terminal,'original_worker_epochs_gone':True,'selected_GPU_apps_absent':True,'optimizer_steps':0,
        'restored_updates_completed':5,'sequence_tokens':1597,'action_tokens':295,'end_UTC':end,'ended_lease':ended,
        'fresh_execution_profile':manifest['fresh_execution_profile'],'shared_backing_readers':0,
        'phase_clock_anchor':anchor,'closure_helper':link(Path(__file__)),'actual_max_restore_seconds':max(row['elapsed_seconds'] for row in rows.values()),
        'training_state':link(export/'training_state.json'),'campaign_counter_mutations':0,'new_rollouts':0,'service_actions':0}
    path=artifact/'root_actual_original_factory_fresh_natural_closure_v1.json';create(path,proof)
    return {'status':'pass','proof':link(path),'end_UTC':end,'optimizer_steps':0}

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--artifact',type=Path);parser.add_argument('--execute',action='store_true');args=parser.parse_args()
    print(json.dumps(close(args.artifact) if args.execute else {'status':'CPU_dry_natural_fresh_closure_only','service_actions':0,'lease_mutations':0}),flush=True)

if __name__=='__main__':main()
