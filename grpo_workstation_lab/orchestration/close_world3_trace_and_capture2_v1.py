"""Reconcile completed trace and failed pre-model collector, retaining live actor."""
from datetime import datetime,timezone
import fcntl,json
from pathlib import Path
import subprocess,sys
R=Path(__file__).resolve().parents[2];G=R/'grpo_workstation_lab'
sys.path.insert(0,str(G/'orchestration'))
import qatservicev90_eval_parent_support_v1 as p
import lease_run_parallel_v1 as lease
load=lambda path:json.loads(path.read_text())

def main():
    folders=[G/'experiments/NATURAL17OPERATIONTRACEWORLD3V1',G/'experiments/NATURAL17OPERATIONTRACEWORLD3V1TELEMETRY1',G/'experiments/REAL5K6CAPTUREV2']
    trace=folders[0];capture=folders[2]
    rows=[load(trace/f'rank_{i}_result.json') for i in range(3)]
    assert all(row['status']=='paired_operation_trace_complete' and all(item['exact_equal'] for item in row['offload_forward_reference_errors'].values()) for row in rows)
    failure=load(capture/'group/attempt_00_seed_2026092900/result.json')
    assert failure['status']=='error' and failure['error']=='Lab exact-token mode requires a 65,536-token context'
    assert not subprocess.check_output(['docker','ps','-q','--no-trunc'],text=True,timeout=8).strip()
    owners=[load(folder/'parent_owned_v1.json') for folder in folders];ops=p.Ops();terminals=[]
    for folder,owner in zip(folders,owners):
        stop=p.stop_owned(ops,owner);terminal=p.terminal_owned(ops,owner)
        terminals.append({'owner':owner,'stop_result':stop,'terminal':terminal})
        with (folder/'parent_original_invocation.journal.txt').open('x') as stream:
            stream.write(subprocess.check_output(['journalctl','--user','--no-pager','-o','short-iso','_SYSTEMD_INVOCATION_ID='+owner['invocation_id']],text=True))
    assert all(ops.start_ticks(row['worker_pid'])!=row['worker_start_ticks'] for row in rows)
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True,timeout=8)
    uuids=load(trace/'manifest.json')['resource_request']['gpu_uuids'];assert not any(uuid in apps for uuid in uuids)
    service=load(G/'experiments/QATSERVICEV92/parent_owned_v1.json')
    p.identity(ops,service['unit'],service['allowed_cmdlines'],invocation=service['invocation_id'])
    with lease.LOCK.open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);state=load(lease.STATE)
        for folder,owner in zip(folders,owners):
            active=[row for row in state['active_lab_jobs'] if row['unit']==owner['unit']]
            assert len(active)==1 and active[0]['main_pid_at_launch']==str(owner['main_pid'])
            for row in state['leases']:
                if row['unit']==owner['unit'] and row['main_pid_at_launch']==str(owner['main_pid']):row.update(ended_utc=datetime.now(timezone.utc).isoformat(),original_invocation_id=owner['invocation_id'],end_reason='actual_trace_complete' if folder!=capture else 'legacy_exact_context_guard_before_model')
        units={owner['unit'] for owner in owners};state['active_lab_jobs']=[row for row in state['active_lab_jobs'] if row['unit'] not in units];lease.atomic_json(lease.STATE,state)
    p.create(trace/'parent_terminal_cleanup_v1.json',{'utc':datetime.now(timezone.utc).isoformat(),'original_terminal_owners':terminals[:2],
        'original_workers_absent':True,'leases_reconciled':True,'actual_three_rank_trace_complete':True,
        'six_rank_forward_reference_exact':True,'actual_results_sha256':{f'rank_{i}_result.json':p.sha(trace/f'rank_{i}_result.json') for i in range(3)},
        'actual_readout_path':'grpo_workstation_lab/reports/world3_operation_trace_actual_readout_v1.json',
        'actor_service_preserved_original_owner':service,'optimizer_steps':0,'policy_numerical_qualified':False})
    p.create(capture/'parent_terminal_cleanup_v1.json',{'utc':datetime.now(timezone.utc).isoformat(),'original_terminal_owner':terminals[2],
        'leases_reconciled':True,'Docker_absent':True,'failure_path':str((capture/'group/attempt_00_seed_2026092900/result.json').relative_to(R)),
        'failure_sha256':p.sha(capture/'group/attempt_00_seed_2026092900/result.json'),'failure_operator':'legacy_ContextManager_exact_context_constructor_guard',
        'failure_before_model_request':True,'K6_complete':False,'actor_service_preserved_original_owner':service,'optimizer_steps':0})
    print(json.dumps({'trace_complete_and_exact_reference':True,'failed_capture_preserved':True,'exact_leases_reconciled':True,'actor_service_still_original':service['invocation_id']}))

if __name__=='__main__':main()
