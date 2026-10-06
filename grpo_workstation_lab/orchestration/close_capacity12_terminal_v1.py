"""Exact original-owner cleanup after six verified results or a saved failure."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import socket
import subprocess
import sys
R = Path(__file__).resolve().parents[2]
G = R/'grpo_workstation_lab'
O = G/'experiments/BF16CONTEXT32KBACKWARD12'
S = G/'experiments/BF16CONTEXT32KBACKWARD12TELEMETRY1'
sys.path.insert(0,str(G/'orchestration'))
import qatservicev90_eval_parent_support_v1 as p
import lease_run_parallel_v1 as lease
load = lambda path:json.loads(path.read_text())

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--failure-operator'); parser.add_argument('--failed-allocation-bytes',type=int);args=parser.parse_args()
    failures=[load(path) for path in O.glob('rank_*_failure.json')]
    result_paths=sorted(O.glob('rank_*_result.json'))
    results=[load(path) for path in result_paths]
    completed=len(results)==6 and not failures
    if completed:
        assert all(row['status']=='synthetic_capacity_backward_pass' and row['sequence_tokens']==32768 and row['optimizer_steps']==0 for row in results)
    else:
        assert failures and args.failure_operator, 'Saved actual failure and identified operator are required before ending a running diagnostic'
    owners=[load(folder/'parent_owned_v1.json') for folder in (O,S)]; ops=p.Ops()
    if completed: assert all(row['invocation_id']==owners[0]['invocation_id'] for row in results)
    memory=subprocess.check_output(['systemctl','--user','show',owners[0]['unit'],'-p','MemoryCurrent','-p','MemoryPeak','-p','MemorySwapCurrent'],text=True)
    p.create(O/'parent_actual_memory_before_exact_stop_v1.json',{'properties':memory})
    terminals=[]
    for owner in owners:
        stop=p.stop_owned(ops,owner)
        terminals.append({'owner':owner,'stop_result':stop,'terminal':p.terminal_owned(ops,owner)})
    workers=load(O/'parent_actual_six_workers_loading_v1.json')['workers']
    assert all(ops.start_ticks(row['pid'])!=row['start_ticks'] for row in workers)
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True,timeout=8)
    assert not any(uuid in apps for uuid in load(O/'manifest.json')['resource_request']['gpu_uuids'])
    for port in (8036,8037,29709):
        with socket.socket() as sock:sock.bind(('127.0.0.1',port))
    for owner in owners:
        with (O/('parent_exact_'+owner['invocation_id']+'.journal.txt')).open('x') as stream:
            stream.write(subprocess.check_output(['journalctl','--user','--no-pager','-o','short-iso','_SYSTEMD_INVOCATION_ID='+owner['invocation_id']],text=True))
    with lease.LOCK.open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX); state=load(lease.STATE)
        assert {row['id'] for row in state['active_lab_jobs']}=={O.name,S.name}
        for owner in owners:
            rows=[row for row in state['active_lab_jobs'] if row['unit']==owner['unit']]
            assert len(rows)==1 and rows[0]['main_pid_at_launch']==str(owner['main_pid'])
            for row in state['leases']:
                if row['id']==rows[0]['id'] and row['main_pid_at_launch']==str(owner['main_pid']):
                    row.update(ended_utc=datetime.now(timezone.utc).isoformat(),end_reason='actual_full32768_backward_complete' if completed else args.failure_operator,original_invocation_id=owner['invocation_id'])
        state['active_lab_jobs']=[];lease.atomic_json(lease.STATE,state)
    p.create(O/'parent_capacity_terminal_cleanup_v1.json',{
        'utc':datetime.now(timezone.utc).isoformat(),'original_terminal_owners':terminals,
        'original_workers_absent':True,'gpu_compute_apps':apps,'leases_reconciled':True,
        'actual_full32768_forward_receipts':len(list(O.glob('rank_*_after_model_forward.json'))),
        'before_loss_backward_receipts':len(list(O.glob('rank_*_before_loss_backward.json'))),
        'failure_count':len(failures),'completed_backward_results':len(results),
        'full32768_synthetic_backward_pass':completed,'failure_operator':None if completed else args.failure_operator,
        'actual_failed_allocation_bytes':args.failed_allocation_bytes,'combined_tokens':32768,'optimizer_steps':0,
        'hardware_infeasibility_established':False,'unrelated_GPU6_untouched':True,
        'actual_result_sha256':{path.name:p.sha(path) for path in result_paths}})
    print(json.dumps({'exact_cleanup':'pass','actual_32768_backward_pass':completed,'backward_results':len(results),'failure_operator':args.failure_operator}))

if __name__=='__main__':main()
