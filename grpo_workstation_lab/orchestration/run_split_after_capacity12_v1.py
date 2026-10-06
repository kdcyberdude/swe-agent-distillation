"""Root executes two disjoint GPU jobs without waiting for service compilation."""
import json
from pathlib import Path
import subprocess
import sys
R=Path(__file__).resolve().parents[2]; G=R/'grpo_workstation_lab'
sys.path.insert(0,str(G/'orchestration'))
import qatservicev90_eval_parent_support_v1 as p
load=lambda path:json.loads(path.read_text())

def main():
    cleanup=load(G/'experiments/BF16CONTEXT32KBACKWARD12/parent_capacity_terminal_cleanup_v1.json')
    assert cleanup['leases_reconciled'] and cleanup['original_workers_absent']
    review=G/'reports/qatservicev92_service_focused_second_look_v1.json'
    row=load(review)
    assert p.sha(review)=='5e7c3e13757b59089579029a967e4365372a0ce8901c374f25fb61faf4ad93d1'
    assert row['approval_marker']=='APPROVED_QATSERVICEV92_SERVICE_CAPTURE_SOURCE_ONLY'
    for relative,digest in row['source_sha256'].items():assert p.sha(R/relative)==digest,relative
    for helper in ['launch_qatservicev92_parent_v1.py','launch_operation_trace_world3_v1.py']:
        run=subprocess.run(['/usr/bin/python3',str(G/'orchestration'/helper),'--execute'],capture_output=True,text=True,timeout=60)
        print(run.stdout,flush=True)
        assert run.returncode==0,run.stderr
        if helper=='launch_qatservicev92_parent_v1.py':
            o=G/'experiments/QATSERVICEV92';owner=load(o/'parent_owned_v1.json')
            p.create(o/'parent_scoped_source_review_bound_v1.json',{
                'original_owner':owner,'manifest_sha256':p.sha(o/'manifest.json'),
                'review_path':str(review.relative_to(R)),'review_sha256':p.sha(review),
                'source_sha256':row['source_sha256'],'scope':'Capture service source only; collector and numerical/update admission remain separate.'})
    print(json.dumps({'parallel_GPU_jobs_launched':True,'5090':[0,1,5],'4090':[2,3,4],
        'aggregate_CPU':21,'aggregate_RAM_GiB':189,'collector_not_yet_launched':True,'optimizer_steps':0}))

if __name__=='__main__':main()
