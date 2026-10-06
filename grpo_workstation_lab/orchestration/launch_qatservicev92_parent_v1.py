"""Root-owned exact 32k PP3 capture service, prepared during six-GPU backward."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
R = Path(__file__).resolve().parents[2]
G = R/'grpo_workstation_lab'
sys.path.insert(0,str(G/'orchestration'))
import qatservicev90_eval_parent_support_v1 as p
import lease_run_parallel_v1 as lease
O = G/'experiments/QATSERVICEV92'
C = G/'reports/qatservicev92_service_CPU_candidate_v1.json'
load = lambda path: json.loads(path.read_text())

def prepare():
    c = load(C)
    assert p.sha(C) == '0598b30d762de8cc9f068e4a34815b415fbc6a452c2ff2fc0f4d7295862213e4'
    assert c['dry_run_result'] == 'pass_current_source_pins_and_prior_full_hash_stat_identity'
    old = load(G/'experiments/QATSERVICEV91/manifest.json')
    req = old['resource_request']; req['artifact_root'] = str(O)
    assert req['host_ram_peak_gib_estimate']+req['host_ram_reserve_gib'] == 80
    pins = {**c['inherited_source_sha256'], **c['source_sha256'], str(C.relative_to(R)):p.sha(C), str(Path(__file__).relative_to(R)):p.sha(Path(__file__))}
    for relative, digest in pins.items(): assert p.sha(R/relative) == digest, relative
    O.mkdir(mode=0o700)
    p.create(O/'manifest.json', {'schema_version':1,'id':'QATSERVICEV92','command':c['command'],
        'resource_request':req,'source_sha256':pins,'context_total_configured_tokens':32768,
        'strict_training_capture_enabled':True,'optimizer_admission':False,
        'resident_evidence_scope':'selected_bytes_and_quant_structure','full_resident_weight_equivalence_verified':False,
        'resource_request_resolution':'Reuse unchanged QATSERVICEV91 48GiB peak estimate +32GiB reserve =80GiB MemoryMax; candidate80 peak field was total, confirmed by its author.'})
    raw = load(G/'experiments/QATSERVICEV91/promotion.json')['sample']['unit_state']
    p.create(O/'parent_prepared_v1.json', {'utc':datetime.now(timezone.utc).isoformat(),
        'manifest_sha256':p.sha(O/'manifest.json'),'CPU_candidate_sha256':p.sha(C),
        'prior91_request':req,'prior91_observed_MemoryCurrent_bytes':int(raw['MemoryCurrent']),
        'not_launched':True,'optimizer_admission':False})
    print(json.dumps({'prepared':True,'total_RAM_GiB':80,'CPU':8,'GPU_indices':[0,1,5]}))

def launch():
    m = load(O/'manifest.json'); c=load(C)
    assert p.sha(O/'manifest.json') == load(O/'parent_prepared_v1.json')['manifest_sha256']
    for relative, digest in m['source_sha256'].items(): assert p.sha(R/relative) == digest, relative
    previous = load(G/'experiments/BF16CONTEXT32KBACKWARD12/parent_capacity_terminal_cleanup_v1.json')
    assert previous['leases_reconciled'] and previous['original_workers_absent']
    for item in previous['original_terminal_owners']: p.terminal_owned(p.Ops(),item['owner'])
    proof = c['read_only_plan']['checkpoint_source_identity']; info=(R/proof['model_path']).stat()
    assert (info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns) == (proof['device'],proof['inode'],proof['size_bytes'],proof['mtime_ns'])
    p.create(O/'parent_admission_v1.json',{'utc':datetime.now(timezone.utc).isoformat(),
        'manifest_sha256':p.sha(O/'manifest.json'),'CPU_candidate_sha256':p.sha(C),
        'root_authorized_once':True,'optimizer_admission':False,
        'scope':'Capture-enabled 32k PP3 service only; collector admission and numerical qualification are separate.'})
    argv=['/usr/bin/python3',str(G/'orchestration/lease_run_parallel_v1.py'),str(O/'manifest.json')]
    result=subprocess.run(argv,capture_output=True,text=True,timeout=45)
    p.create(O/'parent_launch_return_v1.json',{'command':argv,'returncode':result.returncode,'stdout':result.stdout,'stderr':result.stderr})
    assert result.returncode == 0, result.stderr
    inner=load(O/'launch.json'); assert inner['argv'] == lease.systemd_command(m) and inner['returncode'] == 0
    served=c['read_only_plan']['argv']
    allowed=[m['command'],served,[str(R/'benchmarks/.venv/bin/python'),*served]]
    owner=p.identity(p.Ops(),'grpo-lab-qatservicev92.service',allowed,invocation=p._returned_invocation('grpo-lab-qatservicev92.service',inner['stderr']))
    owner['allowed_cmdlines']=allowed
    assert str(owner['main_pid']) == json.loads(result.stdout)['main_pid_at_launch']
    p.create(O/'parent_owned_v1.json',owner)
    print(json.dumps({'launched_once':True,'original_owner':owner}))

if __name__ == '__main__':
    a=argparse.ArgumentParser();a.add_argument('--prepare',action='store_true');a.add_argument('--execute',action='store_true');args=a.parse_args()
    assert args.prepare != args.execute
    prepare() if args.prepare else launch()
