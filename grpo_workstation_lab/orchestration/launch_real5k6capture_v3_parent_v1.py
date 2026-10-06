"""One genuine K6 group alongside the disjoint numerical trace."""
from datetime import datetime,timedelta,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
R=Path(__file__).resolve().parents[2];G=R/'grpo_workstation_lab';O=G/'experiments/REAL5K6CAPTUREV3'
sys.path.insert(0,str(G/'orchestration'))
import qatservicev90_eval_parent_support_v1 as p
import lease_run_parallel_v1 as lease
load=lambda path:json.loads(path.read_text())

def main():
    candidate=G/'reports/real5_K6_capture_constructor_fix_CPU_candidate_v3.json';c=load(candidate)
    assert p.sha(candidate)=='a7f0a7be69227e5dc26bdd629f07a66680da9dcf46eb11598dff20acf4d1dd0c'
    assert c['focused_tests_passed']==4 and c['all_frozen_V2_pins_unchanged'] and c['entry3_only_versioned_bindings_changed']
    review=G/'reports/real5_K6_capture_binding_focused_second_look_v1.json';checked=load(review)
    assert p.sha(review)=='32bfb3d14fc24acbe14ed01439609b1df03f1f3f83a7f4af3f809b8d0ac603db'
    assert checked['collection_source_decision']=='approved' and checked['approval_marker']=='APPROVED_REAL5_K6_CAPTURE_BINDING_V2_COLLECTION_SOURCE_ONLY'
    for relative,digest in c['reused_unchanged_capture_evidence_sha256'].items():assert p.sha(G/relative)==digest,relative
    stderr=(G/'reports/real5_capture_runner_v3_CPU1.stderr').read_text()
    assert 'Ran 4 tests' in stderr and stderr.rstrip().endswith('OK')
    template=G/'configs/real5_K6_capture_parent_manifest_template_v3.json';parent=load(template)
    for relative,digest in parent['source_sha256'].items():assert p.sha(G/relative)==digest,relative
    for relative,digest in parent['repository_source_sha256'].items():assert p.sha(R/relative)==digest,relative
    for relative,digest in c['new_evidence_sha256'].items():assert p.sha(G/relative)==digest,relative
    service=load(G/'experiments/QATSERVICEV92/parent_owned_v1.json')
    p.identity(p.Ops(),service['unit'],service['allowed_cmdlines'],invocation=service['invocation_id'])
    ready=load(G/'experiments/QATSERVICEV92/parent_actual_ready_selected_witness_v1.json')
    assert ready['observed_live'] and ready['selected_resident_identity_verified']
    assert ready['invocation_id']==service['invocation_id'] and ready['main_start_ticks']==service['main_start_ticks']
    assert not subprocess.check_output(['docker','ps','-q','--no-trunc'],text=True,timeout=8).strip()
    state=load(lease.STATE);live=[row for row in state['leases'] if p.Ops().show(row['unit'])['ActiveState'] in ('active','activating')]
    ram=20+sum(row['host_ram_peak_gib_estimate']+row['host_ram_reserve_gib'] for row in live)
    cpu=6+sum(row['cpu_threads'] for row in live)
    mem={line.split(':')[0]:int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines() if line.split()[1].isdigit()}
    assert ram<=mem['MemTotal']/1024**2-32 and cpu<=os.cpu_count()
    assert sum(row.get('docker_slots',0) for row in live)==0
    now=datetime.now(timezone.utc);deadline=now+timedelta(seconds=6400)
    parent.update(root_launch_authorized=True,server_config_sha256=p.sha(Path(parent['server_config'])),
        original_service_owner={key:ready[key] for key in ('invocation_id','main_pid','main_start_ticks','cgroup')},
        lease_id='REAL5K6CAPTURE-V3',holder_id='root-'+service['invocation_id'],
        parent_stop_command=['/usr/bin/python3',str(G/'orchestration/stop_original_real5k6capture_v3.py'),'--owner-path',str(O/'parent_owned_v1.json')],
        lease_deadline_utc=deadline.isoformat())
    O.mkdir(mode=0o700)
    p.create(O/'capture_parent_manifest_v3.json',parent)
    command=['/usr/bin/env','CUDA_VISIBLE_DEVICES=',str(R/'benchmarks/.venv/bin/python'),str(G/'adapters/real5_live_group_entry_v3.py'),'--manifest',str(O/'capture_parent_manifest_v3.json')]
    pins={str((G/relative).relative_to(R)):digest for relative,digest in parent['source_sha256'].items()}
    pins.update(parent['repository_source_sha256'])
    for path in [candidate,review,template,Path(__file__),G/'orchestration/stop_original_real5k6capture_v3.py',O/'capture_parent_manifest_v3.json']:
        pins[str(path.relative_to(R))]=p.sha(path)
    m={'schema_version':1,'id':'REAL5K6CAPTURE-V3','command':command,'source_sha256':pins,
        'resource_request':{'artifact_root':str(O),'gpu_uuids':[],'physical_gpu_indices':[],
            'per_gpu_peak_vram_gib_estimate':1,'per_gpu_reserve_gib':0,'ports':[],
            'cpu_threads':4,'host_ram_peak_gib_estimate':4,'host_ram_reserve_gib':16,'docker_slots':1,
            'disk_free_min_gib':100,'disk_output_quota_gib':4,'timeout_seconds':6120,'timeout_stop_seconds':90,
            'uses_live_service':service['unit']},
        'aggregate_external_Docker_reservation_GiB':12,'collector_effective_MemoryMax_GiB':8,
        'combined_tokens':32768,'K':6,'optimizer_admission':False}
    p.create(O/'manifest.json',m)
    p.create(O/'parent_admission_v1.json',{'utc':now.isoformat(),'root_authorized_once':True,
        'manifest_sha256':p.sha(O/'manifest.json'),'collection_parent_manifest_sha256':p.sha(O/'capture_parent_manifest_v3.json'),
        'review_path':str(review.relative_to(R)),'review_sha256':p.sha(review),'review_reuse_scope':'Unchanged runner2 HTTP/token/PP3/provenance bindings only; new32k constructor delta uses four focused CPU checks, no fresh independent review claimed','root_constructor_delta_path':str(candidate.relative_to(R)),'root_constructor_delta_sha256':p.sha(candidate),
        'original_service_owner':service,'aggregate_CPU_including_Docker':cpu,'aggregate_RAM_GiB_including_Docker':ram,
        'collector_MemoryMax_GiB':8,'Docker_memory_limit_GiB':8,'external_Docker_RAM_reserve_GiB':4,
        'one_Docker_slot':True,'optimizer_admission':False,'source_sha256':pins})
    argv=['/usr/bin/python3',str(G/'orchestration/lease_run_parallel_v1.py'),str(O/'manifest.json')]
    result=subprocess.run(argv,capture_output=True,text=True,timeout=45)
    p.create(O/'parent_launch_return_v1.json',{'command':argv,'returncode':result.returncode,'stdout':result.stdout,'stderr':result.stderr})
    assert result.returncode==0,result.stderr
    inner=load(O/'launch.json');assert inner['argv']==lease.systemd_command(m) and inner['returncode']==0
    actual=command[2:];unit='grpo-lab-real5k6capture-v3.service'
    owner=p.identity(p.Ops(),unit,[actual],invocation=p._returned_invocation(unit,inner['stderr']))
    owner['allowed_cmdlines']=[actual]
    assert str(owner['main_pid'])==json.loads(result.stdout)['main_pid_at_launch']
    p.create(O/'parent_owned_v1.json',owner)
    # The20GiB lease includes an external8GiB Docker container and4GiB reserve.
    # Bound this process to8GiB so those external resources are not double-used.
    subprocess.run(['systemctl','--user','set-property','--runtime',unit,'MemoryMax=8589934592'],check=True,capture_output=True,text=True,timeout=8)
    p.identity(p.Ops(),unit,[actual],invocation=owner['invocation_id'])
    caps=subprocess.check_output(['systemctl','--user','show',unit,'-p','MemoryMax','-p','MemorySwapMax','-p','CPUQuotaPerSecUSec','-p','RuntimeMaxUSec','-p','KillMode','-p','Restart'],text=True,timeout=8)
    properties=dict(line.split('=',1) for line in caps.splitlines() if '=' in line)
    assert properties['MemoryMax']=='8589934592' and properties['MemorySwapMax']=='0' and properties['CPUQuotaPerSecUSec']=='4s'
    p.create(O/'parent_effective_bounds_v1.json',{'original_owner':owner,'effective_properties':properties,
        'external_Docker_memory_limit_GiB':8,'external_Docker_host_reserve_GiB':4,'aggregate_reservation_GiB':20})
    print(json.dumps({'launched_once':True,'original_owner':owner,'aggregate_CPU_including_Docker':cpu,'aggregate_RAM_GiB':ram,'optimizer_admission':False}))

if __name__=='__main__':main()
