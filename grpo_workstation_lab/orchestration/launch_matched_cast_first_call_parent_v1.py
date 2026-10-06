"""Root dispatches one immutable fresh93 call on otherwise free4090s."""
from pathlib import Path
from datetime import datetime,timezone
import json,socket,sys
R=Path(__file__).resolve().parents[2];G=R/'grpo_workstation_lab'
sys.path[:0]=[str(G/'orchestration'),str(G/'adapters')]
import launch_matched_cast_and_initial7_parent_v1 as parent
import matched_cast_first_call_world3_v1 as entry
p,lease=parent.p,parent.lease
load=parent.load

def main():
    packet=G/'reports/matched_cast_first_call_world3_v1_focused_CPU_packet.json';c=load(packet)
    assert p.sha(packet)=='d90b75595b8dbcf68bfa899053c3f2327ce1ae05418bc30f440a3fb6d9280e87'
    assert c['CPU_checks']['status']=='PASS' and c['CPU_checks']['tests']==2
    O=G/'experiments/MATCHEDCASTFIRSTCALLWORLD3V1';O.mkdir()
    req=load(G/'experiments/GENUINEEPISODEWORLD3REPLAY7/manifest.json')['resource_request']
    req.update(artifact_root=str(O),ports=[29725])
    m={'schema_version':1,**c['manifest_fields'],'resource_request':req,'source_sha256':dict(c['source_sha256'])}
    for f in (packet,Path(__file__),G/'orchestration/launch_matched_cast_and_initial7_parent_v1.py'):m['source_sha256'][str(f.relative_to(R))]=p.sha(f)
    m['command']=['/usr/bin/env','--chdir='+str(R),'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True','QAT_LAB_GPU_LEASE=1',
        'CUDA_DEVICE_ORDER=PCI_BUS_ID','CUDA_VISIBLE_DEVICES=2,3,4','OMP_NUM_THREADS=4','MKL_NUM_THREADS=4',
        str(R/'benchmarks/.venv/bin/torchrun'),'--nproc-per-node=3','--max-restarts=0','--master-addr=127.0.0.1','--master-port=29725',
        str(G/'adapters/matched_cast_first_call_world3_v1.py'),'--manifest',str(O/'manifest.json')]
    p.create(O/'manifest.json',m);entry.preflight(O/'manifest.json')
    live=load(lease.STATE)['active_lab_jobs']; assert {x['id'] for x in live}=={'QATSERVICEV93','REAL5K6MATCHEDCASTV1'}
    assert 108+sum(x['host_ram_peak_gib_estimate']+x['host_ram_reserve_gib'] for x in live)==208
    with socket.socket() as sock:sock.bind(('127.0.0.1',29725))
    p.create(O/'parent_admission_v1.json',{'root_authorized_once':True,'manifest_sha256':p.sha(O/'manifest.json'),
        'aggregate_RAM_GiB':208,'aggregate_CPU_including_Docker':26,'optimizer_steps':0,'fresh93_call_only':True})
    parent.launch(m,O)
if __name__=='__main__':main()
