"""Root launches fresh actor93 K6 and disjoint initial-variance diagnostic once."""
from datetime import datetime,timedelta,timezone
import json,os,socket,subprocess,sys
from pathlib import Path
R=Path(__file__).resolve().parents[2];G=R/'grpo_workstation_lab'
sys.path[:0]=[str(G/'orchestration'),str(G/'adapters')]
import qatservicev90_eval_parent_support_v1 as p
import lease_run_parallel_v1 as lease
load=lambda path:json.loads(path.read_text())
ops=p.Ops()

def launch(m,O,collector=False):
    result=subprocess.run(['/usr/bin/python3',str(G/'orchestration/lease_run_parallel_v1.py'),str(O/'manifest.json')],capture_output=True,text=True,timeout=45)
    p.create(O/'parent_launch_return_v1.json',{'returncode':result.returncode,'stdout':result.stdout,'stderr':result.stderr})
    assert result.returncode==0,result.stderr
    inner=load(O/'launch.json'); assert inner['argv']==lease.systemd_command(m)
    if collector:
        subprocess.run(['systemctl','--user','set-property','--runtime',m['unit'],'MemoryMax=8589934592'],check=True,capture_output=True,text=True,timeout=8)
        allowed=[m['command'][3:]]
    else:
        start=m['command'].index(str(R/'benchmarks/.venv/bin/torchrun'))
        allowed=[m['command'][start:],[str(R/'benchmarks/.venv/bin/python'),*m['command'][start:]]]
    owner=p.identity(ops,m['unit'],allowed,invocation=p._returned_invocation(m['unit'],inner['stderr']))
    assert str(owner['main_pid'])==json.loads(result.stdout)['main_pid_at_launch']
    owner['allowed_cmdlines']=allowed
    p.create(O/'parent_owned_v1.json',owner)
    print(json.dumps({'launched':m['id'],'owner':owner}),flush=True)


def main():
    cpath=G/'reports/real5_K6_matched_cast_collection_CPU_candidate_v1.json'; c=load(cpath)
    assert p.sha(cpath)=='ac6cfd65a104f5f2a24b7af2d3f4cc2f2b9becb1287a01011f0add429cd35a35'
    assert c['focused_tests_passed']==5 and c['full_pinned_preflight_checked_CPU_only']
    service=load(G/'experiments/QATSERVICEV93/parent_owned_v1.json')
    p.identity(ops,service['unit'],service['allowed_cmdlines'],invocation=service['invocation_id'])
    assert not subprocess.check_output(['docker','ps','-q','--no-trunc'],text=True,timeout=8).strip()
    state=load(lease.STATE); live=state['active_lab_jobs']
    assert len(live)==1 and live[0]['id']=='QATSERVICEV93'
    assert 208<214.951526 and 8+6+12<=os.cpu_count()
    O=G/'experiments/REAL5K6MATCHEDCASTV1'; O.mkdir(mode=0o700,exist_ok=True)
    parent=load(Path(c['root_template']))
    parent.update(root_launch_authorized=True,lease_id=O.name,holder_id='root-'+service['invocation_id'],
        lease_deadline_utc=(datetime.now(timezone.utc)+timedelta(seconds=6600)).isoformat(),
        parent_stop_command=['/usr/bin/python3',str(G/'orchestration/stop_original_real5_matched_cast_v1.py'),'--owner-path',str(O/'parent_owned_v1.json')])
    cp=O/'capture_parent_manifest_v1.json'
    if cp.exists():parent=load(cp)
    else:p.create(cp,parent)
    import real5_matched_cast_group_entry_v1 as collector
    collector.preflight(cp)
    pins=dict(c['source_sha256'])
    for path in (cpath,cp,Path(__file__)):pins[str(path.relative_to(R))]=p.sha(path)
    m={'schema_version':1,'id':O.name,'unit':c['collector_unit'],'command':c['command'],'source_sha256':pins,
       'resource_request':c['resource_request'],'combined_tokens':32768,'K':6,'optimizer_admission':False}
    p.create(O/'manifest.json',m)
    p.create(O/'parent_admission_v1.json',{'root_authorized_once':True,'manifest_sha256':p.sha(O/'manifest.json'),
       'aggregate_RAM_GiB_including_Docker_and_world3':208,'aggregate_CPU_including_Docker_and_world3':26,
       'collector_MemoryMax_GiB':8,'external_Docker_RAM_GiB':12,'optimizer_admission':False,
       'unchanged_reviews_reused':c['reuse_review_sha256']})
    launch(m,O,collector=True)
    packet=G/'reports/genuine_episode_segment23_actor_qk_initial_v1_focused_CPU_packet.json'; c=load(packet)
    assert p.sha(packet)=='fa0d3bcbccb03df7e11cb20b45113fdb63a3f5683a59990965924d642016a5aa'
    assert c['CPU_checks']['status']=='PASS' and c['CPU_checks']['tests']==2
    O=G/'experiments/GENUINEEPISODEWORLD3REPLAY7'; O.mkdir()
    m=load(G/'experiments/GENUINEEPISODEWORLD3REPLAY6/manifest.json')
    m.update(id=O.name,unit='grpo-lab-genuineepisodeworld3replay7.service',**c['manifest_fields'],
        measurement='One load, all935 realactions, head128, QK/carry/initial variance with GELUoff thenon; no optimizer')
    m['source_sha256'].update(c['source_sha256'])
    for path in (packet,Path(__file__)):m['source_sha256'][str(path.relative_to(R))]=p.sha(path)
    m['resource_request'].update(artifact_root=str(O),ports=[29723])
    m['command']=['/usr/bin/env','--chdir='+str(R),'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True',
        'QAT_LAB_GPU_LEASE=1','CUDA_DEVICE_ORDER=PCI_BUS_ID','CUDA_VISIBLE_DEVICES=2,3,4','OMP_NUM_THREADS=4','MKL_NUM_THREADS=4',
        str(R/'benchmarks/.venv/bin/torchrun'),'--nproc-per-node=3','--max-restarts=0','--master-addr=127.0.0.1','--master-port=29723',
        str(G/'adapters/genuine_episode_segment23_actor_qk_initial_v1.py'),'--manifest',str(O/'manifest.json')]
    p.create(O/'manifest.json',m)
    import genuine_episode_segment23_actor_qk_initial_v1 as entry
    entry.preflight(O/'manifest.json')
    with socket.socket() as sock:sock.bind(('127.0.0.1',29723))
    p.create(O/'parent_admission_v1.json',{'root_authorized_once':True,'manifest_sha256':p.sha(O/'manifest.json'),
        'aggregate_RAM_GiB':208,'aggregate_CPU_including_Docker':26,'optimizer_steps':0})
    launch(m,O)

if __name__=='__main__':main()
