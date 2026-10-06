"""One bounded three-4090 selective native projection discriminator."""
from datetime import datetime,timezone
import json,os
from pathlib import Path
import subprocess,sys
R=Path(__file__).resolve().parents[2];G=R/'grpo_workstation_lab';O=G/'experiments/BF16ACTORCOMPILEDGELUGPU2'
sys.path.insert(0,str(G/'orchestration'))
import qatservicev90_eval_parent_support_v1 as p
import lease_run_parallel_v1 as lease
load=lambda path:json.loads(path.read_text())

def main():
    candidate=G/'reports/actor_compiled_gelu_cuda_v1_focused_CPU_packet.json';c=load(candidate)
    assert p.sha(candidate)=='dfa1e5b026535a500acfe229e3392ba22eb43c632baac7846c1a7a9d071b2d21'
    assert c['focused_CPU_exit_code']==0 and c['focused_CPU_tests']==2
    c.update(id='BF16ACTORCOMPILEDGELUGPU2', unit='grpo-lab-bf16actorcompiledgelugpu2.service', resource_request={**c['resource_request'], 'artifact_root':str(O)})
    c['source_sha256']['grpo_workstation_lab/adapters/actor_compiled_gelu_cuda_v2.py']=p.sha(G/'adapters/actor_compiled_gelu_cuda_v2.py')
    for relative,digest in c['source_sha256'].items():assert p.sha(R/relative)==digest,relative
    cleanup=load(G/'experiments/GENUINEEPISODEWORLD3REPLAY1/parent_terminal_cleanup_v1.json')
    assert cleanup['leases_reconciled'] and cleanup['original_workers_absent']
    m=load(G/'experiments/NATURAL17OPERATIONTRACEWORLD3V1/manifest.json')
    m.update(id=c['id'],command=['/usr/bin/env','QAT_LAB_GPU_LEASE=1','CUDA_DEVICE_ORDER=PCI_BUS_ID','CUDA_VISIBLE_DEVICES=2,3,4','OMP_NUM_THREADS=3','MKL_NUM_THREADS=3',str(R/'benchmarks/.venv/bin/torchrun'),'--nnodes=1','--nproc-per-node=3','--max-restarts=0','--master-addr=127.0.0.1','--master-port=29712',str(G/'adapters/actor_compiled_gelu_cuda_v2.py')],source_sha256={**c['source_sha256'],str(candidate.relative_to(R)):p.sha(candidate),str(Path(__file__).relative_to(R)):p.sha(Path(__file__))},resource_request={**c['resource_request'],'disk_free_min_gib':100},factory='literal_source_exact_actor_compiled_GELU_body',measurement='One exact actual actor compiled GELU arithmetic comparison on synthetic inputs; no weights, full model, gradients or optimizer.',review_schedule='Root focused source/CPU checks; actual native-witness equivalence measured, not assumed.')
    O.mkdir();p.create(O/'manifest.json',m)
    state=load(lease.STATE);live=[row for row in state['leases'] if p.Ops().show(row['unit'])['ActiveState'] in ('active','activating')]
    cpu=9+sum(row['cpu_threads'] for row in live);ram=18+sum(row['host_ram_peak_gib_estimate']+row['host_ram_reserve_gib'] for row in live)
    assert cpu<=os.cpu_count()
    p.create(O/'parent_admission_v1.json',{'utc':datetime.now(timezone.utc).isoformat(),'root_authorized_once':True,'manifest_sha256':p.sha(O/'manifest.json'),'CPU_candidate_sha256':p.sha(candidate),'aggregate_live_CPU':cpu,'aggregate_live_RAM_GiB':ram,'optimizer_steps':0,'scope':'One source-exact compiled GELU arithmetic discriminator; synthetic inputs, no fullpolicy qualification.'})
    argv=['/usr/bin/python3',str(G/'orchestration/lease_run_parallel_v1.py'),str(O/'manifest.json')]
    result=subprocess.run(argv,capture_output=True,text=True,timeout=45)
    p.create(O/'parent_launch_return_v1.json',{'command':argv,'returncode':result.returncode,'stdout':result.stdout,'stderr':result.stderr});assert result.returncode==0,result.stderr
    inner=load(O/'launch.json');assert inner['argv']==lease.systemd_command(m) and inner['returncode']==0
    start=m['command'].index(str(R/'benchmarks/.venv/bin/torchrun'));allowed=[m['command'][start:],[str(R/'benchmarks/.venv/bin/python'),*m['command'][start:]]]
    owner=p.identity(p.Ops(),c['unit'],allowed,invocation=p._returned_invocation(c['unit'],inner['stderr']));owner['allowed_cmdlines']=allowed
    assert str(owner['main_pid'])==json.loads(result.stdout)['main_pid_at_launch'];p.create(O/'parent_owned_v1.json',owner)
    print(json.dumps({'launched_once':True,'original_owner':owner,'aggregate_RAM_GiB':ram,'GPU_indices':[2,3,4]}))

if __name__=='__main__':main()
