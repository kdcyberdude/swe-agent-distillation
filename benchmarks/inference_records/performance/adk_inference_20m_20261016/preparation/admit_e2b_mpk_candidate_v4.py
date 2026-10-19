"""Primary admission of one frozen development screen; preserve live workers."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT=Path('/home/kd/Desktop/proj/gemma_swe')
PERF=ROOT/'benchmarks/training_perf'
PREP=Path(__file__).resolve().parent
QUEUE=ROOT/'benchmarks/results/training_perf/gpu_queue'
ART=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    handoff_path=PREP/'mpk_cpu/e2b_admission_v1/candidate_v4_GPU_handoff.json'
    h=json.loads(handoff_path.read_text());bundle=Path(h['bundle']);specpath=bundle/'screen_spec.json'
    spec=json.loads(specpath.read_text());label=spec['queue_label']
    proof_path=PREP/'mpk_cpu/e2b_admission_v1/candidate_v4_CPU_container_preflight_v1.json'
    proof=json.loads(proof_path.read_text())
    assert proof['returncode']==0 and proof['GPU_jobs']==0 and proof['model_startups']==0
    assert proof['spec_sha256']==h['spec_sha256']==sha(specpath)
    wrapper=PERF/'inference_mpk_e2b_screen.py'
    command=['/usr/bin/python3',str(wrapper),'--spec',str(specpath),'--spec-sha256',sha(specpath)]
    check=subprocess.run(command+['--check'],capture_output=True,text=True,check=True,timeout=30)
    check_path=PREP/'mpk_cpu/e2b_admission_v1/candidate_v4_queue_entry_CPU_check.json'
    assert not check_path.exists()
    check_path.write_text(json.dumps({'command':command+['--check'],'stdout':check.stdout,'stderr':check.stderr,'returncode':0,'GPU_calls':0},indent=2)+'\n')
    # Retain the small frozen code/spec bytes in Git evidence; no model/cache data.
    retained=PREP/'mpk_cpu/e2b_admission_v1/candidate_v4_sources';retained.mkdir(exist_ok=False)
    for p in bundle.rglob('*'):
        if p.is_file() and p.suffix in ('.py','.json'):
            target=retained/p.relative_to(bundle);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    sources={str(p):sha(p) for p in retained.rglob('*') if p.is_file()}
    for p in [wrapper,Path(__file__),handoff_path,proof_path,check_path,
              PREP/'mpk_cpu/e2b_admission_v1/candidate_v4_CPU_validation.json',
              PREP/'mpk_cpu/staging_v4_sealed.json',PREP/'mpk_cpu/staging_v4_full_resource_audit_v1.json',
              PREP/'mpk_cpu/staging_v4_CPU_image_import_v1.json']:
        sources[str(p)]=sha(p)
    job={'label':label,'kind':'diagnostic','gpus':[1],'cpu_threads':8,'worker_threads':1,
         'max_ram_gib':34,'timeout_seconds':660,'command':command,'source_sha256':sources,
         'decision':'Bounded original BF16 E2B development screen only. Original physicalGPU1 UUID, fresh exact335 native control using original9 warming responses, unchanged strict native norm/GELU/RoPE bits and FP64 .01/.1 linear/chain gates before fullmodel. Original attached native weights/KV, cap512/EOS1,106,50. First token mismatch or >4x slowdown heuristic stops continuation. Retain raw first numerical/fullmodel GPU traces and failures. Native prefill plus persistent model steps plus HOST sampling/loop; no full persistent autoregressive/quality/speed promotion. Docker8CPU32GiB/600s; outerqueue8CPU34GiB/660s includes cleanup. Preserve current Qwen lease, GPU6 excluded.'}
    sys.path.insert(0,str(PERF));from gpu_queue import validate
    validate(job)
    status=json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True,cwd=ROOT))
    assert status['sensing_error'] is None and not status['paused'] and not status['orphaned_jobs']
    assert label not in status['running']+status['pending'] and not (QUEUE/'jobs'/label).exists()
    current=[re.fullmatch(r'adk-qwen-32k-mirage-functional-shard(\d+)-native030-20261016-v2',s) for s in status['running']]
    current=[m for m in current if m]
    assert len(current)==1,'preserve live inference; re-audit if queue state changes'
    resources={'queue_status':status,'memory_available_kib':int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))),
               'artifact_free_bytes':shutil.disk_usage(ART).free,
               'containers':subprocess.check_output(['docker','ps','--format','{{.Names}} {{.Image}} {{.Ports}}'],text=True),
               'ports':subprocess.check_output(['ss','-ltn'],text=True)}
    assert resources['memory_available_kib']>(35<<20) and resources['artifact_free_bytes']>(10<<30)
    (PREP/'mpk_cpu/e2b_admission_v1/candidate_v4_admission_resources.json').write_text(json.dumps(resources,indent=2)+'\n')
    jobpath=PREP/(label+'_job.json');assert not jobpath.exists();jobpath.write_text(json.dumps(job,indent=2)+'\n')
    subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(jobpath)],check=True,capture_output=True,text=True,cwd=ROOT)
    ready=next(p for p in (QUEUE/'ready').glob('*.json') if json.loads(p.read_text())['label']==label)
    # Rename ONLY this new job; leave current shard/audit and unrelated jobs intact.
    ready.rename(ready.with_name('0-a30-'+current[0][1]+'-b-e2b-mpk-'+label+'.json'))
    receipt={'admitted':label,'running_preserved':status['running'],'source_pins':len(sources),
             'spec_sha256':sha(specpath),'GPU_uuid':spec['GPU_uuid'],'qualified':False,
             'inner_timeout_seconds':600,'queue_timeout_seconds':660,
             'scope':'Queued diagnostic after current Qwen shard and its audit; not a completed GPU result.'}
    (PREP/'mpk_cpu/e2b_admission_v1/candidate_v4_admission.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt))


if __name__=='__main__':main()
