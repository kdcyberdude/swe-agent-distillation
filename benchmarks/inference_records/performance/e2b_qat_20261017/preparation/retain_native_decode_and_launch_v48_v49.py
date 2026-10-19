"""Close unchanged native decode and saved-trace diagnostics."""
import hashlib,json,shutil
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[3]
QUEUE=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def retain(label,target):
    job=QUEUE/label;manifest,launch,receipt=[read(job/n) for n in ('job.json','launch.json','receipt.json')]
    assert receipt['exit_code']==0 and not receipt['timed_out']
    assert manifest['source_sha256']==launch['source_sha256']
    assert all(sha(job/'sources'/h)==h for h in manifest['source_sha256'].values())
    target.mkdir(parents=True,exist_ok=False)
    for n in ('job.json','launch.json','receipt.json','log.txt'):shutil.copyfile(job/n,target/n)
    shutil.copytree(job/'sources',target/'source_snapshots');shutil.copytree(job/'worker',target/'worker')
    return job,dict(source_pins_verified=len(manifest['source_sha256']),whole_job_seconds=receipt['wall_seconds'])
rows=[]
for arch in ('sm120','sm89'):
    label=f'adk-e2b-qat-paged-decode-native3d-vs2d-b128-{arch}-20261017-v48'
    target=BASE/'runs_decode_native_3d_2d_v48'/arch;job,audit=retain(label,target)
    spec=read(BASE/'preparation/native_decode_3d_2d_v48'/f'{arch}_spec.json');raw=Path(spec['work'])/'results'
    r=read(raw/'results.json');assert r['passed'] and r['batch']==128 and len(r['cases'])==2
    for n in ('results.json','cases.jsonl','device_identity.json'):shutil.copyfile(raw/n,target/n)
    cases=[]
    for c in r['cases']:
        assert all(c['errors'][m][b]['passed'] for m in ('eager','cuda_graph') for b in ('native','native_2d'))
        cases.append(dict(name=c['name'],medians=c['medians'],native_over_2d={s:c['medians']['cuda_graph']['native'][s]/c['medians']['cuda_graph']['native_2d'][s] for s in ('warm','evicted_256MiB')},FP64_passed=True,candidate_native_RMS=c['errors']['cuda_graph']['candidate_to_native']['normalized_RMS_error']))
    audit.update(arch=arch,raw_results=str(raw),results_sha256=sha(raw/'results.json'),cases=cases,scope=r['scope'],independent_tensor_error_recompute=False)
    (target/'closed_audit.json').write_text(json.dumps(audit,indent=2)+'\n');rows.append(audit)
(BASE/'preparation/native_decode_3d_2d_v48/readout.json').write_text(json.dumps(dict(attempts=rows,decision='Local2D is faster on both architectures and all operation FP64 gates pass. Global2D is slower on5090 and only2% faster on4090; retain native global path. Authentic32K inputs and full-model integration/quality are still required before a local2D promotion.'),indent=2)+'\n')
label='adk-e2b-qat-native-v40-launch-correlation-readout-CPU-20261017-v49';target=BASE/'runs_launch_gap_v49';job,audit=retain(label,target)
r=read(job/'worker/readout.json');audit.update(scope=r['scope'],per_gpu=r['per_gpu'])
(target/'closed_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
shutil.copyfile(job/'worker/readout.json',BASE/'preparation/launch_gap_v49_readout.json')
print(json.dumps([dict(arch=r['arch'],sources=r['source_pins_verified'],seconds=r['whole_job_seconds']) for r in rows]));print('CPU traces audited',len(r['per_gpu']))
