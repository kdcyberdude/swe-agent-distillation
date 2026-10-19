"""Retain both successful and failed executor witnesses without hiding mismatches."""
import hashlib
import json
from pathlib import Path
import shutil

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[5]
BASE=HERE.parents[1]
RUNTIME=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_executor_native_v188')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')


if __name__=='__main__':
    for arch in ('sm120','sm89'):
        planned=read(HERE/(arch+'_job.json'));job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/planned['label']
        manifest,launch,receipt=[read(job/n) for n in ('job.json','launch.json','receipt.json')]
        assert planned==manifest and launch['source_sha256']==manifest['source_sha256'] and not receipt['timed_out']
        assert all(sha(job/'sources'/h)==h for h in manifest['source_sha256'].values())
        spec=read(HERE/(arch+'_spec.json'));results=Path(spec['work'])/'results'
        result=read(results/'results.json');assert result['GPU_UUID']==launch['uuids'][0]
        assert result['matched_cases']==5 and result['passed']==all(result['emitted_ID_and_stop_equality'])
        assert (receipt['exit_code']==0)==result['passed']
        record=BASE/('runs_executor_native_'+arch+'_v188');record.mkdir(exist_ok=False)
        for name in ('job.json','launch.json','receipt.json','log.txt'):shutil.copyfile(job/name,record/name)
        shutil.copytree(job/'sources',record/'source_snapshots');shutil.copytree(job/'worker',record/'worker')
        shutil.copytree(results,record/'results')
        divergence=[]
        for a,b in zip(result['control']['responses'],result['candidate']['responses'],strict=True):
            aa,bb=a['output_token_ids'],b['output_token_ids']
            divergence.append(dict(case=a['case'],emitted_ID_equality=aa==bb,
                first_token_difference=next((i for i,(x,y) in enumerate(zip(aa,bb)) if x!=y),None),
                control_cached_tokens=a['cached_tokens'],candidate_cached_tokens=b['cached_tokens']))
        audit=dict(passed=result['passed'],matched_cases=5,emitted_ID_and_stop_equality=result['emitted_ID_and_stop_equality'],
            source_pins_verified=len(manifest['source_sha256']),GPU_UUID=result['GPU_UUID'],divergence=divergence,
            exit_code=receipt['exit_code'],whole_job_seconds=receipt['wall_seconds'],promoted=False,
            task_quality_qualified=False,sustained_MFU_qualified=False,
            scope='NativeV2 mp/uni model comparison only. Both greedy/sample results and all failed outputs retained. No full-DP6 performance or task-quality promotion.')
        write(record/'closed_audit.json',audit)
        files={str(p.relative_to(record)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(record.rglob('*')) if p.is_file()}
        write(record/'retention_manifest.json',dict(files=files))
        mirror=RUNTIME/('retained_'+arch);shutil.copytree(record,mirror)
        assert all((mirror/p).stat().st_size==r['bytes'] and sha(mirror/p)==r['sha256'] for p,r in files.items())
        print(arch,json.dumps(audit))
