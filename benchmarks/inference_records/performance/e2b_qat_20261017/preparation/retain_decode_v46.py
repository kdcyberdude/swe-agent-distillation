"""Retain closed operation attempts and correct their native-path scope."""
import hashlib,json,shutil
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]
ROOT=BASE.parents[3]
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
report=[]
for arch in ('sm120','sm89'):
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/f'adk-e2b-qat-paged-decode-tensorcore-window-b128-{arch}-20261017-v46'
    manifest,launch,receipt=[read(job/n) for n in ('job.json','launch.json','receipt.json')]
    assert not receipt['timed_out'] and receipt['exit_code']==(0 if arch=='sm120' else 1)
    assert manifest['source_sha256']==launch['source_sha256']
    assert all(sha(job/'sources'/h)==h for h in manifest['source_sha256'].values())
    target=BASE/'runs_decode_tensorcore_operation_v46'/arch
    target.mkdir(parents=True,exist_ok=False)
    for name in ('job.json','launch.json','receipt.json','log.txt'):shutil.copyfile(job/name,target/name)
    shutil.copytree(job/'sources',target/'source_snapshots')
    shutil.copytree(job/'worker',target/'worker')
    spec=read(BASE/'preparation/decode_tensorcore_window_v46'/f'{arch}_spec.json')
    raw=Path(spec['work'])/'results';result=read(raw/'results.json')
    assert result['passed']==(arch=='sm120') and result['operation']=='decode' and result['batch']==128
    for name in ('results.json','cases.jsonl','device_identity.json'):shutil.copyfile(raw/name,target/name)
    rows=[]
    for case in result['cases']:
        assert all(case['errors'][mode]['native']['passed'] for mode in ('eager','cuda_graph'))
        rows.append(dict(name=case['name'],passed=case['passed'],medians=case['medians'],
            candidate_max_excess={m:case['errors'][m]['flashinfer']['normalized_max_excess_over_BF16_rounding'] for m in ()}))
    scope='Native comparator was the 2D Triton kernel: the retained call omitted all optional 3D scratch/threshold parameters. Original result text saying Triton3D was incorrect. Production metadata supplies these parameters and selects 3D at decode batch<=128. Operation FP64 checks remain valid, including the SM89 global candidate failure. These timings cannot qualify a replacement of the production3D path. No full-model promotion.'
    audit=dict(source_pins_verified=len(manifest['source_sha256']),raw_results=str(raw),results_sha256=sha(raw/'results.json'),exit_code=receipt['exit_code'],whole_job_seconds=receipt['wall_seconds'],passed=result['passed'],cases=rows,scope_erratum=scope)
    (target/'closed_audit.json').write_text(json.dumps(audit,indent=2)+'\n');report.append(dict(arch=arch,**audit))
(BASE/'preparation/decode_tensorcore_window_v46/readout.json').write_text(json.dumps(dict(attempts=report,decision='No whole-model promotion: global SM89 FP64 outlier fails the unchanged gate; local cold graph timing is tied/slower versus2D. First measure actual native3D versus2D before choosing a kernel replacement.'),indent=2)+'\n')
(BASE/'preparation/decode_path_scope_erratum_v48.json').write_text(json.dumps(dict(affected_versions=[44,46],correction=scope,installed_selector_source=str(BASE/'preparation/native_decode_selector_v48.txt'),selector_sha256=sha(BASE/'preparation/native_decode_selector_v48.txt'),production_threshold=128,production_segments=16,original_receipts_preserved=True),indent=2)+'\n')
print(json.dumps([{k:r[k] for k in ('arch','exit_code','whole_job_seconds','passed','source_pins_verified')} for r in report]))
