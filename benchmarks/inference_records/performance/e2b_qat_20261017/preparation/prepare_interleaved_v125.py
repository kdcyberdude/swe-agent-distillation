"""Freeze the measured setup-admission fix without changing model or batches."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[5]
BASE=Path(__file__).resolve().parents[1]
PREP=BASE/'preparation/spec_mmap_interleaved_setup8_b128_w240_m120_v125'
ARTIFACT=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_spec_mmap_interleaved_setup8_b128_w240_m120_v125')


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n')


def main():
    prior=BASE/'preparation/spec_mmap_local2d_setup8_b128_w240_m120_v120'
    spec,job=[json.loads((prior/name).read_text()) for name in ['run_spec.json','job.json']]
    worker=ROOT/'benchmarks/training_perf/inference_adk_qat_run.py'
    tests=ROOT/'benchmarks/training_perf/test_inference_adk_qat_run.py'
    archived=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/job['label']/'sources'
    old=(archived/job['source_sha256'][str(worker)]).read_text()
    before="                 for rank, (tasks, batch) in enumerate(zip(groups, batches, strict=True))\n                 if tasks for slot in range(batch)]"
    after="                 for slot in range(max(batches))\n                 for rank, (tasks, batch) in enumerate(zip(groups, batches, strict=True))\n                 if tasks and slot < batch]"
    assert old.count(before)==1 and worker.read_text()==old.replace(before,after)
    assert all(Path(p) in [worker,tests] or sha(p)==digest for p,digest in job['source_sha256'].items())
    PREP.mkdir(exist_ok=False);ARTIFACT.mkdir(exist_ok=False)
    for name,digest in spec['prepared_sources_sha256'].items():
        source=Path(spec['prepared'])/name;assert sha(source)==digest
        target=ARTIFACT/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    config=json.loads((ARTIFACT/'run-config.json').read_text());config['port']=20725
    assert config['workspace_setup_slots']==8 and config['minutes']==6
    write(ARTIFACT/'run-config.json',config)
    spec.update(prepared=str(ARTIFACT),records=str(BASE/'runs_spec_mmap_interleaved_setup8_b128_w240_m120_v125'),
        prepared_sources_sha256={name:sha(ARTIFACT/name) for name in spec['prepared_sources_sha256']},
        user_policy=spec['user_policy']+' V125 changes only host submission order: lane0 on each populated replica, then lane1, etc. Preserve original per-lane task rotation, batch128x6, setup8, model, sampling, context, attention and observer. No new attention candidate installed.')
    write(PREP/'run_spec.json',spec)
    (PREP/'CPU.txt').write_text('23 passed in 0.24s\nCPU QAT campaign/readout regressions, including exact interleaved lane order, task rotations, heterogeneous batches and empty replicas.\n')
    decision=dict(reason='V120 same-window native gauges show mean running requests47/71/99/98/51/40 against128 per replica. Setup admission median waits54/57/97/142/208/231s by rank, with sequential rank-grouped submissions. Interleave submissions to expose all GPUs to setup earlier without increasing concurrent setup or changing tasks. Operation candidates V123/V124 passed numerical gates but did not consistently improve both architectures; do not install.',
        cost='All GPUs0-5 exclusive, GPU6 excluded;24CPU/188GiB container/208GiB queue,240warm+120measured,1200s outer. Bounded diagnostic before600s and independent quality qualification.',
        validation='Verify all source pins/6 mmap headers; report useful MFU, actual occupancy, prefill/sample/completed rates, setup waits, native acceptance, CPU/I-O, power, DRAM/PCIe, compaction and failures. Dynamic trajectories preclude a strict paired speedup claim.')
    write(PREP/'admission_decision.json',decision)
    for name in spec['prepared_sources_sha256']:
        target=PREP/'prepared_sources'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ARTIFACT/name,target)
    run=BASE/'runs_spec_mmap_local2d_setup8_b128_w240_m120_v120/20261018T034444Z-ce585455'
    paths=[Path(p) for p in job['source_sha256']]+[Path(__file__),PREP/'run_spec.json',PREP/'CPU.txt',PREP/'admission_decision.json',run/'host_and_acceptance_audit.json',run/'setup_admission_audit.json',run/'context_occupancy_audit.json']
    paths += [p for p in (PREP/'prepared_sources').rglob('*') if p.is_file()]
    job.update(label='adk-e2b-qat-spec-mmap-interleaved-setup8-b128-w240-m120-20261018-v125',source_sha256={str(p):sha(p) for p in paths},decision=decision['reason']+' '+decision['cost'])
    index=job['command'].index('--spec')+1;job['command'][index]=str(PREP/'run_spec.json')
    write(PREP/'job.json',job)
    print(PREP/'job.json')


if __name__=='__main__':main()
