"""Bind actual failed20 job to unchanged strict partial-capable CPU reader."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
read = lambda p:json.loads(Path(p).read_text())
sha = lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
ref = lambda p:dict(path=str(Path(p).absolute()),sha256=sha(p))


def write(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')


def main():
    assert os.sched_getaffinity(0) == {44} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
    began = time.monotonic();resource.setrlimit(resource.RLIMIT_AS,(128*2**20,128*2**20))
    cpu_path = HERE/'e2b-next-TRAIN20-readout-resume-20261008-preparation-v2.json'
    prep_path = HERE/'e2b-next-TRAIN20-resume-20261008-preparation-v2.json'
    ap_path = HERE/'e2b-next-TRAIN20-resume-20261008-admitted-plan-v2.json'
    mf_path = HERE/'e2b-next-TRAIN20-resume-20261008-manifest-v2.json'
    cpu,prep,ap,mf = [read(p) for p in (cpu_path,prep_path,ap_path,mf_path)]
    assert sha(cpu_path) == 'ab89d95b4bf620507674e58b2f074d049d967c3ac1ab3976e366b7258958c82e'
    assert cpu['operation'] is None and cpu['default_off'] and not cpu['dispatch_admitted']
    job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/mf['label']
    launch,receipt = read(job/'launch.json'),read(job/'receipt.json')
    assert receipt['exit_code'] == 1 and not receipt['timed_out'] and receipt['reason'] == 'completed'
    assert mf == read(job/'job.json') and sha(mf_path) == launch['job_sha256'] == sha(job/'job.json')
    assert mf['source_sha256'] == launch['source_sha256'] == {**ap['source_sha256'],str(ap_path):sha(ap_path)}
    assert all(ap['source_sha256'].get(p) == h for p,h in prep['source_sha256'].items())
    root_sources = {p:h for p,h in ap['source_sha256'].items() if p not in prep['source_sha256'] and p != str(prep_path)}
    assert ap['source_sha256'] == {**prep['source_sha256'],str(prep_path):sha(prep_path),**root_sources}
    operation = dict(preparation=ref(prep_path),admitted_plan=ref(ap_path),manifest=ref(mf_path),job=str(job),
        root_metadata={k:v for k,v in ap.items() if k not in prep},root_source_admission=ap['root_source_admission'],root_sources=root_sources)
    draft = copy.deepcopy(cpu);draft['operation'] = operation
    for path in (cpu_path,prep_path,ap_path,mf_path,Path(__file__),job/'receipt.json',job/'launch.json',
        HERE/'e2b-next-TRAIN20-failure-audit-resume-20261008-result-v1.json'):
        draft['source_sha256'][str(path)] = sha(path)
    draft['source_sha256'].update(ap['source_sha256'])
    draft['proposed_CPU_output'] = str(HERE/'e2b-next-TRAIN20-partial-readout-resume-20261008-result-v1.json')
    draft_path = HERE/'e2b-next-TRAIN20-partial-readout-actual-input-draft-resume-20261008-v1.json'
    write(draft_path,draft)
    manifest = dict(label='e2b_next_TRAIN20_partial_CPU_readout_resume_20261008_v1',kind='cpu',gpus=[],
        command=[str(ROOT/'benchmarks/.venv/bin/python'),cpu['reader'],'--run','--plan',
            str(HERE/'e2b-next-TRAIN20-partial-readout-admitted-plan-resume-20261008-v1.json'),'--output','{output}/readout-result.json'],
        cpu_threads=1,worker_threads=1,max_gpu_memory_mib={},max_ram_gib=2,timeout_seconds=150,environment={},
        default_off=True,dispatch_allowed=False,hold_reason='Root source/actualC1/CPU admission required',
        decision='Run unchanged strict partial-capable original reader on actual TRAIN20 C1. Qualify retained0/1 only through original episode/q/graph/reset/image/cleanup gates; retain2 indeterminate and3–5 pending. No replay, new actor, optimizer, K6 variance or automatic promotion.',
        source_sha256={**draft['source_sha256'],str(draft_path):sha(draft_path)})
    queue_path = HERE.parent/'gpu_queue.py'
    module_spec = importlib.util.spec_from_file_location('_TRAIN20_partial_CPU_queue_schema',queue_path)
    queue = importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(queue)
    queue.validate(manifest,verify_sources=False)
    manifest_path = HERE/'e2b-next-TRAIN20-partial-readout-manifest-preparation-resume-20261008-v1.json'
    write(manifest_path,manifest)
    print(json.dumps(dict(status='HELD_UNCHANGED_PARTIAL_READER_ACTUAL_C1_READY',draft=ref(draft_path),manifest=ref(manifest_path),
        frozen_reader=ref(cpu['reader']),source_pins=len(draft['source_sha256']),numeric_episode_or_archive_hashes=0,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,seconds=time.monotonic()-began)))


if __name__ == '__main__':main()
