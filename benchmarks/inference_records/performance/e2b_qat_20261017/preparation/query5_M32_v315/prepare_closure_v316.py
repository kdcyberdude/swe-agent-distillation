"""Freeze the bounded CPU closure only after both real operation attempts close."""
import ast
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[5]
BASE=HERE.parents[1]
CODE=ROOT/'benchmarks/training_perf'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


if __name__=='__main__':
    pins={}
    for arch in ('sm120','sm89'):
        path=HERE/f'{arch}_job.json';job=json.loads(path.read_text())
        queue=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/job['label']
        assert (queue/'receipt.json').exists()
        assert all(sha(Path(p))==d for p,d in job['source_sha256'].items())
        pins.update(job['source_sha256']);pins[str(path)]=sha(path)
        pins[str(queue/'receipt.json')]=sha(queue/'receipt.json')
    adk=HERE.parent/'mtp4_M32_mem95_state15_v312'
    paths=[Path(__file__),HERE.parent/'close_query5_v316.py',CODE/'inference_adk_qat_query5_closure.py',
        HERE.parent/'close_native_screens_v240.py',HERE.parent/'close_mtp4_positions_v280.py',
        adk/'closure_job_v313.json',adk/'closed_audit.json',adk/'per_gpu_work_v314.json']
    for path in paths:
        if path.suffix=='.py':ast.parse(path.read_text())
        pins[str(path)]=sha(path)
    # The worker is mounted at /audit.py: ensure top-level path setup needs no project parents.
    body=(HERE.parent/'close_query5_v316.py').read_text()
    namespace=dict(__file__='/audit.py',__name__='CPU_source_fixture')
    exec(compile(body,'/audit.py','exec'),namespace)
    assert callable(namespace['numeric_worker'])
    recipe=dict(label='adk-e2b-qat-query5-M32-independent-closure-CPU-20261018-v316',kind='cpu',gpus=[],
        cpu_threads=1,worker_threads=1,max_ram_gib=5,timeout_seconds=900,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(CODE/'inference_adk_qat_query5_closure.py'),
            '--output','{output}'],source_sha256=pins,
        decision='Both actual operation attempts are terminal. First retain both complete/partial GPU queue/source/worker/JSON outcomes, then export sampled BF16 outputs read-only with SHA/size and unchanged original metadata; FP64 references stay on Alex. Recompute fresh CPU FP64 from the original represented BF16 capture inside the pinned image with no GPU devices; rederive all original error gates, bit diagnostics and10-sample timing medians. Preserve CPU313 ADK queue/source/reports.1CPU/5GiB host/900s total;1CPU/4GiB/300s per inner CPU worker. No inference, source/precision/tolerance change, result relabeling, serving/task-accuracy or MFU qualification.')
    import sys
    sys.path.insert(0,str(CODE))
    from gpu_queue import validate
    validate(recipe)
    with (HERE/'closure_job_v316.json').open('x') as stream:
        stream.write(json.dumps(recipe,indent=2)+'\n')
    print(json.dumps(dict(source_only=True,enqueued=False,source_pins=len(pins))))
