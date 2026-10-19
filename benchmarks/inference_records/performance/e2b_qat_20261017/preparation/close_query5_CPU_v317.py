"""Preserve the completed independent CPU316 queue, sources and reports."""
import json
from pathlib import Path
import resource
import runpy

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
BASE=HERE.parent


if __name__=='__main__':
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    helper=runpy.run_path(str(HERE/'close_mtp4_positions_v280.py'))
    read,sha,copy=(helper[n] for n in ('read','sha','copy'))
    prep=HERE/'query5_M32_v315'
    manifest=read(prep/'closure_job_v316.json')
    queue=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/manifest['label']
    receipt,launch=read(queue/'receipt.json'),read(queue/'launch.json')
    assert receipt['exit_code']==0 and not receipt['timed_out']
    assert read(queue/'job.json')==manifest and launch['source_sha256']==manifest['source_sha256']
    record=BASE/'runs_query5_closure_CPU_v316'
    record.mkdir(exist_ok=True)
    files=[]
    pairs=[(queue/n,record/n) for n in ('job.json','launch.json','receipt.json','log.txt')]
    pairs += [(p,record/'source_snapshots'/p.relative_to(queue/'sources')) for p in (queue/'sources').rglob('*') if p.is_file()]
    pairs += [(p,record/'worker'/p.relative_to(queue/'worker')) for p in (queue/'worker').rglob('*') if p.is_file()]
    pairs += [(prep/'closed_audit_v316.json',record/'closed_audit_v316.json')]
    for source,target in pairs:
        copy(source,target)
        files.append(dict(source=str(source),copy=str(target),bytes=source.stat().st_size,sha256=sha(target)))
    assert all(sha(queue/'sources'/digest)==digest and sha(Path(path))==digest for path,digest in manifest['source_sha256'].items())
    closed=read(prep/'closed_audit_v316.json')
    assert closed['operation_gate_passed'] and len(closed['per_architecture'])==2
    assert all(r['operation_gate_passed'] and len(r['numerical_CPU']['cases'])==9
        and not r['numerical_CPU']['CUDA_initialized'] for r in closed['per_architecture'])
    result=dict(passed=True,source_pins_verified=len(manifest['source_sha256']),files=files,
        original_receipt=receipt,closure_source_sha256=sha(Path(__file__)),
        scope='Complete CPU316 queue/source/worker/report retention with SHA readback. Original operation and negative4090 timing outcomes unchanged. No serving, task-accuracy or MFU promotion.')
    with (record/'retention_audit_v317.json').open('x') as stream:
        stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=True,source_pins=len(manifest['source_sha256']),files=len(files))))
