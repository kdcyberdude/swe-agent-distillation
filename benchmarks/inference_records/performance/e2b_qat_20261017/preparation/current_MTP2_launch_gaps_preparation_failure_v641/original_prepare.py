"""Reuse the process-scoped CUDA-gap reader on the valid MTP2 node trace."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
CODE=ROOT/'benchmarks/training_perf'
PREP=HERE/'current_MTP2_launch_gaps_v640'


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):
    with path.open('x') as stream:stream.write(json.dumps(value,indent=2)+'\n')


if __name__=='__main__':
    os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    os.sched_setscheduler(0,os.SCHED_IDLE,os.sched_param(0))
    resource.setrlimit(resource.RLIMIT_AS,(768*2**20,768*2**20))
    sys.path.insert(0,str(CODE))
    import gpu_queue as queue
    nodepath=HERE/'native_MTP2_graphnode_nsys5_fd_v608/node_profile_v611.json'
    closedpath=nodepath.with_name('closed_diagnostic_v608.json')
    nodes=json.loads(nodepath.read_text());closed=json.loads(closedpath.read_text())
    assert nodes['passed'] and closed['diagnostic_only'] and closed['original_whole_window_work_valid']
    assert not closed['performance_qualified'] and not closed['quality_qualified']
    database=Path(nodes['database'])
    assert database.stat().st_size==nodes['bytes'] and sha(database)==nodes['sha256']
    assert {row['uuid'] for row in nodes['per_gpu']}=={uuid.removeprefix('GPU-') for uuid in queue.UUIDS.values() if uuid!=queue.EXCLUDED_UUID}
    PREP.mkdir()
    command=[sys.executable,'-B','-m','unittest','-v','test_inference_adk_qat_nsys_gaps']
    env=dict(os.environ,PYTHONPATH=str(CODE),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    result=subprocess.run(command,cwd=ROOT,env=env,capture_output=True,text=True,timeout=30)
    with (PREP/'CPU_tests.txt').open('x') as stream:stream.write(result.stdout+result.stderr)
    result.check_returncode();assert 'Ran 4 tests' in result.stderr
    decision=('Reuse the unchanged process-scoped union-gap analyzer on the independently valid '
        'five-second MTP2 measurement-window node capture. The eight-warp prefill operation is '
        'slower and the q3 model witness is prepared separately. Quantify whether late host '
        'submission is a plausible next target before changing server thread/affinity settings. '
        'CPU1/2GiB/150s; SQLite read-only, no GPU, weights, Docker, new capture or acting model. '
        'Include kernels/copies/memsets and graph nodes, process-scoped runtime correlations, '
        'edge clipping, graph-internal gaps and ambiguous/unmatched/invalid-clock pairs. '
        'Only pre-API-start time can be assigned to late submission; it does not distinguish '
        'CPU compute/scheduling/I/O or intentional dependencies and is not an achievable speedup. '
        'After terminal execution independently compare the exact capture identity, UUID set '
        'and activity union to the existing node report within a predeclared1microsecond '
        'floating-time tolerance. Preserve full output and failures. No performance/quality '
        'promotion, six-GPU serving successor, precision change or goal completion.')
    contract=dict(decision=decision,database=str(database),database_bytes=nodes['bytes'],
        database_sha256=nodes['sha256'],node_report=str(nodepath),node_report_sha256=sha(nodepath),
        valid_profile_closure=str(closedpath),valid_profile_closure_sha256=sha(closedpath),
        expected_capture_interval_ns=nodes['capture_interval_ns'],activity_union_tolerance_us=1.,
        expected_UUIDs=sorted(row['uuid'] for row in nodes['per_gpu']),CPU_regressions=4,
        original_analysis_sources_unchanged=True)
    write(PREP/'contract.json',contract)
    sources=[Path(__file__),CODE/'inference_adk_qat_nsys_gaps.py',CODE/'inference_adk_qat_launch_gaps.py',
             CODE/'test_inference_adk_qat_nsys_gaps.py',nodepath,closedpath,PREP/'contract.json',PREP/'CPU_tests.txt']
    job=dict(label='adk-e2b-qat-current-MTP2-launch-gaps-CPU-20261020-v640',kind='cpu',gpus=[],
        cpu_threads=1,worker_threads=1,max_ram_gib=2,timeout_seconds=150,
        source_sha256={str(path):sha(path) for path in sources},runtime_inputs_sha256={str(database):nodes['sha256']},
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(CODE/'inference_adk_qat_nsys_gaps.py'),
                 '--database',str(database),'--output','{output}'],decision=decision)
    queue.validate(job);write(PREP/'CPU_job.json',job)
    write(PREP/'resource_snapshot.json',dict(utc=datetime.now(timezone.utc).isoformat(),
        queue=json.loads((queue.DEFAULT_QUEUE/'status.json').read_text()),
        memory=[line for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')],
        CPU_affinity=sorted(os.sched_getaffinity(0)),CUDA_devices_requested=False))
    print(json.dumps(dict(prepared=True,CPU_tests=4,source_pins=len(sources),database_bytes=nodes['bytes'],GPU_admitted=False)))
