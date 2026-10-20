"""Independently bind the terminal launch-gap output to the validated node capture."""
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import signal

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
PREP=HERE/'current_MTP2_launch_gaps_v640'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


if __name__=='__main__':
    os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    os.sched_setscheduler(0,os.SCHED_IDLE,os.sched_param(0))
    resource.setrlimit(resource.RLIMIT_AS,(768*2**20,768*2**20));signal.alarm(45)
    manifest=read(PREP/'CPU_job.json')
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/manifest['label']
    assert read(job/'job.json')==manifest
    receipt=read(job/'receipt.json')
    assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
    assert not receipt.get('resource_violation') and not manifest['gpus']
    for path,digest in manifest['source_sha256'].items():
        assert sha(path)==sha(job/'sources'/digest)==digest,path
    contract=read(PREP/'contract.json');database=Path(contract['database'])
    assert sha(database)==contract['database_sha256'] and database.stat().st_size==contract['database_bytes']
    nodepath=Path(contract['node_report']);closedpath=Path(contract['valid_profile_closure'])
    assert sha(nodepath)==contract['node_report_sha256'] and sha(closedpath)==contract['valid_profile_closure_sha256']
    nodes=read(nodepath);closed=read(closedpath)
    assert nodes['passed'] and closed['diagnostic_only'] and closed['original_whole_window_work_valid']
    assert not closed['performance_qualified'] and not closed['quality_qualified']
    result=read(job/'worker/readout.json')
    assert result['sha256']==nodes['sha256']==contract['database_sha256']
    assert result['bytes']==nodes['bytes']==contract['database_bytes']
    for name in ('capture_details','capture_clocks','capture_interval_ns'):
        assert result[name]==nodes[name]
    assert result['capture_interval_ns']==contract['expected_capture_interval_ns']
    original={row['uuid']:row for row in nodes['per_gpu']}
    measured={row['uuid']:row for row in result['per_gpu']}
    assert len(measured)==len(result['per_gpu'])==6 and set(measured)==set(original)==set(contract['expected_UUIDs'])
    duration_us=(result['capture_interval_ns'][1]-result['capture_interval_ns'][0])/1000
    tolerance=contract['activity_union_tolerance_us'];assert tolerance==1.
    rows=[]
    for uuid,row in measured.items():
        before=original[uuid]
        assert row['device']==before['device'] and not row['activity_tables'].get('CUPTI_ACTIVITY_KIND_GRAPH_TRACE',0)
        assert math.isclose(row['activity_union_us'],before['activity_union_ms']*1000,rel_tol=0,abs_tol=tolerance)
        assert 0<=row['submission_late_us']<=row['gap_us']<=row['span_us']<=duration_us+tolerance
        assert math.isclose(row['activity_union_us']+row['gap_us'],row['span_us'],rel_tol=0,abs_tol=tolerance)
        rows.append(dict(uuid=uuid,device=row['device'],activity_count=row['activity_count'],
            activity_union_percent_capture=100*row['activity_union_us']/duration_us,
            within_span_gap_ms=row['gap_us']/1000,
            pre_API_submission_late_ms=row['submission_late_us']/1000,
            pre_API_submission_late_percent_capture=100*row['submission_late_us']/duration_us,
            matched_activity_fraction=row['matched_activity_fraction'],
            invalid_launch_clock_pairs=row['invalid_launch_clock_pairs'],
            unclassified_gap_ms=(row['gap_us']-row['submission_late_us'])/1000))
    spec=importlib.util.spec_from_file_location('archive',HERE/'retain_closed_setup_v490.py')
    archive=importlib.util.module_from_spec(spec);spec.loader.exec_module(archive)
    retained=archive.retain(manifest['label'],'runs_current_MTP2_launch_gaps_CPU_v640')
    report=dict(passed=True,receipt=receipt,source_pins_verified=len(manifest['source_sha256']),
        database_sha256=nodes['sha256'],capture_interval_ns=result['capture_interval_ns'],
        activity_unions_match_original_nodes=True,activity_union_tolerance_us=tolerance,
        per_gpu=sorted(rows,key=lambda row:row['device']),retention=retained,
        closure_source_sha256=sha(Path(__file__)),diagnostic_only=True,
        performance_qualified=False,quality_qualified=False,
        scope='Same validated measurement-window node capture and exact six UUIDs. All recorded '
              'kernel/copy/memset unions match the original independent node inventory. Leading '
              'and trailing capture edges are excluded from gaps. Only unambiguous matching '
              'process-scoped launch API start times can bound pre-submission intervals. '
              'These are profiler-affected diagnostic observations, not recoverable CPU time, '
              'a whole-window bottleneck, unprofiled speedup or achievable MFU. No GPU successor.')
    with (PREP/'closed_readout_v642.json').open('x') as stream:stream.write(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
