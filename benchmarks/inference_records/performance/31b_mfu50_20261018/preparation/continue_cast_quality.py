"""Finite local coordination of the remaining original1501-case quality gate.

One bounded FIFO job at a time, independent audit before every successor,
no failed-response retries, no hardware changes and no external notifications.
"""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
import time

from prepare_partition import ROOT,HERE,PERF,sha
from cast_quality_coverage import coverage

PATTERN=re.compile(r'adk-31b-cast-quality-shard(\d+)-offset(\d+)-20261018-(v\d+)')
RUNTIME=Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018')


def verify_dispatcher(state,proc=Path('/proc'),now=None):
    now=now or datetime.datetime.now(datetime.timezone.utc)
    age=(now-datetime.datetime.fromisoformat(state['utc'])).total_seconds()
    path=proc/str(state['daemon_pid'])/'cmdline'
    argv=path.read_bytes().decode(errors='replace').split('\0') if path.exists() else []
    if not -2<=age<=30 or 'run' not in argv or not any(Path(a).name=='gpu_queue.py' for a in argv if a):
        raise ValueError('Require a fresh status from the actual live shared queue dispatcher')


def selection(proof,plan):
    n=proof['independently_qualified_cases']
    if (proof['native_correct_candidate_incorrect'] or proof['first_responses_observed']!=n
            or proof['remaining_cases']!=1501-n):
        raise ValueError('Stop after loss or unqualified first responses; never rerun them')
    if proof['full_quality_qualified']:
        if n!=1501 or proof['qualified_original_correct_cases']!=1458 or proof['remaining_cases']:
            raise ValueError('Full-quality status does not satisfy all original obligations')
        return None
    flattened=[(i,j,row) for i,group in enumerate(plan['proposed_shards']) for j,row in enumerate(group['cases'])]
    if len(flattened)!=1501 or not 0<=n<1501:
        raise ValueError('Preserve every original fixed case')
    group,offset,row=flattened[n]
    if proof['next_unqualified_case']!=dict(dataset=row['dataset'],zero_based_dataset_index=row['zero_based_dataset_index']):
        raise ValueError('Require the exact qualified canonical prefix before continuation')
    return group,offset


def run(output,max_seconds):
    with (RUNTIME/'cast_quality_finite.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return coordinate(output,max_seconds)


def coordinate(output,max_seconds):
    output.mkdir(parents=True,exist_ok=False)
    began=time.monotonic();status_path=output/'status.json';last=None
    def record(state,**details):
        nonlocal last
        payload=dict(state=state,**details);signature=json.dumps(payload,sort_keys=True)
        row=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),pid=os.getpid(),elapsed_seconds=time.monotonic()-began,**payload)
        temp=output/'status.tmp';temp.write_text(json.dumps(row,indent=2)+'\n');temp.replace(status_path)
        if signature!=last:
            with (output/'events.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True);last=signature
    sources=[Path(__file__).resolve(),HERE/'prepare_cast_quality.py',HERE/'audit_cast_quality.py',HERE/'cast_quality_coverage.py']
    pins={str(p):sha(p) for p in sources}
    archive=output/'sources';archive.mkdir(exist_ok=True)
    for p in sources:
        target=archive/pins[str(p)]
        if not target.exists():target.write_bytes(p.read_bytes())
    (output/'source_pins.json').write_text(json.dumps(pins,indent=2)+'\n')
    plan_path=HERE/'cast_full_quality_partition_CPU_v2.json';plan=json.loads(plan_path.read_text());plan_sha=sha(plan_path)
    job_root=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'
    def command(arguments):
        remaining=max_seconds-(time.monotonic()-began)
        result=subprocess.run([sys.executable,'-B',*map(str,arguments)],cwd=ROOT,text=True,capture_output=True,timeout=max(.1,min(900,remaining)))
        if result.returncode:
            raise RuntimeError('Coordinator child failed: '+result.stderr[-3000:]+result.stdout[-1000:])
        return result.stdout
    record('started',scope='Original1501/all1458 only; one bounded FIFO job after independent audit',max_seconds=max_seconds)
    try:
        while time.monotonic()-began<max_seconds:
            if any(sha(Path(p))!=digest for p,digest in pins.items()) or sha(plan_path)!=plan_sha:
                raise ValueError('Coordination source or canonical partition changed')
            # Audit only actual terminal receipts, never an expired observation.
            for job in sorted(job_root.glob('adk-31b-cast-quality-shard*-20261018-v*')):
                match=PATTERN.fullmatch(job.name)
                if not match or not (job/'receipt.json').exists():continue
                group,offset,version=int(match[1]),int(match[2]),match[3]
                audit=HERE/f'cast_quality_shard{group:02d}_offset{offset:03d}_closed_audit_{version}.json'
                if not audit.exists():
                    record('auditing_closed_job',label=job.name)
                    command([HERE/'audit_cast_quality.py','--shard',group,'--offset',offset,'--version',version])
                    result=json.loads(audit.read_text())
                    if not result.get('completed_segment_no_loss_qualified',result['shard_no_loss_qualified']):
                        raise ValueError('Closed job failed independent qualification: '+job.name)
            proof=coverage();next_case=selection(proof,plan)
            temp=output/'coverage.tmp';temp.write_text(json.dumps(proof,indent=2)+'\n');temp.replace(output/'latest_coverage.json')
            if next_case is None:
                destination=HERE/'cast_quality_coverage_complete_v1.json'
                if destination.exists():assert json.loads(destination.read_text())==proof
                else:destination.write_text(json.dumps(proof,indent=2)+'\n')
                record('complete',independently_qualified_cases=1501,qualified_original_correct_cases=1458,
                       coverage=str(destination),coverage_sha256=sha(destination));return
            state=json.loads(command([PERF/'gpu_queue.py','status']))
            verify_dispatcher(state)
            if state['sensing_error'] or state['orphaned_jobs']:
                raise ValueError('Shared queue requires review: sensing error or orphaned work')
            active=[label for label in state['running']+state['pending'] if PATTERN.fullmatch(label)]
            if len(active)>1:raise ValueError('More than one full-quality job is active')
            if active:
                record('waiting_for_owned_job',label=active[0],running=active[0] in state['running'],independently_qualified_cases=proof['independently_qualified_cases'])
            elif state['paused']:
                record('respecting_shared_pause',independently_qualified_cases=proof['independently_qualified_cases'])
            else:
                if os.statvfs('/alex').f_flag&os.ST_RDONLY:raise ValueError('Artifact storage is read-only')
                group,offset=next_case
                label=f'adk-31b-cast-quality-shard{group:02d}-offset{offset:03d}-20261018-v5'
                if (job_root/label).exists():raise ValueError('Never retry an existing label or first response: '+label)
                record('admitting_next_fixed_suffix',label=label,independently_qualified_cases=proof['independently_qualified_cases'])
                command([HERE/'prepare_cast_quality.py','--shard',group,'--offset',offset,'--version','v5','--admit'])
            time.sleep(20)
        record('admission_budget_exhausted',scope='Any queued/running worker remains owned by the shared queue; no worker was stopped')
    except Exception as error:
        record('stopped_for_review',error=type(error).__name__+': '+str(error),scope='No worker reset, retry, regrading or settings change performed')
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--max-seconds',type=int,default=28800);args=parser.parse_args()
    if not 1<=args.max_seconds<=28800:parser.error('Finite coordination bound must be1..28800seconds')
    # Coordination and readout use CPU only; Docker graders have their own bounds.
    resource.setrlimit(resource.RLIMIT_AS,(4*2**30,4*2**30))
    resource.setrlimit(resource.RLIMIT_CPU,(1800,1800))
    run(args.output,args.max_seconds)
