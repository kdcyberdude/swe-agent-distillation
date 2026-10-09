"""Default-off exact metadata-schema join; preserve the signed root assessment."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import resource
import sys

import sft31_row_only_cached6_isolated_perf_readout_resume_20261009_v2 as r

SOURCE=r.HERE/'sft31-row-only-cached6-isolated-perf-resume-20261009-root-isolation-assessment-v1.json'
SOURCE_SHA='2734bfb195d56bb9753bd0fd2c20ad47fcd4d731e7375571d2785560e164efef'
OUTPUT=r.HERE/(r.STEM+'root-isolation-schema-join-'+r.VERSION+'.json')


def prepare():
    r.require(sorted(os.sched_getaffinity(0))==[44] and not os.environ.get('CUDA_VISIBLE_DEVICES'), 'CPU44 metadata only')
    r.require(r.sha(SOURCE)==SOURCE_SHA, 'Signed root assessment remains unchanged')
    v=r.read(SOURCE)
    r.require(v['schema']=='sft31_isolated_perf_root_host_assessment_v1'
        and v['job_label']==r.PAIR.name and v['both_complete_child_intervals_covered'] is True
        and v['isolation_supported_for_declared_local_work'] is True and v['known_substantial_contention_violations']==[], 'Exact signed root observations')
    r.require(all(v[k] is False for k in ('competing_GPU_experiments_observed','competing_host_archive_or_model_hashing_observed',
        'competing_CPU_tensor_math_or_storage_replays_observed','local_browser_or_render_jobs_observed'))
        and v['no_duration_subtraction'] is True, 'No observed competing heavy local work; no subtraction')
    keys=('actual_outer_receipt','actual_outer_launch','actual_job','admitted_plan','manifest',
        'ownership_and_admission_evidence','watcher_initially_stopped','watcher_deferral_guard_resume','root_compact_activity')
    evidence=[dict(path=str(SOURCE),sha256=SOURCE_SHA),* [v[k] for k in keys]]
    r.require(all(set(p)=={'path','sha256'} and Path(p['path']).stat().st_size<=2*2**20
        and r.sha(p['path'])==p['sha256'] for p in evidence), 'Compact actual signed metadata pins')
    operation=dict(job=str(r.PAIR),admitted_plan=v['admitted_plan']['path'],manifest=v['manifest']['path'])
    r.require(operation['admitted_plan']==str(r.gpu.AP) and Path(v['actual_job']['path'])==r.PAIR/'job.json', 'Exact new operation path')
    receipt=r.read(v['actual_outer_receipt']['path']);launch=r.read(v['actual_outer_launch']['path']);plan=r.read(r.gpu.AP)
    start,end=v['quiet_window_start_utc'],v['quiet_window_end_utc']
    r.require(datetime.fromisoformat(start)<=datetime.fromisoformat(launch['started_utc'])
        <datetime.fromisoformat(receipt['finished_utc'])<=datetime.fromisoformat(end), 'Actual outer receipt covered')
    intervals={arm:{k:v['child_intervals'][arm][k] for k in ('started_utc','finished_utc')} for arm in r.ARMS}
    for arm in r.ARMS:
        child=r.read(r.PAIR/'worker'/arm/'receipt.json')
        r.require(v['child_intervals'][arm]['exit_code']==child['exit_code']==0
            and intervals[arm]=={k:child[k] for k in intervals[arm]}, 'Exact observed child clocks/C0')
    value=dict(schema='sft31_isolated_cached6_host_isolation_assessment_v1',created_utc=datetime.now(timezone.utc).isoformat(),
        operation=operation,outer_receipt=v['actual_outer_receipt'],GPU_UUIDs=plan['GPU_UUIDs'],
        quiet_window=dict(started_utc=start,finished_utc=end),child_intervals=intervals,
        no_competing_GPU_jobs=True,no_competing_heavy_host_work=True,watcher_refresh_deferred=True,
        no_duration_subtraction=True,violations=[],evidence=evidence,
        signed_assessment_preserved=dict(path=str(SOURCE),sha256=SOURCE_SHA),
        disclosed_compact_activity=dict(agent_observations=v['agent_observations'],metadata_scope=v['metadata_scope'],
            root_and_watcher_metadata_operations_observed=v['root_and_watcher_metadata_operations_observed']),
        qualification_limit=v['qualification_limit'],source_and_lease_joins_pending_independent_reader=True,
        derivation='Exact schema projection of signed root observed-local-work assessment. Negative competing-work observations and declared support map to reader booleans; clocks/operation/pins remain exact. No assertion of total OS/graphics/thermal silence. Watcher deferral is the signed no-dashboard-collection declaration plus preserved guard evidence.',
        generator=dict(path=str(Path(__file__).resolve()),sha256=r.sha(__file__)),
        resources=dict(CPU_affinity=[44],math_threads=1,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            framework_imports=0,GPU_calls=0,source_archive_or_tensor_or_model_reads=0))
    r.require(not any(x in sys.modules for x in ('torch','transformers','vllm')), 'No framework imports')
    r.write(OUTPUT,value);print(str(OUTPUT));print(r.sha(OUTPUT))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');a=p.parse_args()
    if a.prepare:prepare()
    else:print('{"default_off":true,"GPU_calls":0,"framework_imports":0}')
