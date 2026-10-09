"""Preserve original assessments; disclose the attempted watcher's actual failure."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sys

import sft31_row_only_cached6_isolated_perf_readout_resume_20261009_v2 as r

PREVIOUS=r.HERE/(r.STEM+'root-isolation-schema-join-v2.json')
PREVIOUS_SHA='8d890f189e3ce363fff374aaa6ff7e61fc4dd23eb294f96b032fcdf5ac9d8b8e'
CORRECTION=r.HERE/'improvement-timeline-watcher-v5-resume-failure-correction-20261009-v1.json'
CORRECTION_SHA='e725d64dacde2c82753b5ab614ae8ca93a029c8e4ed977b1e7ca6b5616da450a'
OUTPUT=r.HERE/(r.STEM+'root-isolation-schema-join-v3.json')


def prepare():
    r.require(sorted(os.sched_getaffinity(0))==[44] and not os.environ.get('CUDA_VISIBLE_DEVICES'), 'CPU44 metadata only')
    r.require(r.sha(PREVIOUS)==PREVIOUS_SHA and r.sha(CORRECTION)==CORRECTION_SHA, 'Retained immutable assessment/correction pins')
    value,correction=r.read(PREVIOUS),r.read(CORRECTION)
    r.require(correction['schema']=='quiet_watcher_actual_launch_failure_correction_v1'
        and correction['attempted_PID']==1211017 and correction['PID_live'] is False
        and correction['failed_resume_was_not_live'] is True
        and correction['dashboard_collection_during_fullsix_observed'] is False
        and correction['deferral_guard_was_verified_before_attempt'] is True, 'Actual failed resume; no live collector inference')
    value['created_utc']=datetime.now(timezone.utc).isoformat()
    value['schema_join_revision']=3
    value['evidence'] += [dict(path=str(PREVIOUS),sha256=PREVIOUS_SHA),dict(path=str(CORRECTION),sha256=CORRECTION_SHA)]
    value['watcher_refresh_deferred']=True
    value['watcher_actual_lifetime_correction']=dict(evidence=dict(path=str(CORRECTION),sha256=CORRECTION_SHA),
        attempted_PID=1211017,failed_resume_was_not_live=True,initial_watcher_stopped=correction['initial_live_watcher_stopped'],
        actual_failure=correction['actual_failure'],collector_or_refresh_during_fullsix=False,
        failed_log_historical_pin=correction['failure_log'],
        scope='Initial live watcher was stopped; attempted resume died before running. Guard verification and attempted launch receipts prove preparation/intent, not live polling. The rolling log pin is the retained correction observation; it may change after a later restart.')
    value['disclosed_compact_activity']=dict(agent_observations=value['disclosed_compact_activity']['agent_observations'],
        root_compact_metadata_operations_observed=True,watcher_live_polling=False,watcher_collection_or_refresh_during_fullsix=False,
        failed_resume=True,prior_live_poll_scope_superseded=True,
        scope='Root and agents performed the disclosed compact metadata/source work. No watcher collector ran during the full-six interval. Any successful watcher restart after closure is outside this interval.')
    value['derivation']='Exact signed operation/UTC/evidence projection, with immutable root failure correction superseding prior live-poll language. No-refresh is supported by the initial stop and failed resume, not by a live deferral/poll process. Preserve observed local-work limitations; do not infer total OS/graphics/thermal silence or subtract durations.'
    value['generator']=dict(path=str(Path(__file__).resolve()),sha256=r.sha(__file__))
    for evidence in value['evidence']:r.require(r.sha(evidence['path'])==evidence['sha256'], 'Retained compact metadata pin')
    r.require(not any(x in sys.modules for x in ('torch','transformers','vllm')), 'No framework imports')
    r.write(OUTPUT,value);print(str(OUTPUT));print(r.sha(OUTPUT))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');a=p.parse_args()
    if a.prepare:prepare()
    else:print('{"default_off":true,"GPU_calls":0,"framework_imports":0}')
