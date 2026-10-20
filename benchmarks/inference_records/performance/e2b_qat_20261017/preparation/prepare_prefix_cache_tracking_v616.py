"""Retain APC configuration and native token-hit evidence for both audited controls."""
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys

ROOT=Path(__file__).resolve().parents[5]
BASE=Path(__file__).resolve().parents[1]
PREP=BASE/'preparation/prefix_cache_tracking_v616'
sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
from inference_adk_prefix_cache_readout import summarize


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):
    with path.open('x') as stream:stream.write(json.dumps(value,indent=2)+'\n')


if __name__=='__main__':
    os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    os.sched_setscheduler(0,os.SCHED_IDLE,os.sched_param(0))
    resource.setrlimit(resource.RLIMIT_AS,(768*2**20,768*2**20))
    signal.alarm(30)
    PREP.mkdir()
    results=[]
    for name,closed_name,label in [
        ('native_prefill32768_graph640_mem97_wm3_fd_v583','closed_audit_v583.json','MTP4'),
        ('native_MTP2_P32768_CG640_mem97_wm3_fd_v502_cache','closed_audit_v502_cache.json','MTP2')]:
        prep=BASE/'preparation'/name
        closed=read(prep/closed_name);spec=read(prep/'run_spec.json')
        assert closed['valid_short_screen'] and not any(closed['campaign_preemptions_by_rank'].values())
        run=Path(closed['run']);record=Path(spec['records'])/run.name
        hardware=read(record/'hardware_artifact_manifest.json')
        inputs=[run/'performance/window.json',run/'performance/server_metrics.jsonl']
        for path in inputs:
            assert path.stat().st_size==hardware[str(path)]['bytes'] and sha(path)==hardware[str(path)]['sha256']
        window=read(inputs[0]);begin,end=window['start_monotonic'],window['end_monotonic']
        with inputs[1].open() as stream:
            result=summarize((json.loads(line) for line in stream),begin,end)
        result.update(control=label,run=str(run),original_measurement_seconds=end-begin,
            actual_observed_seconds=result['observed_end_monotonic']-result['observed_start_monotonic'],
            valid_original_short_screen=True,input_sha256={str(path):sha(path) for path in inputs},
            closed_audit_sha256=sha(prep/closed_name))
        write(PREP/f'{label}_APC.json',result);results.append(result)
    write(PREP/'contract_and_CPU_evidence.json',dict(
        APC_enabled_required=True,source='User practical-serving requirement,2026-10-20',
        regression_suite='test_inference_adk_prefix_cache_readout',regressions=5,
        observed_regression_result='Ran 5 tests in 0.004 seconds; all passed.',
        source_sha256={str(path):sha(path) for path in (Path(__file__),
            ROOT/'benchmarks/training_perf/inference_adk_prefix_cache_readout.py',
            ROOT/'benchmarks/training_perf/test_inference_adk_prefix_cache_readout.py')},
        tracking=['useful MFU excluding prefix hits','uncached prefill','generation','board power/energy',
            'DRAM/PCIe','APC token hit rate and per-replica deltas'],
        documentation='https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/',
        interpretation='APC reuses existing KV for identical prefixes and primarily avoids prefill. '
            'Observed hit/query tokens do not establish avoided FLOPs or latency speedup. '
            'Keep APC enabled in candidate/control qualification; higher MFU caused by worse cache reuse '
            'does not by itself establish better practical service throughput or energy. '
            'All six live cache configuration observations must say enabled; weights/precision and quality gates remain.'))
    print(json.dumps([dict(control=row['control'],APC_enabled=row['APC_enabled_all_six'],
        token_hit_rate=row['token_hit_rate'],interior_scrapes=row['interior_scrapes'],
        observed_seconds=row['actual_observed_seconds']) for row in results],indent=2))
