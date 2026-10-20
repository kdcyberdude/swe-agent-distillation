"""Retain unqualified runner metrics and independently checked APC counters."""
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
BASE=HERE.parent
PREP=HERE/'native_MTP2_P32768_CG640_mem97_wm3_RAM201_fd_v649'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


if __name__=='__main__':
    os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    os.sched_setscheduler(0,os.SCHED_IDLE,os.sched_param(0))
    resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20));signal.alarm(45)
    sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
    from inference_adk_qat_readout import analyze
    from inference_adk_prefix_cache_readout import summarize
    manifest=read(PREP/'job.json');job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/manifest['label']
    diagnostic=analyze(job);measurement=read(job/'worker/measurement.json')
    assert diagnostic['metrics']['campaign_task_errors']==1 and diagnostic['metrics']['context_failures']==1
    assert diagnostic['metrics']['final_compaction_threshold']==13000
    run=Path(diagnostic['run']);record=BASE/'runs_native_MTP2_P32768_CG640_mem97_wm3_RAM201_fd_v649'/run.name
    hardware=read(record/'hardware_artifact_manifest.json')
    paths=[run/'performance/window.json',run/'performance/server_metrics.jsonl']
    for path in paths:
        assert path.stat().st_size==hardware[str(path)]['bytes'] and sha(path)==hardware[str(path)]['sha256']
    window=read(paths[0]);assert window['warmup_seconds']==480 and window['end_monotonic']-window['start_monotonic']==120
    with paths[1].open() as stream:
        cache=summarize((json.loads(line) for line in stream),window['start_monotonic'],window['end_monotonic'])
    assert cache['APC_enabled_all_six']
    report=dict(diagnostic_only=True,runner_source_snapshots_verified=diagnostic['source_pins_verified'],
        raw_runner_readout=diagnostic,
        native_step_prefill_tokens_per_second=measurement['step_work']['uncached_prefill_tokens_per_wall_second'],
        native_sampled_output_tokens_per_second=measurement['step_work']['sampled_tokens_per_wall_second'],
        APC=cache,FLOP_accounting_independently_recomputed=False,
        performance_qualified=False,quality_qualified=False,qualified_MFU_pct=None,
        rejection_reasons=['Measured context failure on task40rich_3468','Campaign task error',
                           'Runner MFU bounds below50% and below current clean control'],
        source_sha256={str(path):sha(path) for path in [Path(__file__),
            ROOT/'benchmarks/training_perf/inference_adk_qat_readout.py',
            ROOT/'benchmarks/training_perf/inference_adk_prefix_cache_readout.py',
            job/'worker/measurement.json',*paths]},
        scope='Runner summary and archived source hashes plus independent native APC token-counter '
              'readout only. No positive audit, per-GPU conservation, independent FLOP reconstruction '
              'or repaired performance/quality qualification. Preserve the original strict rejection. '
              'Dynamic trajectories, cache reuse and context backoff prevent causal memory-speed claims.')
    with (PREP/'runner_diagnostics_v663.json').open('x') as stream:stream.write(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(metrics=diagnostic['metrics'],native_prefill=report['native_step_prefill_tokens_per_second'],
        sampled_output=report['native_sampled_output_tokens_per_second'],APC=cache)))
