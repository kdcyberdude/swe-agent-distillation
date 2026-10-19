"""Existing cacheA/MTP4/three-message gates, then300s native warmup and600s measurement."""
import argparse
import json
from pathlib import Path
import time

import inference_adk_31b_mtp4_cpu_feedback_history as mtp
import inference_adk_31b_native_warmed as warmed
from inference_adk_quality_counter_budget import run_with_quality_counter_budget
from inference_31b_fixed_window import fixed_window_seconds

CONFIGURE, SCREEN = mtp.configure, mtp.screen


def configure(benchmark, spec, cache):
    CONFIGURE(benchmark, spec, cache)
    normalize = benchmark.normalize
    def configured(config, prepared=None):
        value = normalize(config, prepared)
        value['measurement_warmup_seconds'] = warmed.WARMUP
        return value
    benchmark.normalize = configured


def screen(selected, config, directory, worker, *, clock, spec):
    observer_clock = clock
    def campaign(selected, config, directory, worker, *, clock):
        return warmed.campaign(selected, config, directory, worker, clock=observer_clock)
    original = mtp.native.campaign
    mtp.native.campaign = campaign
    try:
        result = SCREEN(selected, config, directory, worker, clock=time.monotonic, spec=spec)
    finally:
        mtp.native.campaign = original
    result['canary_and_native_minutes'] = result['measured_minutes']
    result['measured_minutes'] = fixed_window_seconds(result['campaign_start_monotonic'], result['measured_end_monotonic'], 900)/60
    result['scope'] = (
        'Original8public/repeat and18 concurrent native/CPU/native gates, then300s uninterrupted native six-agent '
        'warmup and600s fixed wall measurement. Original task inputs, sampling, long caps, '
        'tools, compaction and graders remain. Native start/end delimit only the postwarmup '
        'window; measured_minutes includes native warmup, canary_and_native_minutes also includes the canary. CacheA130/QAT/BF16/nativeMTP4 and three-message CPUfeedback stay. Only accepted API '
        'work earns useful FLOPs. Full1501/native task quality, useful near32K, sustained '
        '>50% MFU and matched whole-job time/energy require independent qualification.')
    (directory/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def run(args, spec):
    before = mtp.configure, mtp.screen, mtp.native.campaign
    mtp.configure, mtp.screen, mtp.native.campaign = configure, screen, warmed.campaign
    try:
        return run_with_quality_counter_budget(lambda: mtp.run(args, spec))
    finally:
        mtp.configure, mtp.screen, mtp.native.campaign = before


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args, json.loads(args.spec.read_text()))
