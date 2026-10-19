"""Closed paired numerics, fresh public gate, then300+600s native twelve lanes."""
import argparse
import json
from pathlib import Path
import time

import inference_adk_31b_mtp4_pairs_native as pairs
from inference_adk_31b_mtp4_lanes12_warmed import campaign
from inference_adk_quality_counter_budget import run_with_quality_counter_budget
from inference_31b_fixed_window import fixed_window_seconds


def configure(benchmark, spec, cache):
    pairs.pairs.configure(benchmark, spec, cache)
    normalize = benchmark.normalize
    def configured(config, prepared=None):
        value = normalize(config, prepared)
        value['measurement_warmup_seconds'] = 300
        return value
    benchmark.normalize = configured


def screen(selected, config, directory, worker, *, clock, spec):
    def observed_campaign(selected, config, directory, worker, *, clock):
        return campaign(selected, config, directory, worker, clock=observer_clock)
    observer_clock = clock
    original = pairs.base.campaign
    pairs.base.campaign = observed_campaign
    try:
        result = pairs.screen(selected, config, directory, worker, clock=time.monotonic, spec=spec)
    finally:
        pairs.base.campaign = original
    result['canary_and_native_minutes'] = result['measured_minutes']
    result['measured_minutes'] = fixed_window_seconds(result['campaign_start_monotonic'], result['measured_end_monotonic'], 900)/60
    result['scope'] = (
        'Fresh original8public/repeat/cacheA130/loaded placement/KV/standardMTP checks, '
        'then twelve original native SWE lanes with300s uninterrupted warmup and600s '
        'fixed measurement. Closed26/cross6 exact paired controls are referenced separately; '
        'no old responses or timings are copied. Singleton1K prefills, at most two pure '
        'decode requests with at most5queries each,2K physical capacity/12slots/PP6/seven '
        'batches/14336KV reservation/QAT/BF16/standardMTP4/kernel arithmetic/sampling/tools/'
        'long caps remain unchanged. Only accepted API work earns useful FLOPs. '
        'Whole cold cost excludes separately retained controls; no matched gain claim. '
        'Full1501/no-loss, native task quality, actual near32K and sustained/all-minute '
        'MFU/power/bandwidth require independent qualification.')
    (directory/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def run(args, spec):
    pairs.retained_numerics(spec)
    before = pairs.base.configure, pairs.base.screen
    pairs.base.configure, pairs.base.screen = configure, screen
    try:
        return run_with_quality_counter_budget(lambda: pairs.base.run(args, spec))
    finally:
        pairs.base.configure, pairs.base.screen = before


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); run(args, json.loads(args.spec.read_text()))
