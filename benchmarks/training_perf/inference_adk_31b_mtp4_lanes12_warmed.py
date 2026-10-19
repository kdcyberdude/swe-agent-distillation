"""Original12-slot gates followed by300s native warmup and600s measurement."""
import argparse
import json
from pathlib import Path
import time
import types

import inference_adk_31b_mtp4_lanes12 as mtp
import inference_adk_31b_native_warmed as warmed
from inference_adk_quality_counter_budget import run_with_quality_counter_budget
from inference_31b_fixed_window import fixed_window_seconds

CONFIGURE, SCREEN = mtp.configure, mtp.screen


def campaign(selected, config, directory, worker, *, clock):
    namespace = warmed.campaign.__globals__.copy()
    namespace['ThreadPoolExecutor'] = mtp.twelve_lane_pool
    namespace['range'] = lambda n: range(12) if n == 6 else range(n)
    function = types.FunctionType(warmed.campaign.__code__, namespace, warmed.campaign.__name__,
        warmed.campaign.__defaults__, warmed.campaign.__closure__)
    result = function(selected, config, directory, worker, clock=clock)
    result['actor_lanes'] = 12
    result['scope'] = result['scope'].replace('six-agent', 'twelve-agent')
    (directory/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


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
    def observed_campaign(selected, config, directory, worker, *, clock):
        return campaign(selected, config, directory, worker, clock=observer_clock)
    original = mtp.campaign
    mtp.campaign = observed_campaign
    try:
        result = SCREEN(selected, config, directory, worker, clock=time.monotonic, spec=spec)
    finally:
        mtp.campaign = original
    result['canary_and_native_minutes'] = result['measured_minutes']
    result['measured_minutes'] = fixed_window_seconds(result['campaign_start_monotonic'], result['measured_end_monotonic'], 900)/60
    result['scope'] = (
        'Original8public/repeat and18frozen plus6retained crossconfiguration comparisons, '
        'then twelve native SWE lanes with300s uninterrupted warmup and600s fixed measurement. '
        'Original tasks, sampling, caps, tools, compaction, standardMTP4, QAT/BF16, singleton '
        'batches, native1K dispatch and2K compile capacity remain. Native start/end bind the '
        'postwarmup window; legacy measured_minutes includes900native seconds only. '
        'Only accepted API work earns useful FLOPs. Full quality, task quality, all minute '
        'MFU/power/bandwidth windows, useful near32K and whole-job cost require independent audit.')
    (directory/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def run(args, spec):
    before = mtp.configure, mtp.screen
    mtp.configure, mtp.screen = configure, screen
    try:
        return run_with_quality_counter_budget(lambda: mtp.run(args, spec))
    finally:
        mtp.configure, mtp.screen = before


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args, json.loads(args.spec.read_text()))
