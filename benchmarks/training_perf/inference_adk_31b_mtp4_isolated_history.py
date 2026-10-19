"""One MTP4 engine: original public gate and frozen serial/concurrent/serial histories."""
import argparse
import json
from pathlib import Path

import inference_adk_31b_mtp4_native as mtp
import inference_adk_31b_natural_pipeline as histories

SCHEDULER = 'inference_31b_mtp4_isolated.IsolatedMTP4Scheduler'
CONFIGURE = mtp.configure


def configure(benchmark, spec, cache):
    CONFIGURE(benchmark, spec, cache)
    normalize = benchmark.normalize
    def configured(config, prepared=None):
        value = normalize(config, prepared)
        args = value['vllm_extra_args']
        assert args[args.index('--scheduler-cls')+1] == mtp.SCHEDULER
        args[args.index('--scheduler-cls')+1] = SCHEDULER
        return value
    benchmark.normalize = configured


def screen(selected, config, directory, worker, *, clock, spec):
    began = clock()
    canary = mtp.NATIVE_SCREEN(selected, config, directory, worker, clock=clock, spec=spec)
    (directory/'mtp_bootstrap/summary.json').write_text(json.dumps(canary, indent=2)+'\n')
    if not canary['initialization_and_native_MTP_proof_passed']:
        raise ValueError('Original MTP4 public/repeat gate failed; no histories admitted')
    folder = directory/'mtp_isolated'
    folder.mkdir()
    def witness(edge):
        reply = mtp.base.post(config['port'], 'collective_rpc', dict(method='gemma31b_mtp_witness',
            timeout=30, kwargs=dict(reset=edge == 'before')))
        mtp.validate_runtime(reply['results'], after=edge == 'after')
        (folder/(edge+'_runtime.json')).write_text(json.dumps(reply, indent=2)+'\n')
    witness('before')
    result = histories.screen(selected, config, directory, worker, clock=clock, spec=spec)
    witness('after')
    result.update(initialization_and_native_MTP_proof_passed=True, public_canary=canary,
        measured_minutes=(clock()-began)/60, native_MTP4_runtime_verified=True,
        scope=result['scope']+' One unchanged native MTP4 engine; only existing singleton admission '
            'is composed with the guardedMTP4/1K scheduler. Native AsyncScheduler placeholder bookkeeping, '
            'six-step decode eligibility and seven worker slots stay. Original8public/repeat canary '
            'precedes18frozen replies. No full1501, native task-quality,32K or600s qualification.')
    (directory/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def run(args, spec):
    before = mtp.configure, mtp.screen
    mtp.configure, mtp.screen = configure, screen
    try: return mtp.run(args, spec)
    finally: mtp.configure, mtp.screen = before


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args, json.loads(args.spec.read_text()))
