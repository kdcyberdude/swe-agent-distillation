"""Cast-preserving near32K performance brackets and original quality canary."""
import argparse
import json
from pathlib import Path

import inference_adk_31b_budget_canary as canary
import inference_adk_31b_cast_policy_prefix as policy
from inference_adk_request_screen import post


def screen(selected, config, directory, worker, *, clock, spec):
    began = clock(); folder = directory/'native_cast_policy'; folder.mkdir()
    def observe(name):
        reply = post(config['port'], 'collective_rpc', dict(method='gemma31b_partition_witness', timeout=30))
        (folder/(name+'.json')).write_text(json.dumps(reply, indent=2)+'\n')
        policy.verify_policy(reply['results']); canary.target.partition.verify_placement(reply['results'], spec['pp_layer_partition'])
    observe('before')
    performance = canary.target.screen(selected, config, directory, worker, clock=clock, spec=spec)
    (directory/'budget_screen/result.json').write_text(json.dumps(performance, indent=2)+'\n')
    # Reuse this cold engine for the original 30-reply math/code canary. Its
    # post-end telemetry wait also brackets the preceding final control phase.
    quality = canary.screen(selected, config, directory, worker, clock=clock, spec=spec)
    observe('after')
    result = dict(completed=True, performance_screen=performance, quality_canary=quality,
                  measured_minutes=(clock()-began)/60, budget_exhausted=False,
                  native_cast_policy_verified_on_all_workers=True, promoted=False,
                  full_quality_qualified=False, sustained_50pct_qualified=False, valid_10minute_workload=False, ADK_actor_executed=False,
                  scope='Original near32K2K/1K/2K performance brackets plus original30-reply natural-cap canary, one cast-preserving cold PP6 engine. No full-corpus or sustained qualification.')
    (directory/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def run(args, spec):
    cache = canary.contract(spec)
    witness = Path(spec['policy_witness_module'])
    if witness.parent != Path(spec['scheduler_module']).parent or policy.base.sha(witness) != spec['policy_witness_module_sha256']:
        raise ValueError('Cast-policy observer changed or is outside the mounted bundle')
    def setup(benchmark):
        policy.base.configure(benchmark, spec, cache, policy=policy.POLICY, extension=policy.EXTENSION)
        benchmark.campaign = lambda *a, **kw: screen(*a, **kw, spec=spec)
    canary.target.partition.original.pipeline.native.run(args, spec, configure=setup)
    canary.target.readout(args, spec)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', required=True, type=Path); parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(); run(args, json.loads(args.spec.read_text()))
