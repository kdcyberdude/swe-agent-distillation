"""Transfer the screened native cast policy to the heterogeneous PP6 prefix."""
import argparse
import json
from pathlib import Path

import inference_adk_31b_policy_prefix as base
from inference_adk_request_screen import post

POLICY = dict(TORCHINDUCTOR_DETERMINISTIC='0', TORCHINDUCTOR_BATCH_INVARIANT='0', VLLM_BATCH_INVARIANT='0', TORCHINDUCTOR_EMULATE_PRECISION_CASTS='1')
EXTENSION = 'inference_31b_cast_policy_witness.CastPolicyWitness'


def verify_policy(rows):
    expected = dict(deterministic=False, batch_invariant=False, effective_deterministic=False, global_deterministic=False,
                    deterministic_env='0', batch_invariant_env='0', vllm_batch_invariant=False, vllm_batch_invariant_env='0',
                    model_dtype='torch.bfloat16', emulate_precision_casts=True, emulate_precision_casts_env='1')
    if len(rows) != 6 or {r['worker_rank'] for r in rows} != set(range(6)) or any(r.get('compiler_policy') != expected for r in rows):
        raise ValueError('Require actual cast preservation/default other policies on all six BF16 workers')


def screen(selected, config, directory, worker, *, clock, spec):
    folder = directory/'native_cast_policy'; folder.mkdir()
    def observe(name):
        reply = post(config['port'], 'collective_rpc', dict(method='gemma31b_partition_witness', timeout=30))
        (folder/(name+'.json')).write_text(json.dumps(reply, indent=2)+'\n')
        verify_policy(reply['results']); base.replay.diagnostic.canary.target.partition.verify_placement(reply['results'], spec['pp_layer_partition'])
    observe('before')
    result = base.replay.screen(selected, config, directory, worker, clock=clock, spec=spec)
    observe('after'); result['native_cast_policy_verified_on_all_workers'] = True
    for path in (directory/'prefix_replay/result.json', directory/'summary.json'):
        path.write_text(json.dumps(result, indent=2)+'\n')
    return result


def run(args, spec):
    cache = base.contract(spec)
    def setup(benchmark):
        base.configure(benchmark, spec, cache, policy=POLICY, extension=EXTENSION)
        benchmark.campaign = lambda *a, **kw: screen(*a, **kw, spec=spec)
    base.replay.diagnostic.canary.target.partition.original.pipeline.native.run(args, spec, configure=setup)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', required=True, type=Path); parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(); run(args, json.loads(args.spec.read_text()))
