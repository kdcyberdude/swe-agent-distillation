"""Native2K/single-request8K/native2K in one capacity8K engine; no quality promotion."""
import argparse
import json
from pathlib import Path

import inference_adk_31b_request_pipeline_screen as pipeline
from inference_adk_request_screen import sha


def run(args,spec):
    cache=pipeline.contract(spec)
    module=Path(spec['prefill_scheduler_module'])
    if sha(module)!=spec['prefill_scheduler_module_sha256'] or module.parent!=Path(spec['scheduler_module']).parent:
        raise ValueError('Require the pinned two-module native scheduling bundle')
    def setup(benchmark):
        pipeline.configure(benchmark,spec,cache)
        normalize=benchmark.normalize
        def configured(config,prepared=None):
            value=normalize(config,prepared);flags=value['vllm_extra_args']
            if flags.count('--max-num-batched-tokens')!=1 or flags[flags.index('--max-num-batched-tokens')+1]!='2048':
                raise ValueError('Reference capacity must remain original2048 before declared override')
            flags[flags.index('--max-num-batched-tokens')+1]='8192'
            if flags[-2:]!=['--scheduler-cls','inference_31b_request_pipeline.RequestPipelineScheduler']:
                raise ValueError('Unexpected scheduler override')
            flags[-1]='inference_31b_prefill8k.Prefill8kScheduler'
            return value
        benchmark.normalize=configured
        benchmark.campaign=lambda *a,**kw:pipeline.screen(*a,**kw,spec=spec)
    pipeline.native.run(args,spec,configure=setup)
    directory=Path(json.loads((args.output/'campaign_location.json').read_text())['directory'])
    rows=[json.loads(line) for line in (directory/'request_pipeline_steps.jsonl').read_text().splitlines()]
    useful=[r for r in rows if r['total_tokens']]
    if not useful or any(r['token_budget']!=(8192 if r['isolated'] else 2048) for r in useful):
        raise ValueError('Actual token-budget witness differs')
    candidate=[r for r in useful if r['phase']=='isolated6']
    if not candidate or not any(r['total_tokens']==8192 for r in candidate):
        raise ValueError('Require actual useful8192-token prefill, not a configured ceiling')
    (args.output/'prefill_budget_witness.json').write_text(json.dumps(dict(completed=True,
        actual8192_model_batches=sum(r['total_tokens']==8192 for r in candidate),
        actual_max_candidate_batch_tokens=max(r['total_tokens'] for r in candidate),
        promoted=False,full_quality_qualified=False,sustained_50pct_qualified=False),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
