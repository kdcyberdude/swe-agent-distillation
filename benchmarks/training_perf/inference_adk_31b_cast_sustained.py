"""Fixed near32K native-cast workload with conservative completed-prefill bounds.

The12s mode qualifies observation only. The600s mode binds exact independently
closed quality coverage; incomplete coverage permits an explicit diagnostic,
while final quality/promotion still requires all1501/all1458 obligations.
"""
import argparse
from itertools import cycle
import json
from pathlib import Path
import time
from urllib.request import urlopen

import inference_adk_31b_cast_quality as quality
from inference_adk_flops import coefficients
from inference_adk_metrics import parse_metrics
from inference_adk_power_tail import wait_for_board_tail
from inference_adk_prefill_completion import window_bounds
from inference_adk_request_screen import matched, post, sha
from inference_adk_sustained_quality_admission import verify_quality_coverage


def contract(spec):
    cache, _ = quality.context(spec)
    seconds = spec['completion_window_seconds']
    if type(seconds) is not int or seconds not in (12, 600):
        raise ValueError('Require prospective observation12 or sustained600')
    bundle = Path(spec['scheduler_module']).parent
    for key in ('completion_scheduler_module', 'completion_ledger_module', 'flops_module'):
        path = Path(spec[key])
        if path.parent != bundle or sha(path) != spec[key+'_sha256']:
            raise ValueError('Completion observer source changed or is outside mounted bundle')
    if seconds == 600:
        verify_quality_coverage(spec)
        path = Path(spec['completion_observer_proof'])
        if sha(path) != spec['completion_observer_proof_sha256'] or not json.loads(path.read_text())['completion_observer_qualified']:
            raise ValueError('Require independently qualified actual-GPU completion observation')
    return cache


def fixed_windows(steps, ledger, start_ns, seconds):
    if seconds not in (12,600):
        raise ValueError('Require the prospective12s proof or600s interval')
    end_ns=start_ns+seconds*10**9
    windows=[dict(name='full',start_monotonic_ns=start_ns,end_monotonic_ns=end_ns,seconds=seconds,
                  bounds=window_bounds(steps,ledger,start_ns,end_ns))]
    if seconds==600:
        windows += [dict(name=f'minute{i+1}',start_monotonic_ns=start_ns+i*60*10**9,
                         end_monotonic_ns=start_ns+(i+1)*60*10**9,
                         bounds=window_bounds(steps,ledger,start_ns+i*60*10**9,start_ns+(i+1)*60*10**9)) for i in range(10)]
    return windows


def configure(benchmark, spec, cache):
    quality.policy.base.configure(benchmark, spec, cache, policy=quality.policy.POLICY, extension=quality.policy.EXTENSION)
    normalize = benchmark.normalize
    def observed(config, prepared=None):
        value = normalize(config, prepared)
        index = value['vllm_extra_args'].index('--scheduler-cls')
        value['vllm_extra_args'][index+1] = 'inference_31b_completion_scheduler.CompletionBudgetScheduler'
        return value
    benchmark.normalize = observed


def screen(selected, config, directory, worker, *, clock, spec):
    original = quality.policy.base.replay.diagnostic.canary.target.partition.original
    inputs, reference = original.context(spec); answers = original.answers(spec)
    began = clock(); folder = directory/'completion_screen'; folder.mkdir()
    (folder/'actual_workers.json').write_text(json.dumps(original.pipeline.b1.actual_workers(spec['serving_gpu_uuids']), indent=2)+'\n')
    temporary = directory/'request_pipeline_mode.tmp'
    temporary.write_text(json.dumps(dict(phase='completion_observed', isolated=False, token_budget=1024)))
    temporary.replace(directory/'request_pipeline_mode.json')
    def metrics(label):
        with urlopen(f'http://127.0.0.1:{config["port"]}/metrics', timeout=20) as response:
            raw = response.read().decode()
        values = parse_metrics(raw)
        (folder/(label+'.metrics.json')).write_text(json.dumps(dict(raw=raw, metrics=values), indent=2)+'\n')
        counts = [v for k,v in values.items() if k.startswith('vllm:num_preemptions_total{')]
        if not counts or any(v != 0 for v in counts):
            raise ValueError('Require zero native preemptions')
    def witness(label):
        reply = post(config['port'], 'collective_rpc', dict(method='gemma31b_partition_witness', timeout=30))
        (folder/(label+'.json')).write_text(json.dumps(reply, indent=2)+'\n')
        quality.policy.verify_policy(reply['results'])
        quality.policy.base.replay.diagnostic.canary.target.partition.verify_placement(reply['results'], spec['pp_layer_partition'])
        metrics(label)
    witness('before'); first = {}; completed = []
    with (folder/'requests.jsonl').open('x') as requests, (folder/'responses.jsonl').open('x') as responses:
        def execute(index, warmup):
            payload = dict(model=config['model'], prompt=inputs[index]['prompt_token_ids'], add_special_tokens=False,
                           temperature=0., seed=42, max_tokens=128, return_token_ids=True, return_tokens_as_token_ids=True, logprobs=5)
            call = len(completed)+1
            requests.write(json.dumps(dict(call=call, index=index, warmup=warmup, payload=payload))+'\n'); requests.flush()
            before = time.monotonic_ns(); reply = post(config['port'], 'v1/completions', payload)
            row = dict(call=call, index=index, warmup=warmup, before_ns=before, after_ns=time.monotonic_ns(), reply=reply)
            responses.write(json.dumps(row)+'\n'); responses.flush(); completed.append(row)
            grade = original.validated(reply, payload['prompt'], reference[index], answers[index])
            if not grade['public_grader_passed']:
                raise ValueError('Original correct natural near32K answer lost')
            if index in first:
                a=first[index]['reply']['choices'][0]; b=reply['choices'][0]
                if not matched([first[index]],[row]) or any(a[k] != b[k] for k in ('token_ids','text','finish_reason')):
                    raise ValueError('Same-engine frozen token/text/finish/top5/logprob gate failed')
            else:
                first[index] = row
        # A complete, predetermined pass warms every original prompt shape.
        for index in original.INDICES:
            execute(index, True)
        metrics('after_warmup')
        start_ns = time.monotonic_ns(); end_ns = start_ns+spec['completion_window_seconds']*10**9
        fixed = dict(start_monotonic_ns=start_ns, end_monotonic_ns=end_ns, seconds=spec['completion_window_seconds'])
        (folder/'fixed_window.json').write_text(json.dumps(fixed, indent=2)+'\n')
        for index in cycle(original.INDICES):
            if time.monotonic_ns() >= end_ns:
                break
            execute(index, False)
        witness('after')
    # Finish the natural response spanning the fixed end. Its late work receives
    # no lower-bound credit; observers continue until every board brackets end.
    tail = wait_for_board_tail(directory/'performance/boards.csv', end_ns/1e9, spec['serving_gpu_uuids'])
    steps = [json.loads(s) for s in (directory/'completed_model_steps.jsonl').read_text().splitlines()]
    prompts = {}
    for row in steps:
        for query in row['queries']:
            prompts.setdefault(query['request_id'], []).append(query)
    if len(prompts) != len(completed) or any(sum(q['end']-q['begin'] for q in rows) != 31489 for rows in prompts.values()):
        raise ValueError('Require all original uncached prompt positions completed exactly once per reply')
    ledger = coefficients(json.loads((Path(spec['overrides']['model_dir'])/'config.json').read_text()))
    windows = fixed_windows(steps,ledger,start_ns,spec['completion_window_seconds'])
    result = dict(completed=True, measured_minutes=(clock()-began)/60, budget_exhausted=False,
                  responses=len(completed), warmup_responses=6, fixed_windows=windows, board_tail=tail,
                  full_quality_qualified=False, sustained_50pct_qualified=False, promoted=False,
                  provisional_sustained_diagnostic=spec.get('provisional_sustained_diagnostic',False),
                  scope='Conservative prompt-only FLOP bounds; every native natural response/public/frozen repeat gate required. '
                        'Independent source/work/counter/whole-job readout is required before any sustained claim.')
    for path in (folder/'result.json', directory/'summary.json'):
        path.write_text(json.dumps(result, indent=2)+'\n')
    return result


def run(args, spec):
    cache = contract(spec)
    def setup(benchmark):
        configure(benchmark, spec, cache)
        benchmark.campaign = lambda *a, **kw: screen(*a, **kw, spec=spec)
    # Reuse the established cold-start/cleanup power sampler and native cleanup.
    from gpu_queue import UUIDS
    import os
    from telemetry import Sampler
    if os.environ.get('CUDA_VISIBLE_DEVICES','').split(',') != UUIDS:
        raise ValueError('Require exact leased GPUs0–5')
    path=args.output.parent/'whole_job_boards.csv'; sampler=Sampler(path,UUIDS); start=None
    try:
        quality.first_samples(path,UUIDS); start=time.monotonic()
        quality.policy.base.replay.diagnostic.canary.target.partition.original.pipeline.native.run(args,spec,configure=setup)
    finally:
        end=time.monotonic()
        try:
            tail=wait_for_board_tail(path,end,UUIDS)
        except Exception as error:
            tail=dict(failed=True,error=str(error))
        sampler.close()
        (args.output.parent/'whole_job_window.json').write_text(json.dumps(dict(start_monotonic=start,end_monotonic=end,board_tail=tail),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
