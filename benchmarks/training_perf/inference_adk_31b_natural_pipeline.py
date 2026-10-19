"""Natural-cap real-history serial/concurrent/serial diagnostic, not an actor score."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import threading
import time
from urllib.request import urlopen

import inference_adk_31b_cast_policy_prefix as policy
from inference_adk_31b_cast_quality import first_samples
import inference_adk_31b_functional as original
import inference_adk_31b_partition_screen as partition
import inference_adk_31b_request_pipeline_screen as pipeline
from inference_adk_flops import coefficients, request_flops
from inference_adk_metrics import parse_metrics
from inference_adk_power_tail import wait_for_board_tail
from inference_adk_quality_counter_budget import run_with_quality_counter_budget
from inference_adk_readout_10m import BF16_FP32_ACCUM_TFLOPS, boards, hardware
from inference_adk_request_screen import matched, post, sha
from telemetry import Sampler

PHASES = (('serial_before', False), ('isolated6', True), ('serial_after', False))


def histories(spec):
    if sha(Path(spec['data'])) != spec['data_sha256']:
        raise ValueError('Original real histories changed')
    data = json.loads(Path(spec['data']).read_text())
    if data['maximum_output_tokens'] != 2048 or len(data['sessions']) != 6:
        raise ValueError('Require the original six histories and natural2048 cap')
    prompts = [s['turns'][0]['prompt_token_ids'] for s in data['sessions']]
    if any(not p or len(p)+2048 > 32768 for p in prompts):
        raise ValueError('Require unchanged useful prompts within the combined32K budget')
    return prompts


def frozen_match(left, right):
    if not matched(left, right) or len(left) != 6 or len(right) != 6 or any(
            a['reply']['choices'][0][key] != b['reply']['choices'][0][key]
            for a, b in zip(left, right, strict=True) for key in ('text', 'finish_reason')):
        raise ValueError('Natural histories failed unchanged token/text/finish/top5/logprob5e-4 gates')


def configure(benchmark, spec, cache):
    policy.base.configure(benchmark, spec, cache, policy=policy.POLICY, extension=policy.EXTENSION)
    normalize = benchmark.normalize
    def configured(config, prepared=None):
        value = normalize(config, prepared)
        i = value['vllm_extra_args'].index('--scheduler-cls')
        value['vllm_extra_args'][i+1] = 'inference_31b_isolated_budget.IsolatedBudgetScheduler'
        return value
    benchmark.normalize = configured


def screen(selected, config, directory, worker, *, clock, spec):
    began = clock(); prompts = histories(spec); folder = directory/'natural_pipeline'; folder.mkdir()
    phases = {}; lock = threading.Lock()
    (folder/'actual_workers.json').write_text(json.dumps(pipeline.b1.actual_workers(spec['serving_gpu_uuids']), indent=2)+'\n')
    def observe(name):
        reply = post(config['port'], 'collective_rpc', dict(method='gemma31b_partition_witness', timeout=30))
        (folder/(name+'.json')).write_text(json.dumps(reply, indent=2)+'\n')
        policy.verify_policy(reply['results']); partition.verify_placement(reply['results'], spec['pp_layer_partition'])
    def metrics(name):
        with urlopen(f'http://127.0.0.1:{config["port"]}/metrics', timeout=20) as response:
            raw = response.read().decode()
        values = parse_metrics(raw)
        (folder/(name+'.metrics.json')).write_text(json.dumps(dict(raw=raw, metrics=values), indent=2)+'\n')
        counters = [v for k, v in values.items() if k.startswith('vllm:num_preemptions_total{')]
        if not counters or any(v != 0 for v in counters):
            raise ValueError('Require zero raw preemptions')
    observe('before')
    with (folder/'requests.jsonl').open('w') as requests, (folder/'responses.jsonl').open('w') as responses:
        for phase, isolated in PHASES:
            if clock()-began >= 980:
                raise TimeoutError('Retain incomplete natural screen at the admission deadline')
            temporary = directory/'request_pipeline_mode.tmp'
            temporary.write_text(json.dumps(dict(phase=phase, isolated=isolated, token_budget=1024)))
            temporary.replace(directory/'request_pipeline_mode.json'); metrics(phase+'_before')
            def execute(index):
                payload = dict(model=config['model'], prompt=prompts[index], add_special_tokens=False,
                    temperature=0., seed=42, max_tokens=2048, return_token_ids=True,
                    return_tokens_as_token_ids=True, logprobs=5)
                with lock:
                    requests.write(json.dumps(dict(phase=phase, session=index, payload=payload))+'\n'); requests.flush()
                before = time.monotonic_ns(); reply = post(config['port'], 'v1/completions', payload)
                row = dict(phase=phase, session=index, before_ns=before, after_ns=time.monotonic_ns(), reply=reply)
                with lock:
                    responses.write(json.dumps(row)+'\n'); responses.flush()
                choice = original.choices(reply, [prompts[index]], 2048)[0]
                if not matched([row], [row]) or any(len(v) != 5 for v in choice['logprobs']['top_logprobs']):
                    raise ValueError('Nonfinite, cached or incomplete natural reply')
                return row
            start = clock()
            if isolated:
                with ThreadPoolExecutor(max_workers=6) as pool:
                    rows = list(pool.map(execute, range(6)))
            else:
                rows = list(map(execute, range(6)))
            end = clock(); metrics(phase+'_after')
            phases[phase] = dict(start_monotonic=start, end_monotonic=end, wall_seconds=end-start, responses=rows)
            (folder/(phase+'.json')).write_text(json.dumps(phases[phase], indent=2)+'\n')
            if phase != PHASES[0][0]:
                frozen_match(phases[PHASES[0][0]]['responses'], rows)
    observe('after')
    steps = list(map(json.loads, (directory/'request_pipeline_steps.jsonl').read_text().splitlines()))
    for phase, isolated in PHASES:
        useful = [r for r in steps if r['phase'] == phase and r['total_tokens']]
        if not useful or any(r['isolated'] != isolated or r['token_budget'] != 1024 or
                not 0 < r['total_tokens'] <= 1024 or len(r['scheduled']) != 1 or r['pipeline_batches'] != 7 for r in useful):
            raise ValueError('Missing actual singleton/1K-cap/seven-slot execution')
        if isolated and max(r['running'] for r in useful) < 2:
            raise ValueError('Candidate never admitted concurrent real requests')
    end = clock(); wait_for_board_tail(directory/'performance/boards.csv', end, spec['serving_gpu_uuids'])
    counts = {name: [len(r['reply']['choices'][0]['token_ids']) for r in p['responses']] for name, p in phases.items()}
    result = dict(completed=True, promoted=False, budget_exhausted=False, frozen_natural_history_screen_passed=True,
        phase_wall_seconds={k: p['wall_seconds'] for k, p in phases.items()}, generated_token_counts=counts,
        conservative_gain=min(phases[n]['wall_seconds'] for n in ('serial_before', 'serial_after'))/phases['isolated6']['wall_seconds'],
        natural_reply_at_least512_tokens_observed=any(n >= 512 for n in counts['isolated6']),
        measured_responses=18, measured_minutes=(end-began)/60, full_quality_qualified=False,
        sustained_50pct_qualified=False, ADK_actor_executed=False, valid_10minute_workload=False,
        scope='Original six first-turn real actor histories, natural2048 cap/greedy42, serial/concurrent6/serial. '
              'Same-engine frozen numerical/repeat diagnostic only; generated replies are not fed into retained turns. '
              'Native actor/SWE acceptance retains its original sampling, long generation cap, tools and closed-loop histories. '
              'No full corpus, task-quality, sustained600s or final native workload claim. No warmup excluded from these short phase times.')
    (directory/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def readout(args, spec):
    directory = Path(json.loads((args.output/'campaign_location.json').read_text())['directory'])
    folder = directory/'natural_pipeline'; prompts = histories(spec)
    ledger = coefficients(json.loads((Path(spec['overrides']['model_dir'])/'config.json').read_text()))
    report = {}
    for name, _ in PHASES:
        phase = json.loads((folder/(name+'.json')).read_text()); start, end = phase['start_monotonic'], phase['end_monotonic']
        generated = [len(r['reply']['choices'][0]['token_ids']) for r in phase['responses']]
        work = sum(request_flops(ledger, len(p), 0, n)['total'] for p, n in zip(prompts, generated, strict=True))
        before = json.loads((folder/(name+'_before.metrics.json')).read_text())['metrics']
        after = json.loads((folder/(name+'_after.metrics.json')).read_text())['metrics']
        def delta(metric):
            keys = [k for k in after if k.startswith('vllm:'+metric+'{')]
            if not keys or any(k not in before for k in keys):
                raise ValueError('Missing native phase metrics')
            return sum(after[k]-before[k] for k in keys)
        if any(delta(m+'_count') != 6 for m in ('request_prefill_time_seconds', 'request_decode_time_seconds')):
            raise ValueError('Require exactly six server phase observations')
        prefill, decode = (delta(m+'_sum') for m in ('request_prefill_time_seconds', 'request_decode_time_seconds'))
        report[name] = dict(wall_seconds=end-start, useful_FLOPs=work,
            useful_BF16_reference_MFU_pct=100*work/((end-start)*sum(BF16_FP32_ACCUM_TFLOPS)*1e12),
            uncached_prefill_tokens_per_full_wall_second=sum(map(len, prompts))/(end-start),
            output_tokens_per_full_wall_second=sum(generated)/(end-start),
            prefill_tokens_per_summed_server_prefill_second=sum(map(len, prompts))/prefill,
            decode_queries_excluding_first_per_summed_server_decode_second=(sum(generated)-6)/decode,
            summed_server_prefill_seconds=prefill, summed_server_decode_seconds=decode,
            hardware=hardware(directory/'performance', start, end, spec['serving_gpu_uuids']),
            power_energy=boards(directory/'performance/boards.csv', start, end, spec['serving_gpu_uuids']))
    (args.output/'diagnostic_measurement.json').write_text(json.dumps(report, indent=2)+'\n')


def run(args, spec):
    from gpu_queue import UUIDS
    if os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') != UUIDS:
        raise ValueError('Require the exact exclusive six-GPU lease, excludingGPU6')
    cache = policy.base.contract(spec); histories(spec)
    module = Path(spec['isolated_budget_module'])
    if module.parent != Path(spec['scheduler_module']).parent or sha(module) != spec['isolated_budget_module_sha256']:
        raise ValueError('Isolated-budget scheduler source changed')
    def setup(benchmark):
        configure(benchmark, spec, cache)
        benchmark.campaign = lambda *a, **kw: screen(*a, **kw, spec=spec)
    path = args.output.parent/'whole_job_boards.csv'; sampler = Sampler(path, UUIDS); start = None
    try:
        first_samples(path, UUIDS); start = time.monotonic()
        run_with_quality_counter_budget(lambda: pipeline.native.run(args, spec, configure=setup))
    finally:
        end = time.monotonic()
        try:
            tail = wait_for_board_tail(path, end, UUIDS)
        except Exception as error:
            tail = dict(failed=True, error=str(error))
        sampler.close()
        (args.output.parent/'whole_job_window.json').write_text(json.dumps(dict(
            start_monotonic=start, end_monotonic=end, board_tail=tail,
            scope='Whole cold model launch through cleanup; separate from post-ready counters.'), indent=2)+'\n')
    readout(args, spec)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', required=True, type=Path); parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(); run(args, json.loads(args.spec.read_text()))
