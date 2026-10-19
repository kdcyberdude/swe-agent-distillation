"""Bounded profile of the quality-qualified native 31B PP6 single-request policy."""
import argparse
import copy
import json
from pathlib import Path
import runpy
import time
from urllib.request import urlopen

import inference_adk_31b_b1_functional as b1
import inference_adk_31b_functional as original
import inference_adk_31b_qualified_native_10m as qualified
import inference_adk_campaign_10m as native
from inference_adk_flops import coefficients, request_flops
from inference_adk_metrics import parse_metrics
from inference_adk_readout_10m import BF16_FP32_ACCUM_TFLOPS, boards, hardware, metric
from inference_adk_request_screen import matched, post, sha


PROFILER = dict(profiler='torch', torch_profiler_dir='/kaggle/working/qualified_pp6_profile',
    torch_profiler_with_stack=False, torch_profiler_with_memory=False,
    torch_profiler_record_shapes=False, ignore_frontend=True, max_iterations=25)
SELECTED = ((0, 0), (5, 0))


def reference_rows(spec):
    return [row for line in Path(spec['history_reference']).read_text().splitlines()
            if (row := json.loads(line))['phase'] == 'before']


def contract(spec):
    cache = qualified.contract(spec)
    for key in ('data', 'history_reference'):
        if sha(Path(spec[key])) != spec[key + '_sha256']:
            raise ValueError('Qualified profile input changed: ' + key)
    data = json.loads(Path(spec['data']).read_text())
    if len(data['sessions']) != 6 or any(len(s['turns']) != 3 or any(
            not t['prompt_token_ids'] or len(t['prompt_token_ids']) + 128 > 32768
            for t in s['turns']) for s in data['sessions']):
        raise ValueError('Require the six original growing 32K histories')
    reference = reference_rows(spec)
    if len(reference) != 18 or {(r['session'], r['turn']) for r in reference} != {
            (i, t) for i in range(6) for t in range(3)}:
        raise ValueError('Require the complete qualified B1 history reference')
    audit = json.loads(Path(spec['native_full_quality']).read_text())
    prefix = Path(spec['history_audit'])
    if audit['source_sha256'].get(str(prefix)) != sha(prefix):
        raise ValueError('History audit is not bound to the full quality audit')
    if json.loads(prefix.read_text())['source_sha256'].get(spec['history_reference']) != spec['history_reference_sha256']:
        raise ValueError('History reference is not bound to the full quality audit')
    return cache


def screen(selected, config, directory, worker, *, clock, spec):
    began = clock()
    folder = directory / 'pp6_profile'
    folder.mkdir()
    data = json.loads(Path(spec['data']).read_text())
    ledger = coefficients(json.loads((Path(config['model_dir']) / 'config.json').read_text()))
    phases = {}
    (folder / 'actual_workers_before.json').write_text(json.dumps(b1.actual_workers(spec['serving_gpu_uuids']), indent=2) + '\n')

    def metrics(label):
        with urlopen(f'http://127.0.0.1:{config["port"]}/metrics', timeout=20) as response:
            raw = response.read().decode()
        values = parse_metrics(raw)
        (folder / (label + '.metrics.json')).write_text(json.dumps(dict(raw=raw, metrics=values), indent=2) + '\n')
        counters = [v for k, v in values.items() if k.startswith('vllm:num_preemptions_total{')]
        if not counters or any(v != 0 for v in counters):
            raise ValueError('Missing or nonzero preemption counter')
        return values

    with (folder / 'requests.jsonl').open('w') as requests, (folder / 'responses.jsonl').open('w') as responses:
        def execute(phase, index, turn):
            prompt = data['sessions'][index]['turns'][turn]['prompt_token_ids']
            payload = dict(model=config['model'], prompt=prompt, add_special_tokens=False,
                temperature=0., seed=42, max_tokens=128, min_tokens=128, ignore_eos=True,
                return_token_ids=True, return_tokens_as_token_ids=True, logprobs=5)
            requests.write(json.dumps(dict(phase=phase, session=index, turn=turn, payload=payload)) + '\n')
            requests.flush()
            before = time.monotonic_ns()
            reply = post(config['port'], 'v1/completions', payload)
            row = dict(phase=phase, session=index, turn=turn, before_ns=before,
                after_ns=time.monotonic_ns(), reply=reply)
            responses.write(json.dumps(row) + '\n')
            responses.flush()
            choice = original.choices(reply, [prompt], 128)[0]
            if len(choice['token_ids']) != 128 or not matched([row], [row]):
                raise ValueError('Require complete finite fixed128/top5 uncached work')
            if any(len(values) != 5 for values in choice['logprobs']['top_logprobs']):
                raise ValueError('Require all five logprobs per generated token')
            return row

        metrics('before_warmup')
        execute('warmup', 0, 0)
        for phase in ('before', 'profile', 'after'):
            first = metrics(phase + '_before')
            start = clock()
            rows = []
            for index, turn in SELECTED:
                capture = phase == 'profile' and (index, turn) == SELECTED[-1]
                if capture:
                    post(config['port'], 'start_profile')
                try:
                    rows.append(execute(phase, index, turn))
                finally:
                    if capture:
                        post(config['port'], 'stop_profile')
            end = clock()
            last = metrics(phase + '_after')
            phases[phase] = dict(start_monotonic=start, end_monotonic=end,
                wall_seconds=end-start, responses=rows)
            for name in ('request_prefill_time_seconds', 'request_decode_time_seconds'):
                keys = {k for k in first if k.startswith('vllm:' + name + '_sum')}
                if not keys or not keys <= last.keys() or any(last[k] < first[k] for k in keys):
                    raise ValueError('Missing or reset request timing histogram')
                if metric(last, name + '_count') - metric(first, name + '_count') != len(SELECTED):
                    raise ValueError('Timing histogram does not cover both completed requests')
                phases[phase][name] = metric(last, name + '_sum') - metric(first, name + '_sum')
            phases[phase]['useful_matrix_FLOPs'] = sum(request_flops(ledger,
                len(data['sessions'][i]['turns'][t]['prompt_token_ids']), 0, 128)['total'] for i, t in SELECTED)
            (folder / (phase + '.json')).write_text(json.dumps(phases[phase], indent=2) + '\n')

    reference = reference_rows(spec)
    by_key = {(r['session'], r['turn']): r for r in reference}
    expected = [by_key[key] for key in SELECTED]
    checks = {name: matched(expected, value['responses']) and all(
        a['reply']['choices'][0]['text'] == b['reply']['choices'][0]['text'] and
        a['reply']['choices'][0]['finish_reason'] == b['reply']['choices'][0]['finish_reason']
        for a, b in zip(expected, value['responses'], strict=True)) for name, value in phases.items()}
    (folder / 'actual_workers_after.json').write_text(json.dumps(b1.actual_workers(spec['serving_gpu_uuids']), indent=2) + '\n')
    summary = dict(completed=True, promoted=False, reference_matches=checks,
        profile_preserves_frozen_outputs=all(checks.values()), responses=7,
        measured_minutes=(clock()-began)/60, budget_exhausted=False,
        valid_10minute_workload=False, full_candidate_quality_qualified=False,
        scope='Qualified native TP1/PP6 B1 policy, original QAT/BF16/32K/seed42/.8/APCoff. '
              'Two real histories before/profile/after plus warmup; one capture on the long history, '
              'at most25 engine iterations. Do not restart native Kineto in this engine. '
              'Profiler time/export overhead is diagnostic only. Exact tokens/text/finish/top5/5e-4, '
              'zero cached tokens and preemptions remain binding. No new full-quality or sustained MFU claim.')
    (directory / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    if not all(checks.values()):
        raise ValueError('Profile configuration changed qualified B1 outputs')
    return summary


def run(args, spec):
    cache = contract(spec)

    def setup(benchmark):
        normalize = benchmark.normalize
        def profiled(config, prepared=None):
            value = normalize(config, prepared)
            value['vllm_extra_args'] = copy.deepcopy(value['vllm_extra_args']) + ['--profiler-config', json.dumps(PROFILER)]
            return value
        benchmark.normalize = profiled
        benchmark.campaign = lambda *a, **kw: screen(*a, **kw, spec=spec)
        qualified.configure(benchmark, spec['serving_gpu_uuids'], cache)

    try:
        native.run(args, spec, configure=setup)
        directory = Path(json.loads((args.output / 'campaign_location.json').read_text())['directory'])
        report = {}
        prompts = json.loads(Path(spec['data']).read_text())['sessions']
        for name in ('before', 'profile', 'after'):
            phase = json.loads((directory / 'pp6_profile' / (name + '.json')).read_text())
            start, end = phase['start_monotonic'], phase['end_monotonic']
            report[name] = dict(wall_seconds=end-start,
                useful_BF16_reference_MFU_pct=100 * phase['useful_matrix_FLOPs'] / ((end-start)*sum(BF16_FP32_ACCUM_TFLOPS)*1e12),
                uncached_prefill_tokens_per_server_second=sum(len(prompts[i]['turns'][t]['prompt_token_ids']) for i, t in SELECTED) / phase['request_prefill_time_seconds'],
                decode_tokens_excluding_first_per_server_second=254 / phase['request_decode_time_seconds'],
                hardware=hardware(directory / 'performance', start, end, spec['serving_gpu_uuids']),
                power_energy=boards(directory / 'performance/boards.csv', start, end, spec['serving_gpu_uuids']))
        (args.output / 'diagnostic_measurement.json').write_text(json.dumps(dict(phases=report,
            sustained_50pct_qualified=False, scope='Short fixed-work diagnostic; profiled phase includes instrumentation/export. '
            'Unprofiled phases also use a profiler-configured engine; neither replaces the real600s actor baseline.'), indent=2) + '\n')
    finally:
        retain = runpy.run_path(spec['retainer'])['retain']
        location = args.output / 'campaign_location.json'
        if location.exists():
            retain(Path(json.loads(location.read_text())['directory']), Path(spec['retained_run']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    run(args, json.loads(args.spec.read_text()))
