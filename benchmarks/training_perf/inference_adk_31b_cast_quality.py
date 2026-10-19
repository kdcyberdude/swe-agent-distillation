"""One fixed serial-B1 shard of the original1501-case cast-policy quality gate."""
import argparse
import json
import os
from pathlib import Path
import time
from urllib.request import urlopen

import inference_adk_31b_cast_policy_prefix as policy
from inference_adk_31b_functional import CAPS, choices
from inference_adk_metrics import parse_metrics
from inference_adk_power_tail import wait_for_board_tail
from inference_adk_request_screen import post, sha
from inference_quality import code_answer, datasets, numeric_answer, sandbox
from telemetry import Sampler


def quality_timing(spec):
    pair=spec.get('quality_deadline_seconds',560),spec.get('quality_counter_lifetime_seconds',660)
    if any(type(v) is not int for v in pair) or pair not in ((560,660),(980,1100)):
        raise ValueError('Require a prospective bounded quality deadline and collector lifetime')
    return pair


def first_samples(path, uuids):
    initial = time.monotonic(); deadline = initial+3
    while not path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError('Whole-job sampler did not create its telemetry file')
        time.sleep(.01)
    return wait_for_board_tail(path, initial, uuids)


def context(spec):
    quality_timing(spec)
    for key in ('quality_admission', 'full_quality_plan'):
        path = Path(spec[key])
        if sha(path) != spec[key+'_sha256']:
            raise ValueError('Full-quality admission or fixed partition changed')
    admission = json.loads(Path(spec['quality_admission']).read_text())
    if (not admission['independent_short_evidence_passed'] or admission['measurements']['budget1024']['useful_BF16_reference_MFU_pct'] <= 50
            or admission['conservative_gain'] < 1.1 or not admission['quality']['short_canary_public_repeat_passed']):
        raise ValueError('Require independently passed changed-policy performance/quality before full evaluation')
    weight = Path(spec['overrides']['model_dir'])/'model.safetensors'
    if ((weight.stat().st_size, weight.stat().st_mtime_ns) != (spec['weight_bytes'], spec['weight_mtime_ns'])
            or sha(weight.parent/'config.json') != spec['model_config_sha256']):
        raise ValueError('Google-verified checkpoint identity changed')
    cache = policy.base.contract(spec); data = datasets(spec)
    expected = [(kind, i) for kind, count in (('gsm8k', 1319), ('humaneval', 164), ('retrieval', 18)) for i in range(count)]
    if [(k, len(v)) for k, v in data.items()] != [('gsm8k', 1319), ('humaneval', 164), ('retrieval', 18)]:
        raise ValueError('Preserve every original dataset example')
    read = lambda path: [json.loads(line) for line in Path(path).read_text().splitlines()]
    inputs = read(spec['reference_requests']); reference = spec['b1_reference']
    for name, digest in reference['sha256'].items():
        if sha(Path(name)) != digest:
            raise ValueError('Qualified native B1 reference changed')
    stock = {(r['dataset'], r['index']): r for r in read(reference['outputs'])}
    scores = {(r['dataset'], r['index']): r['passed'] for r in read(reference['grades'])}
    if [(r['dataset'], r['index']) for r in inputs] != expected or set(stock) != set(scores) or set(scores) != set(expected) or sum(scores.values()) != 1458:
        raise ValueError('Preserve all1501 cases and1458 originally correct obligations')
    bykey = {(r['dataset'], r['index']): r['prompt_token_ids'] for r in inputs}
    if any(not p or len(p)+CAPS[k[0]] > 32768 for k, p in bykey.items()):
        raise ValueError('Preserve original useful prompts and natural32K caps')
    plan = json.loads(Path(spec['full_quality_plan']).read_text())
    flattened = [(r['dataset'], r['zero_based_dataset_index']) for g in plan['proposed_shards'] for r in g['cases']]
    if flattened != expected or type(spec['shard_number']) is not int or not 0 <= spec['shard_number'] < len(plan['proposed_shards']):
        raise ValueError('Fixed shard partition is incomplete, duplicated or reordered')
    group = plan['proposed_shards'][spec['shard_number']]
    selected = [(r['dataset'], r['zero_based_dataset_index']) for r in group['cases']]
    offset = spec.get('case_offset', 0)
    if type(offset) is not int or not 0 <= offset < len(selected):
        raise ValueError('Invalid fixed-case continuation offset')
    return cache, (data, bykey, stock, scores, selected[offset:])


def screen(selected, config, directory, worker, *, clock, spec, context):
    data, inputs, stock, scores, cases = context
    deadline_seconds,counter_seconds=quality_timing(spec)
    began = clock(); folder = directory/'quality_shard'; folder.mkdir(); phase = 'quality_shard_'+str(spec['shard_number'])
    temporary = directory/'request_pipeline_mode.tmp'; temporary.write_text(json.dumps(dict(phase=phase, isolated=False, token_budget=1024)))
    temporary.replace(directory/'request_pipeline_mode.json')
    owner_helper=policy.base.replay.diagnostic.canary.target.partition.original.pipeline.b1
    owners=owner_helper.actual_workers(spec['serving_gpu_uuids'])
    (folder/'actual_workers.json').write_text(json.dumps(dict(workers=owners,helper_sha256=sha(Path(owner_helper.__file__)),
        scope='Read-only actual six PP-rank/UUID/PID snapshot after model readiness, before quality requests.'),indent=2)+'\n')
    def observe(name):
        reply = post(config['port'], 'collective_rpc', dict(method='gemma31b_partition_witness', timeout=30))
        (folder/(name+'.json')).write_text(json.dumps(reply, indent=2)+'\n')
        policy.verify_policy(reply['results']); policy.base.replay.diagnostic.canary.target.partition.verify_placement(reply['results'], spec['pp_layer_partition'])
    def metrics(name):
        with urlopen(f'http://127.0.0.1:{config["port"]}/metrics', timeout=20) as response:
            raw = response.read().decode()
        values = parse_metrics(raw); (folder/(name+'.metrics.json')).write_text(json.dumps(dict(raw=raw, metrics=values), indent=2)+'\n')
        counts = [v for k, v in values.items() if k.startswith('vllm:num_preemptions_total{')]
        if not counts or any(v != 0 for v in counts):
            raise ValueError('Require original unpreempted quality execution')
    observe('before'); metrics('before'); grades = []; losses = []; expired = False
    with (folder/'requests.jsonl').open('x') as requests, (folder/'responses.jsonl').open('x') as responses, (folder/'grades.jsonl').open('x') as outcomes:
        for kind, index in cases:
            if clock()-began >= deadline_seconds:
                expired = True; break
            key = kind, index; call = len(grades)+1; prompt = inputs[key]
            payload = dict(model=config['model'], prompt=prompt, add_special_tokens=False, temperature=0., seed=42, max_tokens=CAPS[kind], return_token_ids=True)
            requests.write(json.dumps(dict(call=call, dataset=kind, index=index, payload=payload))+'\n'); requests.flush()
            start = time.monotonic_ns(); reply = post(config['port'], 'v1/completions', payload)
            responses.write(json.dumps(dict(call=call, before_ns=start, after_ns=time.monotonic_ns(), reply=reply))+'\n'); responses.flush()
            choice = choices(reply, [prompt], CAPS[kind])[0]
            exact = all(choice[k] == stock[key][k] for k in ('token_ids', 'text'))
            if exact:
                passed = scores[key]
            elif kind == 'humaneval':
                passed = sandbox(code_answer(choice['text'], data[kind][index]), data[kind][index], spec['docker_image'])
            else:
                answer = numeric_answer(choice['text']); passed = answer is not None and answer == numeric_answer(data[kind][index]['answer'])
            row = dict(call=call, dataset=kind, index=index, original_B1_passed=scores[key], candidate_passed=bool(passed), original_B1_tokens_text_identical=exact,
                       prompt_tokens=len(prompt), generated_tokens=len(choice['token_ids']))
            grades.append(row); outcomes.write(json.dumps(row)+'\n'); outcomes.flush()
            (folder/'progress.json').write_text(json.dumps(dict(completed_responses=len(grades), selected_cases=len(cases), last_case=dict(dataset=kind, index=index)))+'\n')
            if scores[key] and not passed:
                losses.append(dict(dataset=kind, index=index)); break
    metrics('after'); observe('after')
    steps = [r for r in map(json.loads, (directory/'request_pipeline_steps.jsonl').read_text().splitlines()) if r['phase'] == phase and r['total_tokens']]
    if grades and (not steps or any(r['isolated'] or r['token_budget'] != 1024 or r['total_tokens'] > 1024 or len(r['scheduled']) != 1 or r['pipeline_batches'] != 7 for r in steps)):
        raise ValueError('Changed native1K cap/serial singleton/seven-slot execution')
    end = clock(); tail = wait_for_board_tail(directory/'performance/boards.csv', end, spec['serving_gpu_uuids'])
    result = dict(completed=True, shard_number=spec['shard_number'], case_offset=spec.get('case_offset', 0), selected_cases=len(cases),
                  completed_responses=len(grades), all_selected_cases_completed=len(grades) == len(cases), native_correct_candidate_incorrect=losses,
                  shard_no_loss=len(grades) == len(cases) and not losses, budget_exhausted=expired, measured_minutes=(clock()-began)/60,
                  quality_start_monotonic=began, quality_end_monotonic=end, board_tail=tail,
                  maximum_actual_scheduled_tokens=max((r['total_tokens'] for r in steps), default=0), actual_full1K_batches_observed=any(r['total_tokens'] == 1024 for r in steps),
                  quality_deadline_seconds=deadline_seconds,quality_counter_lifetime_seconds=counter_seconds,
                  full_quality_qualified=False, sustained_50pct_qualified=False, valid_10minute_workload=False, ADK_actor_executed=False, promoted=False,
                  scope='One fixed canonical shard only. Serial original greedy42/naturalcaps/QAT/BF16/32K/native1K/cast-preserving PP6. First recorded responses only; original-correct loss stops evaluation. All1501 first responses/1458 obligations remain required across shards. Short prompts need not fill1K. No full-corpus qualification from one shard.')
    for path in (folder/'result.json', directory/'summary.json'):
        path.write_text(json.dumps(result, indent=2)+'\n')
    return result


def run(args, spec):
    from gpu_queue import UUIDS
    if os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') != UUIDS:
        raise ValueError('Require the exact six-GPU lease, excludingGPU6')
    cache, values = context(spec)
    def setup(benchmark):
        policy.base.configure(benchmark, spec, cache, policy=policy.POLICY, extension=policy.EXTENSION)
        benchmark.campaign = lambda *a, **kw: screen(*a, **kw, spec=spec, context=values)
    # Whole-model cold-start/cleanup energy is retained separately from the
    # post-ready operation window; this never extends hardware-counter coverage.
    path = args.output.parent/'whole_job_boards.csv'; sampler = Sampler(path, UUIDS)
    start = None
    try:
        first_samples(path, UUIDS); start = time.monotonic()
        def operation():
            return policy.base.replay.diagnostic.canary.target.partition.original.pipeline.native.run(args, spec, configure=setup)
        if quality_timing(spec)==(980,1100):
            from inference_adk_quality_counter_budget import run_with_quality_counter_budget
            run_with_quality_counter_budget(operation)
        else:
            operation()
    finally:
        end = time.monotonic()
        try:
            tail = wait_for_board_tail(path, end, UUIDS)
        except Exception as error:
            tail = dict(failed=True, error=str(error))
        sampler.close()
        (args.output.parent/'whole_job_window.json').write_text(json.dumps(dict(start_monotonic=start, end_monotonic=end, board_tail=tail,
            scope='Whole cold model launch through native cleanup, exact six leased boards; separate from post-ready quality/counter intervals.'), indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', required=True, type=Path); parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(); run(args, json.loads(args.spec.read_text()))
