"""Same-engine native/request-isolated/native PP6 throughput and quality screen."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time
from urllib.request import urlopen

import inference_adk_31b_b1_functional as b1
import inference_adk_31b_functional as original
import inference_adk_31b_qualified_native_10m as qualified
import inference_adk_campaign_10m as native
from inference_adk_flops import coefficients, request_flops
from inference_adk_metrics import parse_metrics
from inference_adk_readout_10m import BF16_FP32_ACCUM_TFLOPS, boards, hardware
from inference_adk_request_screen import matched, post, sha


def contract(spec):
    cache = qualified.contract(spec)
    for key in ('data','scheduler_module'):
        if sha(Path(spec[key])) != spec[key+'_sha256']:
            raise ValueError('Original history or isolated scheduler source changed')
    data = json.loads(Path(spec['data']).read_text())
    if len(data['sessions'])!=6 or any(len(s['turns'])!=3 or any(
            not t['prompt_token_ids'] or len(t['prompt_token_ids'])+128>32768
            for t in s['turns']) for s in data['sessions']):
        raise ValueError('Preserve all18 original growing histories')
    return cache


def screen(selected,config,directory,worker,*,clock,spec):
    began = clock()
    folder = directory/'request_pipeline_screen'
    folder.mkdir()
    data = json.loads(Path(spec['data']).read_text())
    phases = {}
    lock = threading.Lock()
    (folder/'actual_workers.json').write_text(json.dumps(b1.actual_workers(spec['serving_gpu_uuids']),indent=2)+'\n')
    def metrics(label):
        with urlopen(f'http://127.0.0.1:{config["port"]}/metrics',timeout=20) as response:
            raw = response.read().decode()
        values = parse_metrics(raw)
        (folder/(label+'.metrics.json')).write_text(json.dumps(dict(raw=raw,metrics=values),indent=2)+'\n')
        counters = [v for k,v in values.items() if k.startswith('vllm:num_preemptions_total{')]
        if not counters or any(v!=0 for v in counters):
            raise ValueError('Require zero raw preemptions')
    with (folder/'requests.jsonl').open('w') as requests,(folder/'responses.jsonl').open('w') as responses:
        for phase,isolated in [('native_before',False),('isolated6',True),('native_after',False)]:
            temporary = directory/'request_pipeline_mode.tmp'
            temporary.write_text(json.dumps(dict(phase=phase,isolated=isolated)))
            temporary.replace(directory/'request_pipeline_mode.json')
            metrics(phase+'_before')
            def execute(pair,warmup=False):
                index,turn = pair
                prompt = data['sessions'][index]['turns'][turn]['prompt_token_ids']
                payload = dict(model=config['model'],prompt=prompt,add_special_tokens=False,temperature=0.,seed=42,
                    max_tokens=128,min_tokens=128,ignore_eos=True,return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5)
                with lock:
                    requests.write(json.dumps(dict(phase=phase,warmup=warmup,session=index,turn=turn,payload=payload))+'\n')
                    requests.flush()
                before = time.monotonic_ns()
                reply = post(config['port'],'v1/completions',payload)
                row = dict(phase=phase,warmup=warmup,session=index,turn=turn,before_ns=before,after_ns=time.monotonic_ns(),reply=reply)
                with lock:
                    responses.write(json.dumps(row)+'\n')
                    responses.flush()
                choice = original.choices(reply,[prompt],128)[0]
                if len(choice['token_ids'])!=128 or not matched([row],[row]) or any(
                        len(v)!=5 for v in choice['logprobs']['top_logprobs']):
                    raise ValueError('Incomplete or nonfinite fixed128/top5/uncached work')
                return row
            execute((0,0),True)
            start = clock()
            rows = []
            for turn in range(3):
                pairs = [(index,turn) for index in range(6)]
                if isolated:
                    with ThreadPoolExecutor(max_workers=6) as pool:
                        rows.extend(pool.map(execute,pairs))
                else:
                    rows.extend(map(execute,pairs))
            end = clock()
            metrics(phase+'_after')
            phases[phase] = dict(start_monotonic=start,end_monotonic=end,wall_seconds=end-start,responses=rows)
            (folder/(phase+'.json')).write_text(json.dumps(phases[phase],indent=2)+'\n')
    before,candidate,after = [phases[k] for k in ('native_before','isolated6','native_after')]
    checks = {name:matched(before['responses'],value['responses']) and all(
        a['reply']['choices'][0][key]==b['reply']['choices'][0][key]
        for a,b in zip(before['responses'],value['responses'],strict=True) for key in ('text','finish_reason'))
        for name,value in [('candidate',candidate),('native_repeat',after)]}
    steps = [json.loads(line) for line in (directory/'request_pipeline_steps.jsonl').read_text().splitlines()]
    candidate_steps = [r for r in steps if r['phase']=='isolated6' and r['total_tokens']]
    if not candidate_steps or any(not r['isolated'] or len(r['scheduled'])!=1 or r['pipeline_batches']!=7 for r in candidate_steps):
        raise ValueError('Require actual nonempty single-request native pipeline batches')
    summary = dict(completed=True,promoted=False,paired_frozen_screen_passed=all(checks.values()),checks=checks,
        phase_wall_seconds={k:v['wall_seconds'] for k,v in phases.items()},measured_responses=54,warmup_responses=3,
        conservative_gain=min(before['wall_seconds'],after['wall_seconds'])/candidate['wall_seconds'] if all(checks.values()) else None,
        observed_single_request_candidate_batches=len(candidate_steps),
        measured_minutes=(clock()-began)/60,budget_exhausted=False,valid_10minute_workload=False,
        full_candidate_quality_qualified=False,sustained_50pct_qualified=False,
        scope='Same-engine native/one-request model batches/native. Six independent HTTP requests overlap only in candidate. '
            'Original18histories/128greedy42/top5/5e-4/cache0/preempt0 and originalPP6 matrices/precision unchanged. '
            'Changes two native scheduler admission predicates and round-robin running order; all native KV/result dependencies retained. '
            'Short fixed-work aggregate gain only; full1458-correct no-loss functional gate and real600s actor windows remain required.')
    (directory/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    if not all(checks.values()):
        raise ValueError('Request-isolated pipeline failed frozen matched-response gates')
    return summary


def configure(benchmark,spec,cache,*,isolated=False):
    normalize = benchmark.normalize
    def configured(config,prepared=None):
        value = normalize(config,prepared)
        value['vllm_extra_args'] = list(value['vllm_extra_args'])+[
            '--scheduler-cls','inference_31b_request_pipeline.RequestPipelineScheduler']
        return value
    benchmark.normalize = configured
    qualified.configure(benchmark,spec['serving_gpu_uuids'],cache)
    docker = benchmark.docker_command
    def mounted(config,prepared,directory,name):
        (directory/'request_pipeline_mode.json').write_text(json.dumps(dict(phase='startup',isolated=isolated)))
        command = docker(config,prepared,directory,name)
        index = command.index('--entrypoint')
        command[index:index] = ['-v',str(Path(spec['scheduler_module']).parent)+':/request_pipeline:ro','-e','PYTHONPATH=/request_pipeline']
        return command
    benchmark.docker_command = mounted


def run(args,spec):
    cache = contract(spec)
    def setup(benchmark):
        configure(benchmark,spec,cache)
        benchmark.campaign = lambda *a,**kw:screen(*a,**kw,spec=spec)
    native.run(args,spec,configure=setup)
    directory = Path(json.loads((args.output/'campaign_location.json').read_text())['directory'])
    data = json.loads(Path(spec['data']).read_text())
    ledger = coefficients(json.loads((Path(spec['overrides']['model_dir'])/'config.json').read_text()))
    work = sum(request_flops(ledger,len(turn['prompt_token_ids']),0,128)['total'] for session in data['sessions'] for turn in session['turns'])
    report = {}
    for name in ('native_before','isolated6','native_after'):
        phase = json.loads((directory/'request_pipeline_screen'/(name+'.json')).read_text())
        start,end = phase['start_monotonic'],phase['end_monotonic']
        report[name] = dict(useful_BF16_reference_MFU_pct=100*work/((end-start)*sum(BF16_FP32_ACCUM_TFLOPS)*1e12),
            output_tokens_per_wall_second=18*128/(end-start),
            hardware=hardware(directory/'performance',start,end,spec['serving_gpu_uuids']),
            power_energy=boards(directory/'performance/boards.csv',start,end,spec['serving_gpu_uuids']))
    (args.output/'diagnostic_measurement.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args = parser.parse_args()
    run(args,json.loads(args.spec.read_text()))
