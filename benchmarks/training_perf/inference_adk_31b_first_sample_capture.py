"""Locate the native mixed-history first-sample difference; no actor/perf claim."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time

import inference_adk_31b_mtp4_cached_isolated_history as cached
import inference_adk_31b_mtp4_native as mtp
import inference_adk_31b_natural_pipeline as history
from inference_adk_request_screen import sha

EXTENSION = 'inference_31b_first_sample_capture.FirstSampleCaptureWitness'


def configure(benchmark,spec,cache):
    cached.configure(benchmark,spec,cache)
    normalize = benchmark.normalize
    def configured(config,prepared=None):
        value = normalize(config,prepared); args = value['vllm_extra_args']
        index = args.index('--scheduler-cls')+1
        assert args[index] == cached.base.SCHEDULER; args[index] = mtp.SCHEDULER
        index = args.index('--worker-extension-cls')+1
        assert args[index] == mtp.EXTENSION; args[index] = EXTENSION
        return value
    benchmark.normalize = configured


def histories(config,directory,spec,*,clock):
    prompts = history.histories(spec); folder = directory/'first_sample_probe'; folder.mkdir()
    phases = {}; lock = threading.Lock()
    with (folder/'requests.jsonl').open('w') as requests,(folder/'responses.jsonl').open('w') as responses:
        for phase,concurrent in (('serial_before',False),('isolated6',True)):
            temporary = directory/'request_pipeline_mode.tmp'
            temporary.write_text(json.dumps(dict(phase=phase,isolated=concurrent,token_budget=1024)))
            temporary.replace(directory/'request_pipeline_mode.json')
            def execute(index):
                payload = dict(model=config['model'],prompt=prompts[index],add_special_tokens=False,
                    temperature=0.,seed=42,max_tokens=2048,return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5)
                with lock:
                    requests.write(json.dumps(dict(phase=phase,session=index,payload=payload))+'\n'); requests.flush()
                before = time.monotonic_ns(); reply = history.post(config['port'],'v1/completions',payload)
                row = dict(phase=phase,session=index,before_ns=before,after_ns=time.monotonic_ns(),reply=reply)
                with lock:
                    responses.write(json.dumps(row)+'\n'); responses.flush()
                history.original.choices(reply,[prompts[index]],2048)
                if not history.matched([row],[row]): raise ValueError('Nonfinite/cached/incomplete original reply')
                return row
            start = clock()
            if concurrent:
                with ThreadPoolExecutor(max_workers=6) as pool: rows = list(pool.map(execute,range(6)))
            else: rows = list(map(execute,range(6)))
            phases[phase] = dict(responses=rows,start_monotonic=start,end_monotonic=clock())
            (folder/(phase+'.json')).write_text(json.dumps(phases[phase],indent=2)+'\n')
            if phase == 'serial_before':
                path = Path(spec['cache_pinned_frozen_reference'])
                assert sha(path) == spec['cache_pinned_frozen_reference_sha256']
                history.frozen_match(json.loads(path.read_text())['responses'],rows)
            else:
                # Keep the original token/text/finish/top5/5e-4 predicate. A
                # failing comparison is the diagnostic result, never promotion.
                try: history.frozen_match(phases['serial_before']['responses'],rows)
                except ValueError as error: return dict(original_frozen_gate_passed=False,numerical_failure=str(error),responses=12)
    return dict(original_frozen_gate_passed=True,numerical_failure=None,responses=12)


def screen(selected,config,directory,worker,*,clock,spec):
    began = clock()
    canary = mtp.NATIVE_SCREEN(selected,config,directory,worker,clock=clock,spec=spec)
    (directory/'mtp_bootstrap/summary.json').write_text(json.dumps(canary,indent=2)+'\n')
    if not canary['initialization_and_native_MTP_proof_passed']:
        raise ValueError('Original public8/repeat gate failed before capture')
    def capture(stop):
        reply = history.post(config['port'],'collective_rpc',dict(method='gemma31b_first_sample_capture',kwargs=dict(stop=stop),timeout=60))
        assert len(reply['results']) == 6 and sum(r['capture'] for r in reply['results']) == 1
        (directory/('first_sample_capture_'+('after' if stop else 'before')+'.json')).write_text(json.dumps(reply,indent=2)+'\n')
        return next(r for r in reply['results'] if r['capture'])
    capture(False)
    try: result = histories(config,directory,spec,clock=clock)
    finally: captured = capture(True)
    assert captured['counts'] == dict(serial_before=6,isolated6=6) and captured['native_methods_restored']
    runtime = history.post(config['port'],'collective_rpc',dict(method='gemma31b_mtp_witness',timeout=30,kwargs=dict(reset=False)))
    mtp.validate_runtime(runtime['results'],after=True)
    (directory/'first_sample_capture_runtime.json').write_text(json.dumps(runtime,indent=2)+'\n')
    choices = []
    normalize = lambda v:{k:x for k,x in v.items() if k not in ('time_taken_ms','triton_cache_hash')}
    for row in cached.cache.seed_rows(spec):
        file = directory/row['relative']; actual = json.loads(file.read_text())
        choices.append(dict(relative=row['relative'],sha256=sha(file),selected_config_matches=normalize(actual)==normalize(row['value'])))
    (directory/'first_sample_capture_cache.json').write_text(json.dumps(choices,indent=2)+'\n')
    assert len(choices) == 130 and all(r['selected_config_matches'] for r in choices)
    end = clock(); history.wait_for_board_tail(directory/'performance/boards.csv',end,spec['serving_gpu_uuids'])
    result.update(completed=True,promoted=False,budget_exhausted=False,measured_minutes=(end-began)/60,
        initialization_and_native_MTP_proof_passed=True,ADK_actor_executed=False,
        valid_10minute_workload=False,full_quality_qualified=False,sustained_50pct_qualified=False,
        scope='Read-only first generated-sample capture for6original serial+6native mixed histories, '
        'after fresh original8public/repeats/cacheA/nativeMTP checks. No sampler/kernel/tensor values '
        'are changed. Original numerical failure remains a failure and stops this diagnostic. '
        'Capture copies synchronize execution: no latency/throughput/MFU gain claim, no actors, '
        'full corpus or quality promotion. Independent input/logit comparison locates the first difference.')
    (directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def run(args,spec):
    module=Path(spec['capture_worker_module'])
    if module.parent!=Path(spec['scheduler_module']).parent or sha(module)!=spec['capture_worker_module_sha256']:
        raise ValueError('Prepared read-only capture module changed')
    before = mtp.configure,mtp.screen
    mtp.configure,mtp.screen = configure,screen
    try: return mtp.run(args,spec)
    finally: mtp.configure,mtp.screen = before


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True); args=parser.parse_args()
    run(args,json.loads(args.spec.read_text()))
