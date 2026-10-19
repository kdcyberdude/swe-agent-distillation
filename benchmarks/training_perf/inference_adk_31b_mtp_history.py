"""Fresh native/MTP/native controls on two natural long SWE histories."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from urllib.request import urlopen

import inference_adk_31b_mtp_bootstrap as mtp
import inference_adk_31b_mtp_local_bootstrap as local
from inference_adk_request_screen import matched,post,sha
from telemetry import Sampler

PHASES=('native_before','MTP','native_after')
SESSIONS=(0,4)
SCHEDULER='inference_31b_mtp_history_budget.HistoryBudgetScheduler'


def phase_spec(spec,phase):
    ports=spec['history_ports']
    if set(ports)!=set(PHASES) or len(set(ports.values()))!=3 or any(type(p)!=int or not 1024<=p<=65535 for p in ports.values()):
        raise ValueError('Three distinct declared engine ports are required')
    return spec|dict(overrides=spec['overrides']|dict(port=ports[phase]))


def run_child(command,log):
    process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
    try:
        code=process.wait(timeout=350)
        if code:raise subprocess.CalledProcessError(code,command)
    except BaseException:
        if process.poll() is None:
            process.terminate()
            try:process.wait(timeout=45)
            except subprocess.TimeoutExpired:process.kill();process.wait(timeout=5)
        raise


def frozen_equal(before,after):
    return matched([before],[after]) and all(before['reply']['choices'][0][k]==after['reply']['choices'][0][k] for k in ('text','finish_reason'))


def configure(benchmark,spec,cache,phase):
    if phase=='MTP':
        old=mtp.EXTENSION;mtp.EXTENSION=local.EXTENSION
        try:mtp.configure(benchmark,spec,cache)
        finally:mtp.EXTENSION=old
    else:
        mtp.base.policy.base.configure(benchmark,spec,cache,policy=mtp.base.policy.POLICY,
            extension='inference_31b_mtp_history_worker.NativeHistoryWorker')
    normalize=benchmark.normalize
    def configured(config,prepared=None):
        value=normalize(config,prepared);extra=value['vllm_extra_args']
        if '--scheduler-cls' in extra:extra[extra.index('--scheduler-cls')+1]=SCHEDULER
        else:extra+=['--scheduler-cls',SCHEDULER]
        return value
    benchmark.normalize=configured


def screen(selected,config,directory,worker,*,clock,spec,phase,reference):
    base=mtp.base;prompts=base.histories(spec);folder=directory/'mtp_history';folder.mkdir();rows=[];mismatches=[]
    (folder/'actual_workers.json').write_text(json.dumps(base.pipeline.b1.actual_workers(spec['serving_gpu_uuids']),indent=2)+'\n')
    def observe(name):
        placement=post(config['port'],'collective_rpc',dict(method='gemma31b_partition_witness',timeout=30))
        (folder/(name+'_placement.json')).write_text(json.dumps(placement,indent=2)+'\n')
        base.policy.verify_policy(placement['results']);base.partition.verify_placement(placement['results'],spec['pp_layer_partition'])
        method='gemma31b_mtp_witness' if phase=='MTP' else 'gemma31b_history_witness'
        kwargs=dict(reset=name=='before') if phase=='MTP' else {}
        runtime=post(config['port'],'collective_rpc',dict(method=method,timeout=30,kwargs=kwargs))
        (folder/(name+'_runtime.json')).write_text(json.dumps(runtime,indent=2)+'\n')
        if phase=='MTP':local.validate_runtime(runtime['results'],after=name=='after')
        else:
            actual=runtime['results']
            if len(actual)!=6 or {r['rank'] for r in actual}!=set(range(6)) or any(
                    r['speculative_config_present'] or r['speculator'] is not None or
                    r['runner_module']!='vllm.v1.worker.gpu.model_runner' or r['scheduler_class']!=SCHEDULER or
                    r['engine_token_capacity']!=2048 or r['pipeline_batches']!=7 for r in actual):
                raise ValueError('Fresh native control runtime differs')
        with urlopen(f'http://127.0.0.1:{config["port"]}/metrics',timeout=20) as response:raw=response.read().decode()
        metrics=mtp.parse_metrics(raw);(folder/(name+'.metrics.json')).write_text(json.dumps(dict(raw=raw,metrics=metrics),indent=2)+'\n')
        preemptions=[v for k,v in metrics.items() if k.startswith('vllm:num_preemptions_total{')]
        if not preemptions or any(v!=0 for v in preemptions):raise ValueError('Raw preemptions must remain zero')
    (directory/'request_pipeline_mode.json').write_text(json.dumps(dict(phase=phase,isolated=False)))
    observe('before');began=clock()
    with (folder/'requests.jsonl').open('x') as calls,(folder/'responses.jsonl').open('x') as outputs:
        for index in SESSIONS:
            payload=dict(model=config['model'],prompt=prompts[index],add_special_tokens=False,temperature=0.,seed=42,
                max_tokens=2048,return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5)
            calls.write(json.dumps(dict(session=index,payload=payload))+'\n');calls.flush()
            before=time.monotonic_ns();reply=post(config['port'],'v1/completions',payload)
            row=dict(session=index,before_ns=before,after_ns=time.monotonic_ns(),reply=reply)
            rows.append(row);outputs.write(json.dumps(row)+'\n');outputs.flush()
            choice=base.original.choices(reply,[prompts[index]],2048)[0]
            if not matched([row],[row]) or any(len(v)!=5 for v in choice['logprobs']['top_logprobs']):raise ValueError('Invalid natural response')
            if reference and not frozen_equal(reference[index],row):
                mismatches.append(index);break
    end=clock();observe('after');base.wait_for_board_tail(directory/'performance/boards.csv',end,spec['serving_gpu_uuids'])
    steps=[json.loads(l) for l in (directory/'mtp_history_steps.jsonl').read_text().splitlines()]
    useful=[r for r in steps if r['phase']==phase and r['total_tokens']]
    if not useful or any(r['token_budget']!=1024 or r['engine_capacity']!=2048 or not 0<r['total_tokens']<=1024 or
            len(r['scheduled'])!=1 or r['pipeline_batches']!=7 or r['speculative']!=(phase=='MTP') for r in useful):
        raise ValueError('Actual matched singleton1K native async scheduling differs')
    result=dict(completed=True,budget_exhausted=False,phase=phase,completed_responses=len(rows),frozen_mismatch_sessions=mismatches,
        generated_token_counts=[len(r['reply']['choices'][0]['token_ids']) for r in rows],
        start_monotonic=began,end_monotonic=end,response_wall_seconds=end-began,measured_minutes=(clock()-began)/60,
        phase_numerical_gate_passed=len(rows)==2 and not mismatches,promoted=False,full_quality_qualified=False,
        sustained_50pct_qualified=False,ADK_actor_executed=False,
        scope='Two retained first-turn SWE histories, natural2048/greedy42/top5/5e-4; no forced continuation or actor/task-quality claim.')
    (directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n');return result


def run_phase(args,spec):
    spec=phase_spec(spec,args.phase)
    for name,digest in spec['history_bundle_sha256'].items():
        if sha(Path(spec['scheduler_module']).parent/name)!=digest:raise ValueError('Pinned history worker bundle changed')
    base=mtp.base;cache=base.policy.base.contract(spec);reference={}
    if args.phase!='native_before':
        location=json.loads((args.output.parent/'native_before/campaign_location.json').read_text())
        reference={r['session']:r for r in map(json.loads,(Path(location['directory'])/'mtp_history/responses.jsonl').read_text().splitlines())}
        assert set(reference)==set(SESSIONS)
    def setup(benchmark):
        configure(benchmark,spec,cache,args.phase)
        benchmark.campaign=lambda *a,**kw:screen(*a,**kw,spec=spec,phase=args.phase,reference=reference)
    mtp.native.run(args,spec,configure=setup)


def run(args,spec):
    from gpu_queue import UUIDS
    assert os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')==UUIDS==spec['serving_gpu_uuids']
    assistant=Path(spec['assistant_receipt']);assert sha(assistant)==spec['assistant_receipt_sha256']
    receipt=json.loads(assistant.read_text());assert receipt['completed'] and receipt['effective_token_ID_mapping_exact']
    for row in receipt['verified_files']:
        path=Path(spec['assistant_directory'])/row['name'];assert path.stat().st_size==row['bytes'] and sha(path)==row['sha256']
    def stop(*_):raise KeyboardInterrupt('MTP history job stopped by queue')
    previous=signal.signal(signal.SIGTERM,stop)
    args.output.mkdir(parents=True,exist_ok=False);phases={};path=args.output/'whole_job_boards.csv';sampler=Sampler(path,UUIDS)
    start=None
    try:
        mtp.base.first_samples(path,UUIDS);start=time.monotonic()
        for phase in PHASES:
            command=[sys.executable,'-B',str(Path(__file__).resolve()),'--spec',str(args.spec),'--output',str(args.output/phase),'--phase',phase]
            with (args.output/(phase+'.log')).open('x') as log:run_child(command,log)
            location=json.loads((args.output/phase/'campaign_location.json').read_text());directory=Path(location['directory'])
            phases[phase]=json.loads((directory/'summary.json').read_text())
        passed=all(p['phase_numerical_gate_passed'] for p in phases.values()) and max(phases['MTP']['generated_token_counts'])>=512
        result=dict(completed=True,phases=phases,frozen_long_history_MTP_gate_passed=passed,promoted=False,
            short_response_window_gain=min(phases[p]['response_wall_seconds'] for p in ('native_before','native_after'))/phases['MTP']['response_wall_seconds'] if passed else None,
            full_quality_qualified=False,native_task_quality_qualified=False,sustained_50pct_qualified=False,
            scope='Fresh native/MTP/native two-history numerical screen only. Actual counters/cold energy retained; independent audit required.')
        (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    finally:
        end=time.monotonic()
        try:tail=mtp.base.wait_for_board_tail(path,end,UUIDS)
        except Exception as error:tail=dict(failed=True,error=str(error))
        sampler.close();signal.signal(signal.SIGTERM,previous)
        (args.output/'whole_job_window.json').write_text(json.dumps(dict(start_monotonic=start,end_monotonic=end,board_tail=tail),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path);parser.add_argument('--phase',choices=PHASES)
    args=parser.parse_args();spec=json.loads(args.spec.read_text());run_phase(args,spec) if args.phase else run(args,spec)
