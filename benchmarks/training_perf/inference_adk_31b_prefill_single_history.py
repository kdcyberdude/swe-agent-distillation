"""Unchanged long-history gates with selective singleton prefill admission."""
import argparse
import json
from pathlib import Path

import inference_adk_31b_cast_mixed_history as mixed

NATIVE_CONFIGURE=mixed.configure
NATIVE_SCREEN=mixed.screen
SCHEDULER='inference_31b_prefill_single.PrefillSingleScheduler'


def validate_steps(rows):
    used=[r for r in rows if r['total_tokens']]
    if not used:raise ValueError('No actual scheduler work')
    candidate=[r for r in used if r['phase']=='mixed6']
    if not candidate or not any(len(r['scheduled'])>1 for r in candidate):raise ValueError('No actual decode-only batching')
    for row in used:
        assert 0<row['total_tokens']<=1024 and row['total_tokens']==sum(row['scheduled'].values()) and row['token_budget']==1024 and row['pipeline_batches']==7
        assert row['prefill_guard_enabled']==(row['phase']=='mixed6') and row['isolated'] is False
        actual=[k for k in row['scheduled'] if row['token_state_before'][k]['computed']<row['token_state_before'][k]['prompt']]
        if actual!=row['scheduled_prefill_ids']:raise ValueError('Prefill metadata disagrees with request token state')
        if row['phase']=='mixed6' and actual and len(row['scheduled'])!=1:raise ValueError('Candidate mixed a prefill request')
        if row['phase']=='mixed6' and actual and not row['used_single_request_schedule']:raise ValueError('Candidate omitted its prefill guard')
        if not actual and any(n!=1 for n in row['scheduled'].values()):raise ValueError('Require one native decode token per request')
    return dict(actual_decode_only_batching_verified=True,
        maximum_decode_only_requests=max(len(r['scheduled']) for r in candidate if not r['scheduled_prefill_ids']),
        candidate_prefill_batches=sum(bool(r['scheduled_prefill_ids']) for r in candidate))


def prefill_signature(steps,phase,request_id):
    selected=[(r,k) for r in steps if r['phase']==phase for k in r['scheduled'] if k.startswith(request_id+'-0-')]
    if len({k for _,k in selected})!=1:raise ValueError('Missing unique scheduler/API request identity')
    pieces=[]
    for row,key in selected:
        state=row['token_state_before'][key]
        if state['computed']<state['prompt']:
            if row['total_tokens']!=row['scheduled'][key]:raise ValueError('Prefill shared a model batch')
            pieces.append((state['computed'],row['scheduled'][key]))
    if not pieces or pieces[0][0]!=0:raise ValueError('Missing uncached prompt start')
    if any(a+n!=b for (a,n),(b,_) in zip(pieces,pieces[1:])):raise ValueError('Prefill chunks are not contiguous')
    if sum(n for _,n in pieces)!=row['token_state_before'][key]['prompt']:raise ValueError('Prefill signature does not cover the full prompt')
    return pieces


def configure(benchmark,spec,cache):
    NATIVE_CONFIGURE(benchmark,spec,cache);normalize=benchmark.normalize
    def configured(config,prepared=None):
        value=normalize(config,prepared);extra=value['vllm_extra_args']
        extra[extra.index('--scheduler-cls')+1]=SCHEDULER
        return value
    benchmark.normalize=configured


def screen(*args,**kwargs):
    result=NATIVE_SCREEN(*args,**kwargs);directory=args[2]
    steps=[json.loads(l) for l in (directory/'request_pipeline_steps.jsonl').read_text().splitlines()];proof=validate_steps(steps)
    responses=[json.loads(l) for l in (directory/'natural_pipeline/responses.jsonl').read_text().splitlines()]
    signatures={(r['phase'],r['session']):prefill_signature(steps,r['phase'],r['reply']['id']) for r in responses}
    for phase in ('mixed6','serial_after'):
        if any(signatures[phase,i]!=signatures['serial_before',i] for i in range(6)):raise ValueError('Per-request native prefill chunk geometry changed')
    proof['all_six_prefill_chunk_signatures_match_controls']=True
    result.update(proof,scope='Native serial/prefill-single-decode-batched6/serial first-turn SWE replay; original natural2048/greedy42/token/text/finish/top5/5e-4 gates. Actual prefill token-state/singleton and decode-only batch proof required. No native actor/task-quality/fullcorpus/600s qualification.')
    (directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n');return result


def run(args,spec):
    module=Path(spec['prefill_single_module'])
    if module.parent!=Path(spec['scheduler_module']).parent or mixed.sha(module)!=spec['prefill_single_module_sha256']:
        raise ValueError('Private selective-prefill scheduler changed')
    old=mixed.configure,mixed.screen
    mixed.configure,mixed.screen=configure,screen
    try:return mixed.run(args,spec)
    finally:mixed.configure,mixed.screen=old


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
