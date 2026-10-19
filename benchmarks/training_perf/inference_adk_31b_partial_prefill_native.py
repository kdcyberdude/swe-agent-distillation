"""Run original quality gates and native agents with unused draft work omitted."""
import argparse
import json
from pathlib import Path

import inference_adk_31b_prefill_first_native as parent

CONFIGURE=parent.configure
SCREEN=parent.parent.screen
BASE=parent.parent.parent.base
EXTENSION='inference_31b_partial_prefill_worker.PartialPrefillCPUFeedbackWitness'


def configure(benchmark,spec,cache):
    CONFIGURE(benchmark,spec,cache);normalize=benchmark.normalize
    def configured(config,prepared=None):
        value=normalize(config,prepared);args=value['vllm_extra_args'];i=args.index('--worker-extension-cls')+1
        assert args[i]==parent.parent.EXTENSION;args[i]=EXTENSION
        return value
    benchmark.normalize=configured


def witness(config,directory,edge):
    reply=BASE.history.post(config['port'],'collective_rpc',dict(method='gemma31b_partial_prefill_witness',timeout=30))
    rows=reply['results'];assert len(rows)==6 and {row['rank'] for row in rows}==set(range(6))
    assert all(row['fallback_delegates'] and row['installed_for_entire_engine'] for row in rows)
    for row in rows:
        chunks=row['discarded_chunks'];assert row['skipped_calls']==len(chunks)
        assert row['skipped_prompt_tokens']==sum(chunk['scheduled_tokens'] for chunk in chunks)
        assert all(0<=chunk['computed_prefill_tokens'] and 0<chunk['scheduled_tokens']<=1024
            and chunk['computed_prefill_tokens']+chunk['scheduled_tokens']<chunk['prompt_tokens'] for chunk in chunks)
        if row['rank']!=5:assert not chunks
    (directory/f'partial_prefill_{edge}.json').write_text(json.dumps(reply,indent=2)+'\n')
    return rows


def screen(selected,config,directory,worker,*,clock,spec):
    witness(config,directory,'before');campaign=BASE.campaign
    def checked_campaign(*args,**kwargs):
        rows=witness(config,directory,'after_frozen');last=next(row for row in rows if row['rank']==5)
        assert last['skipped_calls']>0 and last['delegated_calls']>0
        return campaign(*args,**kwargs)
    BASE.campaign=checked_campaign
    try:result=SCREEN(selected,config,directory,worker,clock=clock,spec=spec)
    finally:
        BASE.campaign=campaign
        witness(config,directory,'after')
    result['scope']+=(' Unfinished singleton prefill chunks omit only their discarded Gemma4 Q-only draft proposals; '
        'target sampling,postprocessing,KV,all3feedback messages and final/decode native proposals remain. '
        'Native prefill-first scheduling and exact original8/18/cross6 gates still apply; no full quality/600s promotion.')
    (directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def run(args,spec):
    before=parent.configure,parent.parent.screen
    parent.configure,parent.parent.screen=configure,screen
    try:return parent.run(args,spec)
    finally:parent.configure,parent.parent.screen=before


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    run(args,json.loads(args.spec.read_text()))
