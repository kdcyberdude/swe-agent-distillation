"""Same frozen long-history gate with bounded native empty-step coalescing."""
import argparse
import json
from pathlib import Path

import inference_adk_31b_prefill_single_history as original

CONFIGURE=original.configure
SCREEN=original.screen
SCHEDULER='inference_31b_prefill_coalesced.PrefillCoalescedScheduler'


def configure(benchmark,spec,cache):
    CONFIGURE(benchmark,spec,cache);normalize=benchmark.normalize
    def configured(config,prepared=None):
        value=normalize(config,prepared);extra=value['vllm_extra_args'];extra[extra.index('--scheduler-cls')+1]=SCHEDULER
        return value
    benchmark.normalize=configured


def screen(*args,**kwargs):
    result=SCREEN(*args,**kwargs);directory=args[2]
    rows=[json.loads(l) for l in (directory/'decode_coalescing_steps.jsonl').read_text().splitlines()]
    assert any(r['coalesced_empty'] for r in rows)
    for row in rows:
        if row['coalesced_empty']:
            assert row['phase']=='mixed6' and len(row['ready_request_ids'])==1 and row['later_request_ids']
            assert 1<=row['consecutive_coalesced_empty_steps']<=5 and row['total_tokens']==0
            assert row['next_decode_eligible_before']==row['next_decode_eligible_after']
    result.update(native_empty_coalescing_observed=True,native_cadence_unchanged=True,
        scope='Original same-engine18 natural SWE replies and frozen gates, singleton1K prefills and real decode batching. Up to5 native zero-token scheduler steps may align eligible cohorts; every empty output still follows native EngineCore dispatch and existing PP feedback. No cadence mutation, token drop, padding, precision or kernel change. No actor/fullcorpus/600s qualification.')
    (directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n');return result


def run(args,spec):
    module=Path(spec['coalesced_module'])
    assert module.parent==Path(spec['scheduler_module']).parent and original.mixed.sha(module)==spec['coalesced_module_sha256']
    old=original.configure,original.screen;original.configure,original.screen=configure,screen
    try:return original.run(args,spec)
    finally:original.configure,original.screen=old


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
