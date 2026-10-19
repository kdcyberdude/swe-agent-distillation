"""Preserve the passing policy and verify finer native accepted-work recording."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import inference_adk_31b_partial_prefill_native as parent
from inference_31b_progress_audit import controls,native
from inference_31b_progress_runtime import patch as patch_runtime
import inference_adk_31b_qualified_native_10m as qualified

CONFIGURE,SCREEN=parent.configure,parent.screen
QUALIFIED_CONTRACT=qualified.contract
BASE=parent.BASE
SCHEDULER='inference_31b_progress_scheduler.ProgressObservedScheduler'


def qualified_contract(spec):
    original=Path(spec['progress_runtime_original'])
    digest=hashlib.sha256(original.read_bytes()).hexdigest()
    assert digest==spec['progress_runtime_original_sha256']
    actual=Path(spec['prepared'])/'runtime.py'
    assert actual.read_text()==patch_runtime(original.read_text())
    assert hashlib.sha256(actual.read_bytes()).hexdigest()==spec['prepared_sources_sha256']['runtime.py']
    # The original baseline is still immutable. Only its runtime-source
    # provenance comparison receives the exact original digest; native.run
    # separately verifies every actual prepared file against the real spec.
    view=copy.deepcopy(spec);view['prepared_sources_sha256']['runtime.py']=digest
    return QUALIFIED_CONTRACT(view)


def contract(spec):
    before=qualified.contract;qualified.contract=qualified_contract
    try:return BASE.mtp.base.base.policy.base.contract(spec)
    finally:qualified.contract=before


def configure(benchmark,spec,cache):
    CONFIGURE(benchmark,spec,cache);normalize=benchmark.normalize
    def configured(config,prepared=None):
        value=normalize(config,prepared);args=value['vllm_extra_args'];index=args.index('--scheduler-cls')+1
        assert args[index]==parent.parent.SCHEDULER;args[index]=SCHEDULER
        return value
    benchmark.normalize=configured


def screen(selected,config,directory,worker,*,clock,spec):
    campaign=BASE.campaign
    def checked_campaign(*args,**kwargs):
        controls(directory)
        return campaign(*args,**kwargs)
    BASE.campaign=checked_campaign
    try:result=SCREEN(selected,config,directory,worker,clock=clock,spec=spec)
    finally:BASE.campaign=campaign
    result['step_progress_observer']=native(directory,result)
    result['scope']+=(' Additional CPU-only original dispatch/native commit recording and response-ID-only private runtime logging. '
        'Fresh26 response tokens/usage and original integer FLOP conservation gate precedes actors. Native API IDs/counts/causal intervals '
        'must match actual steps; old bounds remain. No target/draft arithmetic, sampler, verifier, inputs or existing policy changes; '
        'no600s/near32K/fullquality/50pct promotion.')
    (directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def run(args,spec):
    before=parent.configure,parent.screen,qualified.contract
    parent.configure,parent.screen,qualified.contract=configure,screen,qualified_contract
    try:return parent.run(args,spec)
    finally:parent.configure,parent.screen,qualified.contract=before


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    run(args,json.loads(args.spec.read_text()))
