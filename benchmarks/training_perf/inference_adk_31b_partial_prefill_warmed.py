"""Reuse exact policy numerics, fresh public8, then native12 warm300/measure600."""
import argparse
import json
from pathlib import Path
import time

import inference_adk_31b_partial_prefill_native as candidate
import inference_adk_31b_mtp4_pairs_warmed as warmed
from inference_adk_quality_counter_budget import run_with_quality_counter_budget
from inference_adk_request_screen import sha
from inference_31b_fixed_window import fixed_window_seconds

BASE=warmed.pairs.base
CONFIGURE=candidate.configure
SCREEN=warmed.pairs.screen


def retained(spec):
    path=Path(spec['retained_partial_prefill_audit'])
    assert sha(path)==spec['retained_partial_prefill_audit_sha256']
    proof=json.loads(path.read_text())
    assert proof['short_partial_prefill_native_qualified'] and proof['cross_configuration_frozen_passed']
    assert proof['discarded_draft_work']['qualified'] and proof['frozen_histories']['qualified']
    previous=Path(spec['retained_partial_prefill_spec'])
    assert sha(previous)==spec['retained_partial_prefill_spec_sha256']
    old=json.loads(previous.read_text())
    for key,value in old.items():
        if key in ('prepared','campaign_driver','campaign_driver_sha256','contract','overrides'):continue
        if key.endswith('_module'):assert sha(Path(spec[key]))==sha(Path(value))
        else:assert spec[key]==value
    assert spec['value_columns_bundle_sha256']==old['value_columns_bundle_sha256']
    assert {k:v for k,v in spec['overrides'].items() if k!='port'}=={k:v for k,v in old['overrides'].items() if k!='port'}
    bundle=Path(spec['scheduler_module']).parent
    for name,digest in spec['value_columns_bundle_sha256'].items():assert sha(bundle/name)==digest
    return dict(path=str(path),sha256=sha(path),source_run=proof['run'],
        paired_batches=proof['frozen_histories']['geometry_proof']['actual_two_by_five_batches'],
        numerical_evidence_qualified=True,scope='Retained complete8/18/cross6, actual paired all6 and discarded-draft ledger gates for exactly the copied helper bundle. No old responses/timings copied into this engine.')


def configure(benchmark,spec,cache):
    CONFIGURE(benchmark,spec,cache);normalize=benchmark.normalize
    def configured(config,prepared=None):
        value=normalize(config,prepared);value['measurement_warmup_seconds']=300;return value
    benchmark.normalize=configured


def screen(selected,config,directory,worker,*,clock,spec):
    observer_clock=clock;campaign=BASE.campaign
    columns=candidate.parent.parent
    columns.witness(config,directory,'before');candidate.witness(config,directory,'before')
    def observed_campaign(selected,config,directory,worker,*,clock):
        folder=directory/'native_cpu_feedback';folder.mkdir()
        before=candidate.parent.parent.parent.feedback(BASE.history.post,config['port'],True)
        (folder/'before.json').write_text(json.dumps(before,indent=2)+'\n')
        try:return warmed.campaign(selected,config,directory,worker,clock=observer_clock)
        finally:
            after=candidate.parent.parent.parent.feedback(BASE.history.post,config['port'],False)
            (folder/'after.json').write_text(json.dumps(after,indent=2)+'\n')
    BASE.campaign=observed_campaign
    try:result=SCREEN(selected,config,directory,worker,clock=time.monotonic,spec=spec)
    finally:
        BASE.campaign=campaign
        columns.witness(config,directory,'after');candidate.witness(config,directory,'after')
    result['canary_and_native_minutes']=result['measured_minutes']
    result['measured_minutes']=fixed_window_seconds(result['campaign_start_monotonic'],result['measured_end_monotonic'],900)/60
    result['scope']=('Fresh original8public/repeat/cacheA130/nativeMTP/placement/KV gates, then '
        'native12 unchanged agent/SWE lanes with300s uninterrupted warmup and600s fixed measurement. '
        'Complete current-policy18frozen/cross6, actualcolumnall6 and discarded-draft ledger controls '
        'are retained separately with copied helper hashes; no old responses/timings are reused. '
        'Prefill-first, fixedcolumn4, discarded partial-prefill drafts and native CPU3message feedback '
        'remain; targetQAT/BF16/KV/standardMTP4/verifier/sampler/1K/2K/7slots/14336reserve unchanged. '
        'Actual accepted work, all10minutes, power/energy/DRAM/PCIe/latency/context/replies/taskoutcomes '
        'and wholecold cost require independent audit. No fullquality/taskquality/near32K/50promotion.')
    (directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def run(args,spec):
    retained(spec)
    before=BASE.configure,BASE.screen,warmed.pairs.retained_numerics
    BASE.configure,BASE.screen,warmed.pairs.retained_numerics=configure,screen,retained
    try:return run_with_quality_counter_budget(lambda:BASE.run(args,spec))
    finally:BASE.configure,BASE.screen,warmed.pairs.retained_numerics=before


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    run(args,json.loads(args.spec.read_text()))
