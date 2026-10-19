"""Close the retained negative256screen without requiring unexecuted successors."""
from collections import Counter
import json
from pathlib import Path

from prepare_partition import ROOT,HERE,save,sha
from audit_cast_mixed_history import difference
from audit_long_context_v2 import frozen
from small_budget_frozen_audit import geometry
from MTP4_pairs_CPU_protocol_audit_v2 import protocol


def audit():
    old=HERE/'small_budget_closed_audit_v1.json'
    partial=json.loads(old.read_text());run=Path(partial['run'])
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-MTP4-small-budget-20261019-v1'
    manifest=json.loads((job/'job.json').read_text());receipt=json.loads((job/'receipt.json').read_text())
    spec_path=HERE/'small_budget_spec_v1.json';spec=json.loads(spec_path.read_text())
    assert sha(spec_path)==manifest['source_sha256'][str(spec_path)]
    for digest in manifest['source_sha256'].values():assert sha(job/'sources'/digest)==digest
    assert receipt['exit_code']==1 and receipt['timed_out'] is False
    log=(job/'log.txt').read_text()
    assert 'Natural histories failed unchanged token/text/finish/top5/logprob5e-4 gates' in log
    read=lambda p:list(map(json.loads,p.read_text().splitlines()))
    requests=read(run/'natural_pipeline/requests.jsonl');responses=read(run/'natural_pipeline/responses.jsonl')
    assert Counter(r['phase'] for r in responses)=={'serial_before':6,'isolated6':6}
    assert {(r['phase'],r['session']) for r in requests}=={(r['phase'],r['session']) for r in responses}
    data=json.loads(Path(spec['data']).read_text());assert sha(Path(spec['data']))==spec['data_sha256']
    prompts=[s['turns'][0]['prompt_token_ids'] for s in data['sessions']]
    for row in requests:
        assert row['payload']==dict(model=spec['overrides']['model'],prompt=prompts[row['session']],
            add_special_tokens=False,temperature=0.,seed=42,max_tokens=2048,
            return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5)
    phases={phase:json.loads((run/'natural_pipeline'/(phase+'.json')).read_text()) for phase in ('serial_before','isolated6')}
    baseline,candidate=[phases[phase]['responses'] for phase in ('serial_before','isolated6')]
    reference_path=Path(spec['cache_pinned_frozen_reference'])
    assert sha(reference_path)==spec['cache_pinned_frozen_reference_sha256']
    reference=json.loads(reference_path.read_text())['responses']
    cross=[difference(a,b) for a,b in zip(reference,baseline,strict=True)]
    assert len(cross)==6 and all(r['frozen_5e_4_passed'] for r in cross)
    changes=[dict(session=i,**difference(a,b)) for i,(a,b) in enumerate(zip(baseline,candidate,strict=True))]
    assert len(changes)==6 and all(not r['frozen_5e_4_passed'] for r in changes)
    assert [r['session'] for r in changes if not r['tokens_identical']]==[4]
    assert changes[4]['first_different_generated_token']==923
    assert partial['public_canary']['public_repeat_completed_passed']
    steps=read(run/'request_pipeline_steps.jsonl');shape=geometry(prompts,responses,steps)
    assert set(shape['independently_reconstructed_prefill_chunks'])=={'serial_before','isolated6'}
    assert all(r['engine_capacity']==2048 and r['native_scheduled_token_capacity']==1024
        and r['max_requests']==12 and r['pipeline_batches']==7 for r in steps)
    modes=json.loads((run/'feedback_mode_changes.json').read_text())
    assert [m['token_budget'] for m in modes]==[1024,256]
    assert all(r['enabled'] is True for m in modes for r in m['results'])
    transport=protocol(modes[0]['results'],modes[1]['results'])
    assert not (run/'native_mtp4_lanes12').exists() and not (run/'episodes').exists()
    cache=json.loads((run/'cached_kernel_choices_after_history.json').read_text())
    assert len(cache)==130 and all(r['selected_config_matches'] for r in cache)
    report=dict(rejection_closed=True,run=str(run),receipt=receipt,prior_incomplete_positive_audit=str(old),
        rejection_reason='Original frozen token/text/finish/top5/logprob5e-4 gate failed at256; no native actors admitted.',
        fresh_eight_public_repeats_passed=True,original_six_retained_cross_configuration_passed=True,
        frozen_differences=changes,prefill_geometry=shape,baseline_CPU_feedback_protocol=transport,
        actual_prefill_caps=[1024,256],native_configured_cap=1024,compiled_capacity=2048,
        cacheA130_retained=True,native_actor_executed=False,promoted=False,
        numerical_qualified=False,full_quality_qualified=False,sustained_50pct_qualified=False,
        native_agent_SWE_final_goal_satisfied=False,
        raw_unqualified_phase_seconds={k:v['wall_seconds'] for k,v in phases.items()},
        scope='Negative control only. Five replies keep text/tokens; one changes from token923. Six fail original logprob/top5 gates. Missing serial_after/after_runtime/native120 is the intended stop path, not a new hardware failure. Candidate counter-tail coverage was incomplete after the early exception; raw short timings confer no qualified gain or MFU.',
        evidence_sha256={str(p):sha(p) for p in (spec_path,job/'receipt.json',job/'log.txt',run/'natural_pipeline/responses.jsonl',run/'request_pipeline_steps.jsonl',Path(__file__).resolve())})
    save(HERE/'small_budget_rejection_closed_v1.json',report)
    print(json.dumps(dict(rejection_closed=True,public8=True,cross6=True,frozen_failed6=True,
        changed_reply_session=4,first_different_token=923,native_actors=False)))


if __name__=='__main__':audit()
