"""Recover closed numerical evidence without replaying an aborted observer guard."""
import json
from pathlib import Path

from prepare_partition import ROOT,HERE,PERF,sha,save
from audit_cast_mixed_history import difference
from audit_MTP4_lanes12 import cache_choices
from MTP4_decode_pairs_frozen_audit import geometry


def recover():
    closed = HERE/'MTP4_decode_pairs_closed_audit_v1.json'
    prior = json.loads(closed.read_text()); run = Path(prior['run'])
    spec_path = HERE/'MTP4_decode_pairs_spec_v1.json'; spec = json.loads(spec_path.read_text())
    assert prior['receipt']['exit_code'] == 1 and not prior['receipt']['timed_out']
    assert prior['public_canary']['public_repeat_completed_passed']
    requests = [json.loads(s) for s in (run/'natural_pipeline/requests.jsonl').read_text().splitlines()]
    responses = [json.loads(s) for s in (run/'natural_pipeline/responses.jsonl').read_text().splitlines()]
    calls = {(r['phase'],r['session']):r for r in requests}
    replies = {(r['phase'],r['session']):r for r in responses}
    phases = ('serial_before','isolated6','serial_after')
    assert len(calls) == len(replies) == len(requests) == len(responses) == 18
    assert replies.keys() == {(p,i) for p in phases for i in range(6)}
    before = [replies['serial_before',i] for i in range(6)]
    comparisons = {phase:[difference(before[i],replies[phase,i]) for i in range(6)] for phase in phases}
    assert all(d['frozen_5e_4_passed'] for rows in comparisons.values() for d in rows)
    reference = Path(spec['cache_pinned_frozen_reference']); assert sha(reference) == spec['cache_pinned_frozen_reference_sha256']
    cross = [difference(a,b) for a,b in zip(json.loads(reference.read_text())['responses'],before,strict=True)]
    assert len(cross) == 6 and all(d['frozen_5e_4_passed'] for d in cross)
    assert sha(Path(spec['data'])) == spec['data_sha256']
    prompts = [s['turns'][0]['prompt_token_ids'] for s in json.loads(Path(spec['data']).read_text())['sessions']]
    steps = [json.loads(s) for s in (run/'request_pipeline_steps.jsonl').read_text().splitlines()]
    shape = geometry(prompts,responses,steps); assert shape['verified']
    choices = cache_choices(run,spec); assert choices['retained']
    helper = PERF/'inference_31b_mtp4_decode_pairs.py'
    job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-MTP4-decode-pairs-20261019-v1/job.json'
    manifest = json.loads(job.read_text()); assert sha(helper) == manifest['source_sha256'][str(helper)]
    walls = {phase:json.loads((run/'natural_pipeline'/(phase+'.json')).read_text())['wall_seconds'] for phase in phases}
    proof = dict(retained_numerical_evidence_qualified=True,public8_correct_and_repeat=True,
        same_engine18_token_text_finish_top5_5e4_passed=True,cross6_token_text_finish_top5_5e4_passed=True,
        geometry=shape,original_kernel_choices_retained=choices,raw_phase_wall_seconds=walls,
        scheduler_source_sha256=sha(helper),run=str(run),source_spec=str(spec_path),
        controller_guard_failure='Old natural-history observer still requires singleton decode batches after all18 replies and comparisons finish; candidate deliberately admits two. No arithmetic/sampler failure caused this exit.',
        full_protocol_closure_qualified=False,performance_gain_qualified=False,full_quality_qualified=False,
        native_actor_executed=False,sustained_MFU_qualified=False,
        reuse_contract='A bounded native successor may reuse these unchanged26/cross6 numerical controls with exact scheduler/worker/image/model/config/cache inputs. It must run a fresh original8public/repeat canary and actual loaded placement/KV/MTP/cache checks before native actors, close after-runtime/counters/power and require positive2x5 native batches. Do not copy old responses into the new run or claim fresh frozen timings. Original failed job and missing after-runtime/power tail stay failed.',
        source_sha256={str(p):sha(p) for p in (Path(__file__).resolve(),closed,spec_path,reference,helper,job,
            run/'natural_pipeline/requests.jsonl',run/'natural_pipeline/responses.jsonl',run/'request_pipeline_steps.jsonl')})
    save(HERE/'MTP4_decode_pairs_numerical_recovery_CPU_v1.json',proof)
    print(json.dumps(dict(numerical_evidence_qualified=True,paired_batches=shape['paired_batches'],
        actual_two_by_five_batches=shape['actual_two_by_five_batches'],raw_phase_wall_seconds=walls,
        failed_run_stays_failed=True,performance_gain_qualified=False)))


if __name__ == '__main__': recover()
