"""Reconstruct every omitted draft proposal from actual scheduled prefill work."""
from collections import defaultdict
import json
from pathlib import Path


def audit_discarded(run,spec):
    steps=list(map(json.loads,(run/'request_pipeline_steps.jsonl').read_text().splitlines()))
    counts=defaultdict(int);ledger={}
    for row in steps:
        for request,n in row['scheduled'].items():
            key=(request,counts[request],n);assert key not in ledger
            ledger[key]=row['phase'];counts[request]+=n
    requests=list(map(json.loads,(run/'mtp_bootstrap/requests.jsonl').read_text().splitlines()))
    responses=list(map(json.loads,(run/'mtp_bootstrap/responses.jsonl').read_text().splitlines()))
    assert len(requests)==len(responses)==8
    prefixes={row['reply']['id']+'-0-':len(request['payload']['prompt'])
        for request,row in zip(requests,responses,strict=True)}
    snapshots={}
    for edge in ('before','after'):
        rows=json.loads((run/f'partial_prefill_{edge}.json').read_text())['results']
        assert len(rows)==6 and {row['rank'] for row in rows}==set(range(6))
        for row in rows:
            assert row['fallback_delegates'] and row['installed_for_entire_engine']
            assert row['native_propose_source_sha256']=='5b97f54e20ddf65b98e939832d050745f67ef43cfa145786da300f1a8322e3c6'
            assert row['gemma_speculator_source_sha256']=='9991210d7babd2caf2cd10797ca8688543dedeafbc3b86bc7c979c1a6ae9f949'
            chunks=row['discarded_chunks'];assert row['skipped_calls']==len(chunks)
            assert row['skipped_prompt_tokens']==sum(chunk['scheduled_tokens'] for chunk in chunks)
            if row['rank']!=5:assert not chunks
            for chunk in chunks:
                computed,n,prompt=chunk['computed_prefill_tokens'],chunk['scheduled_tokens'],chunk['prompt_tokens']
                assert 0<=computed and 0<n<=1024 and computed+n<prompt
                key=(chunk['request_id'],computed,n);assert key in ledger
                matches=[length for prefix,length in prefixes.items() if chunk['request_id'].startswith(prefix)]
                if matches:assert matches==[prompt]
        snapshots[edge]=next(row for row in rows if row['rank']==5)
    assert snapshots['before']['skipped_calls']<snapshots['after']['skipped_calls']
    assert snapshots['after']['delegated_calls']>0
    chunks=snapshots['after']['discarded_chunks'];keys=[(r['request_id'],r['computed_prefill_tokens'],r['scheduled_tokens']) for r in chunks]
    assert len(keys)==len(set(keys))
    frozen=[r for r in chunks if any(r['request_id'].startswith(prefix) for prefix in prefixes)]
    assert any(ledger[key]=='MTP4_native_ADK12' for key in keys)
    return dict(qualified=True,skipped_calls=len(chunks),skipped_prompt_tokens=sum(r['scheduled_tokens'] for r in chunks),
        public_chunks_verified_against_original_prompt_lengths=len(frozen),
        every_skip_matches_actual_scheduled_request_and_prefill_position=True,
        final_and_decode_proposals_still_delegated=snapshots['after']['delegated_calls'],
        scope='All skipped CPU metadata match the immutable scheduler ledger; Public prompt lengths independently match original canary requests; native prompt metadata and every omitted position match the scheduler ledger. Retained frozen numerical gates are referenced separately. Native target sampler/PP feedback and numerical gates are audited separately; no quality/performance conclusion follows from a skip count alone.')
