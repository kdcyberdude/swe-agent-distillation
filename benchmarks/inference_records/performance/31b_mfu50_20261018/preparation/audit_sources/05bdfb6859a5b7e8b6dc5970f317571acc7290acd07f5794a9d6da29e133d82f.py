"""Reuse original numerical/work/coverage gates with explicit paired-decode geometry."""
import types

import MTP4_cached_isolated_history_work_audit as base


def geometry(prompts,responses,steps):
    signatures = {}; paired = 0; paired_fives = 0
    for phase in ('serial_before','isolated6','serial_after'):
        replies = [r for r in responses if r['phase'] == phase]
        if len(replies) != 6: continue
        prefixes = {r['reply']['id']+'-0-':r['session'] for r in replies}
        counts,chunks = {i:0 for i in range(6)},{i:[] for i in range(6)}
        for row in steps:
            if row['phase'] != phase: continue
            assert row['isolated'] == (phase == 'isolated6') and row['speculative'] is True
            assert row['pipeline_batches'] == 7 and row['token_budget'] == 1024
            assert row['total_tokens'] == sum(row['scheduled'].values()) and 0 <= row['total_tokens'] <= 1024
            assert row['consecutive_coalesced_empty_steps'] <= 5
            if row['coalesced_empty']: assert not row['scheduled']
            if not row['scheduled']: continue
            assert 1 <= len(row['scheduled']) <= (2 if phase == 'isolated6' else 1)
            if len(row['scheduled']) == 2:
                assert set(row['scheduled']) <= set(row['pure_decode_request_ids'])
                assert all(0 < n <= 5 for n in row['scheduled'].values())
                paired += 1; paired_fives += sorted(row['scheduled'].values()) == [5,5]
            for key,n in row['scheduled'].items():
                match = [i for prefix,i in prefixes.items() if key.startswith(prefix)]
                assert len(match) == 1 and 0 < n <= 1024
                i = match[0]
                if counts[i] < len(prompts[i]):
                    assert len(row['scheduled']) == 1 and n <= len(prompts[i])-counts[i]
                    chunks[i].append((counts[i],n))
                else: assert 1 <= n <= 5
                counts[i] += n
        assert all(sum(n for _,n in chunks[i]) == len(prompts[i]) for i in range(6))
        signatures[phase] = chunks
    return dict(verified=len(signatures) == 3 and paired_fives > 0
        and all(v == signatures['serial_before'] for v in signatures.values()),
        singleton_prefills=True,maximum_decode_requests=2,paired_batches=paired,
        actual_two_by_five_batches=paired_fives,independently_reconstructed_prefill_chunks=signatures)


def clone(function,changes):
    return types.FunctionType(function.__code__,function.__globals__ | changes,
        function.__name__,function.__defaults__,function.__closure__)


def analyze_native(job,run,spec):
    original = clone(base.original_audit,dict(geometry=geometry))
    function = clone(base.analyze_native,dict(original_audit=original))
    report = function(job,run,spec)
    report['scope'] = report['scope'].replace('serial/concurrent singleton6/serial','serial/concurrent paired-decode6/serial')
    return report
