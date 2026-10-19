"""Original numerical gates; independently reconstruct256/1024prefill work."""
import MTP4_pairs_CPU_frozen_audit as parent


def geometry(prompts,responses,steps):
    signatures={}; paired={}
    for phase in ('serial_before','isolated6','serial_after'):
        budget=256 if phase=='isolated6' else 1024
        replies=[r for r in responses if r['phase']==phase]
        if len(replies)!=6:continue
        prefixes={r['reply']['id']+'-0-':r['session'] for r in replies}
        counts,chunks={i:0 for i in range(6)},{i:[] for i in range(6)}
        paired[phase]=0
        for row in steps:
            if row['phase']!=phase:continue
            assert row['isolated'] is True and row['speculative'] is True
            assert row['pipeline_batches']==7 and row['token_budget']==budget
            assert row['native_scheduled_token_capacity']==1024 and row['engine_capacity']==2048
            assert row['total_tokens']==sum(row['scheduled'].values()) and 0<=row['total_tokens']<=budget
            assert row['consecutive_coalesced_empty_steps']<=5
            if row['coalesced_empty']:assert not row['scheduled']
            if not row['scheduled']:continue
            assert 1<=len(row['scheduled'])<=2
            if len(row['scheduled'])==2:
                assert set(row['scheduled'])<=set(row['pure_decode_request_ids'])
                assert all(0<n<=5 for n in row['scheduled'].values())
                paired[phase]+=sorted(row['scheduled'].values())==[5,5]
            for key,n in row['scheduled'].items():
                match=[i for prefix,i in prefixes.items() if key.startswith(prefix)]
                assert len(match)==1 and 0<n<=budget
                i=match[0]
                if counts[i]<len(prompts[i]):
                    assert len(row['scheduled'])==1 and n<=len(prompts[i])-counts[i]
                    chunks[i].append((counts[i],n))
                else:assert 1<=n<=5
                counts[i]+=n
        for i,prompt in enumerate(prompts):
            assert chunks[i]==[(offset,min(budget,len(prompt)-offset)) for offset in range(0,len(prompt),budget)]
        signatures[phase]=chunks
    return dict(verified=len(signatures)==3 and all(paired.values())
        and signatures['serial_before']==signatures['serial_after'],
        singleton_prefills=True,maximum_decode_requests=2,phase_actual_two_by_five_batches=paired,
        independently_reconstructed_prefill_chunks=signatures,
        scope='Each original prompt is covered exactly once in native contiguous chunks at its phase cap; chunk geometry intentionally differs at256. Original token/text/finish/top5/5e-4 comparisons remain unchanged.')


def analyze_native(job,run,spec):
    return parent.clone(parent.base.analyze_native,dict(geometry=geometry))(job,run,spec)
