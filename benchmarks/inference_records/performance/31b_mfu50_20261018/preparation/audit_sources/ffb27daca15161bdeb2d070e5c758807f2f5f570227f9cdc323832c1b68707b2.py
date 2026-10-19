"""Preserve paired numerical/geometry gates and reconstruct prefill priority."""
import MTP4_pairs_CPU_frozen_audit as pairs


def geometry(prompts,responses,steps):
    report=pairs.geometry(prompts,responses,steps)
    replies=[r for r in responses if r['phase']=='isolated6']
    assert len(replies)==6
    prefixes={r['reply']['id']+'-0-':r['session'] for r in replies}
    counts={i:0 for i in range(6)};prefills=[];decodes=[]
    for index,row in enumerate(steps):
        if row['phase']!='isolated6':continue
        for key,n in row['scheduled'].items():
            matches=[i for prefix,i in prefixes.items() if key.startswith(prefix)]
            assert len(matches)==1
            i=matches[0]
            if counts[i]<len(prompts[i]):
                assert n<=len(prompts[i])-counts[i]
                prefills.append(index)
            else:decodes.append(index)
            counts[i]+=n
    assert prefills and decodes and all(counts[i]>=len(prompts[i]) for i in counts)
    assert max(prefills)<min(decodes),'Frozen cohort decoded before every prefill was scheduled'
    report['prefill_priority']=dict(all_six_prefills_scheduled_before_first_decode=True,
        last_prefill_ledger_row=max(prefills),first_decode_ledger_row=min(decodes),
        scope='Independent frozen isolated6 ledger; preserves singleton1K chunks. No latency/performance inference.')
    return report


def analyze_native(job,run,spec):
    return pairs.clone(pairs.base.analyze_native,dict(geometry=geometry))(job,run,spec)
