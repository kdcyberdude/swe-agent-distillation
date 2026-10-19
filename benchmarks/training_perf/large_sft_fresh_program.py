"""Rebuild fixed compute/wire lifetimes; cost inputs are ordering estimates.

This CPU planning does not establish model fit, measured service or MFU. Packet
and 2048-token page owners follow the existing native six-document executors.
"""
import inspect

try:
    from . import large_sft_token_overlap_screen as planner
    from . import large_sft_overlap_wire_schedule as wire
except ImportError:
    import large_sft_token_overlap_screen as planner
    import large_sft_overlap_wire_schedule as wire

LENGTHS=(32140,32101,32212,32142,32078,32157)
GPUS=(2,0,3,1,4,5)
SEAMS=[
    ("    assert policy in ('alternate','backward_first','forward_first')",
     "    policies=[policy]*count if isinstance(policy,str) else list(policy)\n    assert len(policies)==count and all(p in ('alternate','backward_first','forward_first') for p in policies)"),
    ('        phase,doc,_,chunk=task\n        preferred=',
     '        phase,doc,_,chunk=task\n        policy=policies[task[2]]\n        preferred='),
]


def source():
    original=inspect.getsource(planner.simulate);changed=original
    for before,after in SEAMS:
        assert changed.count(before)==1;changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(SEAMS):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


scope=dict(vars(planner));exec(compile(source(),__file__+':stage_policy_only','exec'),scope)
simulate=scope['simulate']


def color(trace,stage):
    rows=[row for row in trace if row['task'][2]==stage]
    expected={(phase,doc,stage,chunk) for phase in ('F','B') for doc in range(6) for chunk in range(32)}
    assert len(rows)==384 and {tuple(row['task']) for row in rows}==expected
    for phase in ('F','B'):
        actual=[(r['task'][1],r['task'][3]) for r in rows if r['task'][0]==phase]
        assert actual==[(doc,chunk) for doc in range(6) for chunk in (range(32) if phase=='F' else reversed(range(32)))]
    free=[];live={};mapping={str(doc):[None]*16 for doc in range(6)}
    host=set();contexts=set();page_count=host_peak=context_peak=0;sequence=[];previous=0.
    for row in rows:
        phase,doc,_,chunk=row['task'];start=chunk*1024;end=min(start+1024,LENGTHS[doc])
        assert row['start']>=previous and row['stop']>row['start'];previous=row['stop']
        sequence.append([phase,doc,start,end])
        if phase=='F':
            assert (doc,chunk) not in host;host.add((doc,chunk));contexts.add(doc)
            for page in range((start+2047)//2048,(end+2047)//2048):
                assert mapping[str(doc)][page] is None
                slot=free.pop(0) if free else page_count
                if slot==page_count:page_count+=1
                assert slot not in live;live[slot]=(doc,page);mapping[str(doc)][page]=slot
            host_peak=max(host_peak,len(host));context_peak=max(context_peak,len(contexts))
        else:
            assert (doc,chunk) in host;host.remove((doc,chunk))
        for page in range((end+2047)//2048):assert live[mapping[str(doc)][page]]==(doc,page),'KV prefix owner changed'
        if phase=='B':
            for page in range((start+2047)//2048,(end+2047)//2048):
                slot=mapping[str(doc)][page];assert live.pop(slot)==(doc,page);free.append(slot)
            if start==0:contexts.remove(doc)
    assert not live and not host and not contexts
    assert 16<=page_count<=21 and context_peak<=3
    assert all(len(set(row))==16 and None not in row for row in mapping.values())
    return dict(physical_gpu=GPUS[stage],page_mapping=mapping,operation_sequence=sequence,
        peak_live_KV_pages=page_count,peak_live_host_blocks=host_peak,
        peak_live_document_contexts=context_peak,max_document_contexts=max(2,context_peak))


def build(forward,backward):
    parts=[[min(1024,total-start) for start in range(0,total,1024)] for total in LENGTHS]
    records=[];rejected=[]
    for name,policy in [('alternate',['alternate']*6),('phase',['alternate','alternate','forward_first','forward_first','alternate','alternate'])]:
        trial=simulate(forward,backward,parts,GPUS,capacity=[40*1024]*5+[max(LENGTHS)],bandwidth=12,policy=policy)
        try:
            stages=[color(trial['trace'],stage) for stage in range(6)]
            compiled=wire.compile_trace(trial['trace'],LENGTHS,GPUS,bandwidth=12)
            assert wire.drain(compiled)['complete']
            records.append(dict(repetition=1,variant='last_stage_natural_cap',order=name,stages=stages,compiled=compiled,
                estimated_seconds=trial['estimated_seconds'],costs_are_ordering_proxies=True))
        except AssertionError as error:rejected.append(dict(order=name,error=str(error)))
    assert records,'No program fits native page/context limits'
    chosen=next((row for row in records if row['order']=='phase'),records[0])
    # Existing model interfaces select record1. Both records are CPU programs,
    # not measured training repetitions or evidence of comparative speed.
    return dict(schema='large_sft_fresh_fixed_program_v1',records=[records[0],chosen],rejected=rejected,
        scope=__doc__,actual_GPU_executed=False,model_memory_admitted=False,MFU_qualified=False)
