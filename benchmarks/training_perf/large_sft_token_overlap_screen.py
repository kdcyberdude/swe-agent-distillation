"""Capacity-constrained full-document token F/B pipeline DAG planning.

Each document's final-stage backward waits for its whole forward/head input.
Reverse token order preserves future-query KV gradients. A stage can overlap
next-document forward only after old backward releases enough actual tokens;
host/value and KV slots are shared, without double-document caches or padding.
This CPU model is not a GPU executor, memory proof or MFU qualification.
"""
import heapq


def simulate(forward,backward,tokens,stages,*,capacity,bandwidth=20,policy='alternate'):
    documents=len(tokens);count=len(stages)
    assert policy in ('alternate','backward_first','forward_first')
    caps=[capacity]*count if isinstance(capacity,int) else list(capacity)
    assert len(caps)==count and min(caps)>=max(sum(parts) for parts in tokens)
    tasks=[(phase,doc,stage,chunk) for phase in ('F','B') for doc in range(documents)
        for stage in range(count) for chunk in range(len(tokens[doc]))]
    parents={task:[] for task in tasks}
    for phase,doc,stage,chunk in tasks:
        row=parents[phase,doc,stage,chunk]
        if phase=='F':
            if stage:row.append(('F',doc,stage-1,chunk))
            if chunk:row.append(('F',doc,stage,chunk-1))
            elif doc:row.append(('F',doc-1,stage,len(tokens[doc-1])-1))
        else:
            row.append(('F',doc,stage,chunk))
            if stage+1<count:row.append(('B',doc,stage+1,chunk))
            if chunk+1<len(tokens[doc]):row.append(('B',doc,stage,chunk+1))
            else:
                # Original full-document head loss, then exactly one backward
                # document per stage. New forward may already be in progress.
                if stage==count-1:row.append(('F',doc,count-1,len(tokens[doc])-1))
                if doc:row.append(('B',doc-1,stage,0))
        parents[phase,doc,stage,chunk]=list(dict.fromkeys(row))
    successors={task:[] for task in tasks};remaining={task:len(row) for task,row in parents.items()}
    for task,row in parents.items():
        for parent in row:successors[parent].append(task)
    devices=list(dict.fromkeys(stages))
    ready=[[] for _ in stages];busy={gpu:False for gpu in devices};last={gpu:None for gpu in devices}
    live=[0]*count;peaks=[0]*count;owned=[set() for _ in stages]
    tx={gpu:0. for gpu in devices};rx={gpu:0. for gpu in devices}
    events=[];serial=0;trace=[];finished={};arrivals={};transferred=0
    def event(at,kind,task):
        nonlocal serial
        heapq.heappush(events,(at,serial,kind,task));serial+=1
    def priority(task,gpu):
        phase,doc,_,chunk=task
        preferred=('F' if last[gpu]=='B' else 'B') if policy=='alternate' else ('B' if policy=='backward_first' else 'F')
        return phase!=preferred,doc,-task[2] if phase=='F' else task[2],chunk if phase=='F' else -chunk
    for task,n in remaining.items():
        if n==0:event(0.,'ready',task)
    while events:
        now=events[0][0]
        while events and events[0][0]==now:
            _,_,kind,task=heapq.heappop(events);phase,doc,stage,chunk=task
            if kind=='finish':
                busy[stages[stage]]=False;finished[task]=now
                if phase=='B':
                    owned[stage].remove((doc,chunk));live[stage]-=tokens[doc][chunk]
                for child in successors[task]:
                    target=child[2];arrival=now
                    if stages[target]!=stages[stage]:
                        size=tokens[doc][chunk]*5376*2
                        source_gpu,target_gpu=stages[stage],stages[target]
                        start=max(now,tx[source_gpu],rx[target_gpu]);arrival=start+size/(bandwidth*1e9)
                        tx[source_gpu]=rx[target_gpu]=arrival;transferred+=size
                    event(arrival,'dependency',child)
            else:
                if kind=='dependency':remaining[task]-=1
                if remaining[task]==0:
                    assert task not in arrivals
                    arrivals[task]=now;ready[stage].append(task)
        for gpu in devices:
            if busy[gpu]:continue
            eligible=[task for stage in range(count) if stages[stage]==gpu for task in ready[stage]
                if task[0]=='B' or live[stage]+tokens[task[1]][task[3]]<=caps[stage]]
            if not eligible:continue
            task=min(eligible,key=lambda task:priority(task,gpu));phase,doc,stage,chunk=task
            ready[stage].remove(task);busy[gpu]=True;last[gpu]=phase
            if phase=='F':
                assert (doc,chunk) not in owned[stage]
                owned[stage].add((doc,chunk));live[stage]+=tokens[doc][chunk]
                peaks[stage]=max(peaks[stage],live[stage]);assert live[stage]<=caps[stage]
            else:assert (doc,chunk) in owned[stage]
            duration=(forward if phase=='F' else backward)[doc][stage][chunk]
            assert duration>0
            stop=now+duration
            trace.append(dict(task=task,gpu=stages[stage],start=now,stop=stop,
                ready=arrivals[task],retained_tokens_at_start=live[stage]))
            event(stop,'finish',task)
    assert len(finished)==len(tasks),'Capacity-constrained schedule incomplete'
    assert not any(live) and not any(owned) and not any(busy.values()) and not any(ready)
    for row in trace:
        for parent in parents[tuple(row['task'])]:assert finished[parent]<=row['start']
    for gpu in devices:
        previous=0.
        for row in (row for row in trace if row['gpu']==gpu):
            assert row['start']>=previous,'Virtual stages cannot execute concurrently on one GPU'
            previous=row['stop']
    return dict(estimated_seconds=max(finished.values()),task_count=len(tasks),
        peak_retained_tokens=peaks,capacity_tokens_per_stage=caps,transfer_bytes=transferred,
        stage_compute_seconds=[sum(row['stop']-row['start'] for row in trace if row['task'][2]==stage) for stage in range(count)],
        GPU_compute_seconds={gpu:sum(row['stop']-row['start'] for row in trace if row['gpu']==gpu) for gpu in devices},
        trace=trace)
