"""Closed CPU taskgraph audit; no compiler/model/device imports."""
from collections import Counter,defaultdict
EXPECTED={0:1,10:1,120:18944,122:521,123:50,124:280,125:355,127:15,130:256,131:1}
def audit(graph):
    tasks=graph['all_tasks'];events=graph['all_events']
    counts=dict(Counter(t['task_type'] for t in tasks))
    if len(tasks)!=20424 or counts!=EXPECTED:raise ValueError('complete E2B resident task counts differ')
    ends=[i for i,e in enumerate(events) if e['event_type']==910]
    if len(ends)!=1 or events[ends[0]]['num_triggers']!=1:raise ValueError('one single-trigger END required')
    producers=defaultdict(list)
    for i,t in enumerate(tasks):producers[t['trigger_event']].append(i)
    leaves=producers[ends[0]]
    if len(leaves)!=1 or tasks[leaves[0]]['task_type']!=131:raise ValueError('sole final131 END producer required')
    visited=set();pending=list(leaves)
    while pending:
        i=pending.pop()
        if i in visited:continue
        visited.add(i);dependency=tasks[i]['dependent_event']
        if 0<=dependency<len(events):pending.extend(producers[dependency])
    required={i for i,t in enumerate(tasks) if t['task_type'] not in (0,10)}
    if not required.issubset(visited):raise ValueError('END does not depend on every real-model/greedy task')
    final=tasks[leaves[0]]
    inputs=final['inputs'];outputs=final['outputs']
    if len(inputs)!=2 or len(outputs)!=1 or outputs[0]['dims']!=[1] or outputs[0]['base_ptr']!='resident_next_token':raise ValueError('final output is not separate next-token buffer')
    return {'passed':True,'task_counts':counts,'tasks':len(tasks),'events':len(events),'sole_END_task':leaves[0],'complete_model_ancestors':len(required),'scope':'CPU graph structure only; no numerical/runtime/trace evidence'}
