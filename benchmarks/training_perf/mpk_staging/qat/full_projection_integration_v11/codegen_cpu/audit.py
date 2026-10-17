"""Actual generated graph row/event audit, stdlib only, no execution proof."""
from collections import defaultdict,Counter
def audit(graph,plan):
    tasks=graph['all_tasks'];events=graph['all_events'];cap=16*plan['config']['thread_N'];tile=plan['config']['thread_N'];nt=plan['N']//tile;rows=plan['partials']['shape'][0]
    counts=Counter(t['task_type'] for t in tasks)
    if any(counts[k]!=v for k,v in {133:len(plan['tasks']),132:nt,134:nt}.items()):raise ValueError('Exact coalesced native/reducer/epilogue task counts required')
    producers=defaultdict(set)
    for i,t in enumerate(tasks):producers[t['trigger_event']].add(i)
    def ancestors(index):
        pending=[index];visited=set()
        while pending:
            i=pending.pop()
            if i in visited:continue
            visited.add(i);event=tasks[i]['dependent_event']
            if 0<=event<len(events):pending.extend(producers[event])
        return visited
    writers={};actual_groups=[];reducer_by_col={};epilogue_by_col={}
    def require_descriptor(d,name,dims,stride,offset):
        if d['base_ptr']!=name or d['dims']!=dims or d['strides']!=stride or d['offset']!=offset:raise ValueError('Original root/view offset/dim/stride binding differs')
    for i,t in enumerate(tasks):
        ty=t['task_type']
        if ty not in (132,133,134):continue
        if t['task_offset']!=0 or t['request_id']!=0 or t['kv_idx']!=0 or t['merge_task_offset']!=0:raise ValueError('Fixed primitive task metadata union must be zero')
        if ty==133:
            if len(t['inputs'])!=4 or not 1<=len(t['outputs'])<=3:raise ValueError('Native wholeCTA descriptor counts')
            shapes=[(1,plan['K']),(plan['K']//16,plan['N']*2),(plan['K']//32,plan['N']),(1,plan['N'])]
            for d,name,shape in zip(t['inputs'],('qat_A','qat_B_original_repacked','qat_scales_original_permuted','qat_output'),shapes):require_descriptor(d,name,list(shape),[shape[1],1],0)
            own=[]
            for d in t['outputs']:
                row=d['offset']//(cap*4);require_descriptor(d,'qat_partials',[1,cap],[cap,1],row*cap*4)
                if not 0<=row<rows or row in writers:raise ValueError('Duplicate/out-of-bounds native partial row write')
                writers[row]=i;own.append(row)
            actual_groups.append(tuple(own))
    if set(writers)!=set(range(rows)) or sorted(actual_groups)!=sorted(tuple(t['output_rows']) for t in plan['tasks']):raise ValueError('WholevirtualCTA row grouping differs from native plan')
    for i,t in enumerate(tasks):
        if t['task_type']==132:
            if len(t['inputs'])!=1 or len(t['outputs'])!=1:raise ValueError('Reducer descriptor count')
            a,b=t['inputs'][0],t['outputs'][0];col=b['offset']//(cap*4)
            if not 0<=col<nt or col in reducer_by_col:raise ValueError('Duplicate/out-of-bounds reducer')
            begin=plan['tile_row_offsets'][col];end=plan['tile_row_offsets'][col+1] if col+1<nt else rows
            require_descriptor(a,'qat_partials',[end-begin,cap],[cap,1],begin*cap*4);require_descriptor(b,'qat_reduced',[1,cap],[cap,1],col*cap*4)
            if not {writers[row] for row in range(begin,end)}<=ancestors(i):raise ValueError('Reducer missing original native row producer dependency')
            reducer_by_col[col]=i
    for i,t in enumerate(tasks):
        if t['task_type']==134:
            if len(t['inputs'])!=1 or len(t['outputs'])!=1:raise ValueError('Epilogue descriptor count')
            a,b=t['inputs'][0],t['outputs'][0];col=b['offset']//(tile*2)
            if not 0<=col<nt or col in epilogue_by_col:raise ValueError('Duplicate/out-of-bounds BF16 output tile')
            require_descriptor(a,'qat_reduced',[1,cap],[cap,1],col*cap*4);require_descriptor(b,'qat_output',[1,tile],[plan['N'],1],col*tile*2)
            if reducer_by_col[col] not in ancestors(i):raise ValueError('Native epilogue missing ordered FP32 reduction dependency')
            epilogue_by_col[col]=i
    ends=[i for i,e in enumerate(events) if e['event_type']==910]
    if len(ends)!=1:raise ValueError('One projection END event required')
    completed=set()
    for leaf in producers[ends[0]]:completed|=ancestors(leaf)
    real={i for i,t in enumerate(tasks) if t['task_type'] in (132,133,134)}
    if not real<=completed:raise ValueError('Orphan native/reducer/epilogue task outside END dependencies')
    return dict(passed=True,CPU_only=True,symbolic_non_executable=True,task_counts=dict(counts),rows=rows,unique_native_row_writers=len(writers),wholeCTA_groups=len(actual_groups),reducers=nt,epilogues=nt,all_model_tasks_reach_END=True,all_rows_and_alias_offsets_checked=True,actual_gpu_execution=False)
