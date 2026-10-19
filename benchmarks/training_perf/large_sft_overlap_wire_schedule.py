"""Compile the fixed compute trace into ordered P2P and buffer lifetimes.

Every wire has the same global order at both endpoints. Receives may precede
their consuming compute, using explicitly colored input slots. This avoids
coupling a produced send to the next compute's possibly unrelated receive.
CPU rendezvous completion is necessary; actual CUDA/NCCL proofs remain required.
"""


def compile_trace(trace,lengths,gpus,bandwidth=20):
    assert len(lengths)==6 and all(31744<t<=32212 for t in lengths)
    assert sorted(gpus)==list(range(6)) and bandwidth>0
    tasks={tuple(row['task']):row for row in trace}
    expected={(phase,doc,stage,chunk) for phase in ('F','B') for doc in range(6)
        for stage in range(6) for chunk in range(32)}
    assert len(trace)==len(tasks) and set(tasks)==expected
    tx=[0.]*6;rx=[0.]*6;wires=[]
    for row in sorted(trace,key=lambda row:row['stop']):
        phase,doc,source,chunk=row['task'];destination=source+(1 if phase=='F' else -1)
        assert 0<=row['start']<row['stop']
        if destination not in range(6):continue
        start=chunk*1024;end=min(start+1024,lengths[doc])
        began=max(row['stop'],tx[source],rx[destination]);stopped=began+(end-start)*5376*2/(bandwidth*1e9)
        tx[source]=rx[destination]=stopped
        assert stopped<=tasks[phase,doc,destination,chunk]['start']+1e-10,'Trace cannot deliver input before its consumer'
        wires.append(dict(phase=phase,document=doc,start=start,end=end,source=source,destination=destination,
            begin=began,stop=stopped,producer=list(row['task']),consumer=[phase,doc,destination,chunk]))
    wires.sort(key=lambda row:(row['begin'],row['source'],row['destination'],row['document'],row['start']))
    events=[[] for _ in range(6)]
    for index,wire in enumerate(wires):
        for kind,stage in (('send',wire['source']),('recv',wire['destination'])):
            events[stage].append((wire['begin'],0,index,kind,wire))
    for serial,row in enumerate(trace):events[row['task'][2]].append((row['start'],1,serial,'compute',row))
    programs=[];input_counts=[];output_counts=[]
    for stage,rows in enumerate(events):
        inputs={};outputs={};free_inputs=[];free_outputs=[];input_count=output_count=0;program=[]
        for _,_,index,kind,row in sorted(rows):
            if kind=='recv':
                if free_inputs:slot=free_inputs.pop(0)
                else:slot=input_count;input_count+=1
                task=tuple(row['consumer']);assert task not in inputs
                inputs[task]=(slot,index)
                program.append(dict(kind=kind,message=index,slot=slot,peer_stage=row['source'],
                    peer=gpus[row['source']],start=row['start'],end=row['end']))
            elif kind=='send':
                slot=outputs.pop(tuple(row['producer']));free_outputs.append(slot)
                program.append(dict(kind=kind,message=index,slot=slot,peer_stage=row['destination'],
                    peer=gpus[row['destination']],start=row['start'],end=row['end']))
            else:
                phase,doc,_,chunk=row['task'];task=tuple(row['task'])
                input_slot=input_message=output_slot=None
                if not ((phase=='F' and stage==0) or (phase=='B' and stage==5)):
                    input_slot,input_message=inputs.pop(task);free_inputs.append(input_slot)
                if (phase=='F' and stage<5) or (phase=='B' and stage>0):
                    if free_outputs:output_slot=free_outputs.pop(0)
                    else:output_slot=output_count;output_count+=1
                    outputs[task]=output_slot
                program.append(dict(kind=kind,task=list(task),phase=phase,document=doc,start=chunk*1024,
                    end=min(chunk*1024+1024,lengths[doc]),input_slot=input_slot,input_message=input_message,output_slot=output_slot))
        assert not inputs and not outputs
        for phase in ('F','B'):
            order=[(row['document'],row['start']) for row in program if row['kind']=='compute' and row['phase']==phase]
            expected=[(doc,start) for doc,total in enumerate(lengths)
                for start in (range(0,total,1024) if phase=='F' else reversed(range(0,total,1024)))]
            assert order==expected,'Original forward/backward document and token order required'
        programs.append(program);input_counts.append(input_count);output_counts.append(output_count)
    return dict(gpus=list(gpus),lengths=list(lengths),programs=programs,messages=wires,
        input_slots=input_counts,output_slots=output_counts,
        packet_capacity_bytes=1024*5376*2)


def drain(compiled):
    """Require even blocking matching transfers to complete; verify slot owners."""
    rows=compiled['programs'];cursor=[0]*6;inputs=[{} for _ in range(6)];outputs=[{} for _ in range(6)]
    transfers=computes=0;delivered=set()
    while any(cursor[i]<len(rows[i]) for i in range(6)):
        progress=False
        for stage in range(6):
            if cursor[stage]==len(rows[stage]):continue
            row=rows[stage][cursor[stage]]
            if row['kind']=='recv':continue
            if row['kind']=='compute':
                if row['input_slot'] is not None:
                    assert inputs[stage].pop(row['input_slot'])==row['input_message'],'Input slot owner changed'
                if row['output_slot'] is not None:
                    assert row['output_slot'] not in outputs[stage],'Output slot still live'
                    outputs[stage][row['output_slot']]=row['task']
                computes+=1
            else:
                assert row['kind']=='send';peer=row['peer_stage']
                if cursor[peer]==len(rows[peer]):continue
                other=rows[peer][cursor[peer]]
                if other['kind']!='recv' or other['message']!=row['message']:continue
                assert other['peer_stage']==stage and (row['start'],row['end'])==(other['start'],other['end'])
                wire=compiled['messages'][row['message']]
                assert outputs[stage].pop(row['slot'])==wire['producer'],'Output slot owner changed'
                assert other['slot'] not in inputs[peer],'Input slot still live'
                assert row['message'] not in delivered
                inputs[peer][other['slot']]=row['message'];delivered.add(row['message'])
                cursor[peer]+=1;transfers+=1
            cursor[stage]+=1;progress=True
        if not progress:
            return dict(complete=False,transfers=transfers,computes=computes,
                frontier=[dict(stage=i,cursor=cursor[i],event=rows[i][cursor[i]]) for i in range(6) if cursor[i]<len(rows[i])])
    assert not any(inputs) and not any(outputs) and transfers==len(compiled['messages'])==1920 and computes==2304
    return dict(complete=True,transfers=transfers,computes=computes,all_buffer_owners_closed=True)
