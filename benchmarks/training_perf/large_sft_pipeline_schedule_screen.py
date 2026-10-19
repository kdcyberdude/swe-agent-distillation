"""CPU-only pipeline DAG estimate from current phase spans; never admission.

Six natural documents remain intact. Model layer F/B dependencies, exclusive
GPU compute and endpoint-serialized activation/gradient transfers. Costs are
extrapolations from instrumented overlapping regions, including an estimated
four-KV unshared global VJP. This is a planning screen, not a rigorous bound,
prediction, memory proof, numerical qualification or measured MFU.
"""
import argparse
import hashlib
import heapq
import json
from pathlib import Path

TOKENS=(32140,32101,32212,32142,32078,32157)
USEFUL_FLOPS=29661715347275776
PEAK=1124.1e12


def simulate(assignment,costs,tokens,bandwidth,policy='backward_oldest'):
    """List schedule whole-document layer tasks; no sequence segmentation."""
    layers=len(assignment);gpus=len(costs);documents=len(tokens)
    tasks=[(phase,doc,layer) for phase in ('F','B') for doc in range(documents) for layer in range(layers)]
    dependencies={task:[] for task in tasks}
    for phase,doc,layer in tasks:
        if phase=='F' and layer:dependencies[phase,doc,layer].append(('F',doc,layer-1))
        if phase=='B':
            dependencies[phase,doc,layer].append(('F',doc,layer))
            if layer+1<layers:dependencies[phase,doc,layer].append(('B',doc,layer+1))
    successors={task:[] for task in tasks}
    remaining={task:len(parents) for task,parents in dependencies.items()}
    for task,parents in dependencies.items():
        for parent in parents:successors[parent].append(task)
    events=[];serial=0;ready=[[] for _ in range(gpus)];busy=[False]*gpus
    transmit=[0.]*gpus;receive=[0.]*gpus;trace=[];arrivals={};finished={};bytes_sent=0
    assert policy in ('backward_oldest','backward_breadth','forward_breadth','critical_path')
    remaining_path={}
    for doc in range(documents):
        backward=sum(costs[assignment[layer]][layer][1] for layer in range(layers))
        for layer in range(layers):
            remaining_path['F',doc,layer]=(backward+sum(costs[assignment[i]][i][0] for i in range(layer,layers)))*tokens[doc]/TOKENS[2]
            remaining_path['B',doc,layer]=sum(costs[assignment[i]][i][1] for i in range(layer+1))*tokens[doc]/TOKENS[2]
    def priority(task):
        phase,doc,layer=task
        if policy=='backward_oldest':return phase!='B',doc,-layer
        if policy=='backward_breadth':return phase!='B',layer,doc
        if policy=='forward_breadth':return phase!='F',layer,doc
        return -remaining_path[task],doc,layer
    def event(at,kind,task):
        nonlocal serial
        heapq.heappush(events,(at,serial,kind,task));serial+=1
    for task,count in remaining.items():
        if not count:event(0.,'ready',task)
    while events:
        now=events[0][0]
        while events and events[0][0]==now:
            _,_,kind,task=heapq.heappop(events)
            gpu=assignment[task[2]]
            if kind=='finish':
                busy[gpu]=False;finished[task]=now
                for successor in successors[task]:
                    target=assignment[successor[2]];arrival=now
                    if target!=gpu:
                        size=tokens[task[1]]*5376*2
                        start=max(now,transmit[gpu],receive[target])
                        arrival=start+size/(bandwidth*1e9)
                        transmit[gpu]=receive[target]=arrival;bytes_sent+=size
                    event(arrival,'dependency',successor)
            else:
                if kind=='dependency':remaining[task]-=1
                if remaining[task]==0:
                    assert task not in arrivals
                    arrivals[task]=now;ready[gpu].append(task)
        for gpu in range(gpus):
            if busy[gpu] or not ready[gpu]:continue
            task=min(ready[gpu],key=priority)
            ready[gpu].remove(task);busy[gpu]=True
            duration=costs[gpu][task[2]][task[0]=='B']*tokens[task[1]]/TOKENS[2]
            stop=now+duration;trace.append(dict(task=task,gpu=gpu,start=now,stop=stop,ready=arrivals[task]))
            event(stop,'finish',task)
    assert len(finished)==len(tasks) and all(not x for x in ready) and not any(busy)
    for gpu in range(gpus):
        previous=0.
        for row in [x for x in trace if x['gpu']==gpu]:
            assert row['start']>=previous and row['start']>=row['ready'];previous=row['stop']
    return dict(estimated_seconds=max(finished.values()),transfer_bytes=bytes_sent,
        task_count=len(tasks),per_GPU_compute_seconds=[sum(x['stop']-x['start'] for x in trace if x['gpu']==g) for g in range(gpus)],trace=trace)


def costs_from_profile(profile):
    costs=[]
    for record in profile['records']:
        assert record['rank']==len(costs)
        rows=record['objectives'][0]['operations']
        def seconds(label,stage):return sum(x['stream_seconds'] for x in rows if x['label']==label and x['stage']==stage)
        def norm(stage,dim):return sum(x['stream_seconds'] for x in rows if x['label'].startswith('norm_'+('VJP' if stage=='inner_backward' else 'forward')+'/D'+str(dim)) and x['stage']==stage)
        def projection(stage,kind,backward=False):
            prefix='frozen_VJP/' if backward else 'frozen_forward_service/'
            total=0.
            for stem,local_units,global_factor in (('q_proj',70,2),('k_proj',55,.5),('v_proj',50,0),('o_proj',70,2)):
                total+=seconds(prefix+stem,stage)/local_units*(global_factor if kind=='global' else 1)
            return total
        gpu=[]
        for layer in range(60):
            kind='global' if layer%6==5 else 'local';count=10 if kind=='global' else 50;dim=512 if kind=='global' else 256
            f=(seconds('whole_MLP_module','forward')/60+projection('forward',kind)
                +seconds('attention_core/'+kind+'/forward','forward')/count
                +norm('forward',5376)/60+norm('forward',dim)/count)
            replay=(seconds('whole_MLP_module','recompute')/60+projection('recompute',kind)
                +norm('recompute',5376)/60+norm('recompute',dim)/count)
            mlp=sum(seconds('frozen_VJP/'+stem,'inner_backward') for stem in ('gate_proj','up_proj','down_proj'))/60
            attention=seconds('attention_core/'+kind+'/vjp','inner_backward')/count
            if kind=='global':attention*=4/(3 if record['rank'] in (2,3,4) else 5)
            b=replay+mlp+projection('inner_backward',kind,True)+attention+norm('inner_backward',5376)/60+norm('inner_backward',dim)/count
            assert f>0 and b>0;gpu.append((f,b))
        costs.append(gpu)
    assert len(costs)==6
    return costs


def assignments(costs):
    # Rotate interleaved stages so global layers do not all land on one card.
    ring=(2,0,3,1,4,5)
    rotated=[ring[(layer+layer//6)%6] for layer in range(60)]
    load=[0.]*6;greedy=[None]*60
    for layer in (*range(5,60,6),*(i for i in range(60) if i%6!=5)):
        available=(0,1,5) if layer%6==5 else range(6)
        gpu=min(available,key=lambda g:load[g]+sum(costs[g][layer]))
        greedy[layer]=gpu;load[gpu]+=sum(costs[gpu][layer])
    return dict(rotated_interleaved=rotated,global_on_5090_greedy=greedy)


def run(profile_path,output):
    profile=json.loads(profile_path.read_text());assert profile['all5280_state_bytes_and_metadata_exact']
    costs=costs_from_profile(profile);results=[]
    for name,assignment in assignments(costs).items():
        for bandwidth in (5,10,20):
            for policy in ('backward_oldest','backward_breadth','forward_breadth','critical_path'):
                result=simulate(assignment,costs,TOKENS,bandwidth,policy)
                result.pop('trace')
                result.update(assignment_name=name,assignment=assignment,policy=policy,PCIe_GBps_per_endpoint=bandwidth,
                    overhead_sensitivity=[dict(additional_seconds=extra,estimated_seconds=result['estimated_seconds']+extra,
                        estimated_MFU_percent=100*USEFUL_FLOPS/((result['estimated_seconds']+extra)*PEAK)) for extra in (0,2,4,6,8)])
                results.append(result)
    report=dict(schema='large_sft_pipeline_DAG_planning_screen_v2',scope=__doc__,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        profile_path=str(profile_path),profile_sha256=hashlib.sha256(profile_path.read_bytes()).hexdigest(),
        actual_tokens=TOKENS,full_documents=6,admitted=False,MFU_qualified=False,training_quality_qualified=False,
        omitted=['Actual native4KV service measurements','Host root/O IO and buffer capacity','Full-duplex physical route contention','Freshness/abort protocol CPU cost','CUDA graph/stream interactions','Cross-architecture numerical/gradient and quality gates'],results=results)
    assert not output.exists();output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(args.profile,args.output)
