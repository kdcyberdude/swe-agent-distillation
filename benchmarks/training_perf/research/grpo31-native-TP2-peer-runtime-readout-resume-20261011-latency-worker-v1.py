"""Default-off native TP2 latency diagnostic; original correctness/lifetimes retained."""
import ast,hashlib,math,statistics
from pathlib import Path
_physical=Path(__file__).resolve()
_prior=_physical.with_name('grpo31-native-TP2-peer-probe-queue-output-recovery-resume-20261011-worker-v5.py')
_raw=_prior.read_bytes()
if len(_raw)!=15789 or hashlib.sha256(_raw).hexdigest()!='ee048592bff904d10709eaa9ef582d966ada530cb847e441b7d6fddd88fd7501':raise ValueError('Frozen native visibility worker')
_original=_raw.decode()
_seams=[
 ("PREFIX=ROOT/'benchmarks/training_perf/research/grpo31-native-TP2-peer-probe-queue-output-recovery-resume-20261011-'","PREFIX=ROOT/'benchmarks/training_perf/research/grpo31-native-TP2-peer-runtime-readout-resume-20261011-'"),
 ("PREP=Path(str(PREFIX)+'preparation-v5.json')","PREP=Path(str(PREFIX)+'latency-preparation-v1.json')"),
 ("            records.append(","            require(set(backends+[captured_backend])<={'CUSTOM','PYNCCL'},'Selected native backend already qualified; optional binary held')\n            latency=measure_latency(torch,dist,group,fill,check,lambda:call(x),g,gy,consumer,trace,deadline)\n            records.append("),
 ("'producer_event_consumer_wait':True}","'producer_event_consumer_wait':True,'latency_gpu_event_ms':latency}"),
 ("    del g,gy\n    retire", "    peer_records=[None,None]\n    dist.all_gather_object(peer_records,records,group=group.cpu_group)\n    rank_max=rank_max_summary(peer_records)\n    del g,gy\n    retire"),
 ("'timing_measured':False", "'timing_measured':True,'rank_max_latency':rank_max,'timing_scope':'30 corresponding GPU event intervals per rank/mode; max of independent durations, no cross-device clock subtraction'"),
 ("'schema':'grpo31_native_TP2_peer_probe_result_v1'","'schema':'grpo31_native_TP2_peer_latency_result_v1'"),
 ]
_compiled=_original
for _before,_after in _seams:
    if _compiled.count(_before)!=1:raise ValueError('One declared latency seam')
    _compiled=_compiled.replace(_before,_after)
_inverse=_compiled
for _before,_after in reversed(_seams):_inverse=_inverse.replace(_after,_before)
if _inverse!=_original:raise ValueError('Full worker inverse except declared timing/identity seams')
_tree=ast.parse(_compiled);_entry=_tree.body.pop()
if not(isinstance(_entry,ast.If) and ast.unparse(_entry.test)=="__name__ == '__main__'"):raise ValueError('Exact original final entry')
exec(compile(_tree,str(_physical)+':native_matched_latency','exec'),globals())

def measure_latency(torch,dist,group,fill,check,call,graph,graph_output,consumer,trace,deadline):
    result={}
    for mode in ('eager','graph'):
        samples=[]
        for index in range(40):
            require(time.monotonic()<deadline,'Bounded matched latency execution')
            epoch=8+index+(0 if mode=='eager' else 40)
            fill(epoch)
            # Resolve input producer dependency on BOTH ranks before the timing interval.
            consumer.synchronize();dist.barrier(group=group.cpu_group)
            before=len(trace)
            if index>=10:
                start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                start.record(consumer)
            if mode=='eager':output=call()
            else:graph.replay();output=graph_output
            if index>=10:
                end.record(consumer);end.synchronize()
                value=start.elapsed_time(end)
                require(type(value)is float and math.isfinite(value) and value>0,'Finite positive local CUDA event duration')
                samples.append(value)
            # Full GPU reference and boolean-only checks occur after end completion.
            check(output,epoch)
            if mode=='eager':require(successful_backend(trace,before) in ('CUSTOM','PYNCCL'),'Observed selected native timing backend')
        require(len(samples)==30,'Exactly30 timing repetitions after10warmups')
        result[mode]=samples
    return dict(result,warmup_repetitions=10,timed_repetitions=30,input_ready_before_start=True,numerical_check_after_end=True,CPU_tensor_operand_transport=False)

def rank_max_summary(rows):
    require(type(rows)is list and len(rows)==2 and all(type(r)is list and len(r)==16 for r in rows),'Two complete latency rank ledgers')
    result=[];seen=set()
    for a,b in zip(*rows):
        key=(a['dtype'],tuple(a['shape']),a['arm'])
        require(key==(b['dtype'],tuple(b['shape']),b['arm']) and key not in seen,'Aligned unique same-input/backend cases');seen.add(key)
        require(a['eager_backends']==b['eager_backends'] and a['captured_backend']==b['captured_backend'] and set(a['eager_backends']+[a['captured_backend']])<={'CUSTOM','PYNCCL'},'Same qualified backend on both ranks')
        record=dict(dtype=a['dtype'],shape=a['shape'],arm=a['arm'],eager_backend=a['eager_backends'][0],graph_backend=a['captured_backend'])
        for mode in ('eager','graph'):
            left=a['latency_gpu_event_ms'][mode];right=b['latency_gpu_event_ms'][mode]
            require(len(left)==len(right)==30 and all(type(x)is float and math.isfinite(x) and x>0 for x in left+right),'30 finite independent-rank event durations')
            values=[max(x,y) for x,y in zip(left,right)]
            record[mode]=dict(rank0_gpu_event_ms=left,rank1_gpu_event_ms=right,corresponding_rank_max_ms=values,median_rank_max_ms=statistics.median(values),p95_rank_max_ms=sorted(values)[28],mean_rank_max_ms=statistics.mean(values),hypothetical_120_same_shape_row_collectives_ms=120*statistics.median(values))
        result.append(record)
    return result

if __name__=='__main__':
    if '--run' not in sys.argv:
        require(len(sys.argv)==1,'Defaultoff has no authority flags');print('DEFAULT_OFF_TP2_LATENCY_ROOT_AUTHORITY_REQUIRED')
    else:main()
