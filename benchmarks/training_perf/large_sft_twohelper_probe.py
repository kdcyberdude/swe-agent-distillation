"""One bounded native-word and transported two-helper operation gate.

No model, optimizer, actual SFT work, quality or sustained MFU is credited.
The performance projection charges all measured one-time KV preload latency.
"""
import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import signal
import time
from types import SimpleNamespace

try:
    from . import large_sft_attention_helper_wire as wire
except ImportError:
    import large_sft_attention_helper_wire as wire


def validate_plan(plan):
    assert plan['owner']==4 and plan['helpers']==[1,5] and len(plan['GPU_UUIDs'])==6
    assert plan['cases']==[[32140,'normal'],[32212,'normal'],[16384,'zero'],[16384,'outlier']]
    assert plan['performance_totals']==[32140,32212] and plan['repeats']==2
    assert plan['worker_seconds']==300 and plan['host_GiB']==24 and plan['GPU_GiB']==8 and plan['updates']==0
    assert plan['prospective_saving_seconds_per_update']==3.0
    return plan


def inputs(torch,total,device,pattern,heads):
    gen=torch.Generator(device=device).manual_seed(733+total)
    def values(shape,scale):return torch.randn(shape,device=device,dtype=torch.bfloat16,generator=gen)*scale
    q=values((1,heads*8,total,512),.04);k=values((1,heads,total,512),1.0);v=values(k.shape,.1)
    incoming=values((1,total,heads*8,512),.001)
    if pattern=='zero':
        for value in (q,k,v,incoming):value.zero_()
    elif pattern=='outlier':
        q[:,:,0,0]=1000;k[:,:,0,0]=1000;v[:,:,0,0]=1000;incoming[:,0,:,0]=1
    return q,k,v,incoming


def cached_forward(torch,q,k,v,index):
    total=q.shape[2];layer=SimpleNamespace(index=index,mode='candidate')
    provider=wire.frame.parent.provider if k.shape[1]==1 else wire.frame.parent.parent.provider
    _,frame=provider(layer,torch,total,q.device)
    for start in range(0,total,1024):
        end=min(start+1024,total)
        result=frame.forward(q[:,:,start:end].contiguous(),k[:,:,start:end].contiguous(),v[:,:,start:end].contiguous(),start)
        del result
    return frame,layer.statistics[1]


def close_cached(frame,state):
    frame.forward_cursor.finish();frame.backward_cursor.finish();state.finish()
    report=state.report();assert report['remaining_entries']==report['remaining_bytes']==0
    frame.pending=frame.k=frame.v=None
    return report


def word_gate(torch,device,plan):
    rows=[]
    for total,pattern in plan['cases']:
        q,k,v,incoming=inputs(torch,total,device,pattern,1)
        reference,state=cached_forward(torch,q,k,v,41);reference.begin_backward()
        expected={name:torch.empty(value.shape,dtype=torch.bfloat16,device='cpu') for name,value in zip(('dq','dk','dv'),(q,k,v))}
        for start in reversed(range(0,total,1024)):
            end=min(start+1024,total)
            result=reference.backward(q[:,:,start:end].contiguous(),incoming[:,start:end].contiguous(),start)
            for name,value in zip(expected,result):
                cpu=value.cpu();assert bool(torch.isfinite(cpu).all()),(name,pattern,start)
                expected[name][:,:,start:end].copy_(cpu)
            del result,value,cpu
        native=close_cached(reference,state)
        candidate=wire.frame.Frame(torch,total,device,index=41)
        for start in range(0,total,1024):
            end=min(start+1024,total);candidate.preload(k[:,:,start:end].contiguous(),v[:,:,start:end].contiguous(),start)
        candidate.begin_backward();checks=0
        for start in reversed(range(0,total,1024)):
            end=min(start+1024,total)
            result=candidate.backward(q[:,:,start:end].contiguous(),incoming[:,start:end].contiguous(),start)
            for name,value in zip(expected,result):
                cpu=value.cpu()
                assert torch.equal(cpu.view(torch.int16),expected[name][:,:,start:end].contiguous().view(torch.int16)),(name,pattern,total,start,'Local recomputed statistics changed native BF16 gradient words')
                checks+=1
            del result,value,cpu
        report=candidate.finish()
        rows.append(dict(total=total,pattern=pattern,whole_gradient_word_checks=checks,native=native,helper=report))
        del reference,state,candidate,expected,q,k,v,incoming
    return rows


def consume(request):
    with request.consume() as values:assert not values


def owner_gate(torch,dist,groups,plan,device):
    lock=wire.allocation_lock()
    clients={helper:wire.Client(torch,dist,groups[helper],helper,lock) for helper in wire.HEADS}
    echo_checks=0
    # Exercise every tensor layout, both physical heads and a natural tail.
    for total,start,pattern in ((32140,0,'normal'),(32212,31744,'normal'),(16384,0,'zero'),(16384,0,'outlier')):
        q,k,v,incoming=inputs(torch,total,device,pattern,1);end=min(start+1024,total)
        payload=tuple(value.contiguous() for value in (q[:,:,start:end],k[:,:,start:end],v[:,:,start:end],incoming[:,start:end]))
        requests=[client.submit(wire.ECHO,epoch=0,doc=0,index=41,total=total,start=start,end=end,values=payload) for client in clients.values()]
        for request in requests:
            with request.consume() as outputs:
                for actual,expected in zip(outputs,payload):
                    assert torch.equal(actual.view(torch.int16),expected.view(torch.int16));echo_checks+=1
            del outputs
        del q,k,v,incoming,payload,requests
    # Two documents and two global layers coexist, as in the retained schedule.
    total=32212;q,k,v,incoming=inputs(torch,total,device,'normal',1)
    for doc,index in ((0,41),(0,47),(1,41),(1,47)):
        for start in range(0,total,1024):
            end=min(start+1024,total)
            requests=[client.submit(wire.PRELOAD,epoch=0,doc=doc,index=index,total=total,start=start,end=end,
                values=(k[:,:,start:end].contiguous(),v[:,:,start:end].contiguous())) for client in clients.values()]
            for request in requests:consume(request)
    for doc,index in ((0,47),(0,41),(1,47),(1,41)):
        for start in reversed(range(0,total,1024)):
            end=min(start+1024,total)
            requests=[client.submit(wire.BACKWARD,epoch=0,doc=doc,index=index,total=total,start=start,end=end,
                values=(q[:,:,start:end].contiguous(),incoming[:,start:end].contiguous())) for client in clients.values()]
            for request in requests:
                with request.consume() as outputs:
                    for value in outputs:assert bool(torch.isfinite(value).all())
                del outputs,value
    del q,k,v,incoming,requests
    q,k,v,incoming=inputs(torch,16384,device,'normal',4)
    for heads in (1,4):
        frame,state=cached_forward(torch,q[:,:heads*8],k[:,:heads],v[:,:heads],41);frame.begin_backward()
        for start in reversed(range(0,16384,1024)):
            result=frame.backward(q[:,:heads*8,start:start+1024].contiguous(),incoming[:,start:start+1024,:heads*8].contiguous(),start)
            del result
        close_cached(frame,state);del frame,state
    torch.cuda.synchronize(device);del q,k,v,incoming
    rows=[];epoch=0
    for repeat in range(plan['repeats']):
        for total in plan['performance_totals']:
            epoch+=1;q,k,v,incoming=inputs(torch,total,device,'normal',4)
            # Alternate order. Both paths create forward/statistic state before timing B.
            variants=('native','split') if (repeat+total)%2 else ('split','native')
            measurement=dict(repeat=repeat,total=total,order=variants)
            for variant in variants:
                if variant=='native':
                    frame,state=cached_forward(torch,q,k,v,41);frame.begin_backward()
                    torch.cuda.synchronize(device);began=time.monotonic()
                    for start in reversed(range(0,total,1024)):
                        end=min(start+1024,total)
                        result=frame.backward(q[:,:,start:end].contiguous(),incoming[:,start:end].contiguous(),start)
                        del result
                    torch.cuda.synchronize(device)
                    measurement['native_backward_seconds']=time.monotonic()-began
                    close_cached(frame,state);del frame,state
                else:
                    locals=[]
                    for head in (2,3):
                        first,last=head*8,(head+1)*8
                        current,state=cached_forward(torch,q[:,first:last],k[:,head:head+1],v[:,head:head+1],41)
                        current.begin_backward();locals.append((head,current,state))
                    torch.cuda.synchronize(device);began=time.monotonic()
                    for start in range(0,total,1024):
                        end=min(start+1024,total);requests=[]
                        for helper,client in clients.items():
                            head=wire.HEADS[helper]
                            requests.append(client.submit(wire.PRELOAD,epoch=epoch,doc=0,index=41,total=total,start=start,end=end,
                                values=(k[:,head:head+1,start:end].contiguous(),v[:,head:head+1,start:end].contiguous())))
                        for request in requests:consume(request)
                    measurement['all_KV_preload_seconds']=time.monotonic()-began
                    torch.cuda.synchronize(device);began=time.monotonic()
                    for start in reversed(range(0,total,1024)):
                        end=min(start+1024,total);length=end-start;requests=[]
                        dq=torch.empty((1,32,length,512),device=device,dtype=torch.bfloat16)
                        dk=torch.empty((1,4,length,512),device=device,dtype=torch.bfloat16);dv=torch.empty_like(dk)
                        for helper,client in clients.items():
                            head=wire.HEADS[helper];first,last=head*8,(head+1)*8
                            requests.append((head,client.submit(wire.BACKWARD,epoch=epoch,doc=0,index=41,total=total,start=start,end=end,
                                values=(q[:,first:last,start:end].contiguous(),incoming[:,start:end,first:last].contiguous()))))
                        # Remote sends precede local work; response joins follow it.
                        for head,current,_ in locals:
                            first,last=head*8,(head+1)*8
                            outputs=current.backward(q[:,first:last,start:end].contiguous(),incoming[:,start:end,first:last].contiguous(),start)
                            dq[:,first:last].copy_(outputs[0]);dk[:,head:head+1].copy_(outputs[1]);dv[:,head:head+1].copy_(outputs[2]);del outputs
                        for head,request in requests:
                            with request.consume() as outputs:
                                first,last=head*8,(head+1)*8
                                dq[:,first:last].copy_(outputs[0]);dk[:,head:head+1].copy_(outputs[1]);dv[:,head:head+1].copy_(outputs[2])
                            del outputs
                        del dq,dk,dv,requests
                    torch.cuda.synchronize(device)
                    measurement['split_backward_including_host_roundtrips_seconds']=time.monotonic()-began
                    for _,current,state in locals:close_cached(current,state)
                    del current,state,locals
            measurement['saving_per_global_doc_seconds']=measurement['native_backward_seconds']-measurement['split_backward_including_host_roundtrips_seconds']-measurement['all_KV_preload_seconds']
            rows.append(measurement);del q,k,v,incoming
    for client in clients.values():consume(client.submit(wire.EOF,epoch=epoch,doc=0,index=41,total=32212))
    return dict(echo_whole_tensor_word_checks=echo_checks,performance=rows,clients=[client.finish() for client in clients.values()])


def rank_main(rank,plan,output,init_method):
    import torch
    import torch.distributed as dist
    torch.set_num_threads(2);torch.cuda.set_device(rank);device=torch.device('cuda',rank)
    props=torch.cuda.get_device_properties(device)
    assert str(props.uuid).lower().removeprefix('gpu-')==plan['GPU_UUIDs'][rank].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(plan['GPU_GiB']*2**30/props.total_memory,rank)
    torch.use_deterministic_algorithms(True);torch.utils.deterministic.fill_uninitialized_memory=False
    flags=torch.backends.cuda.matmul
    flags.allow_tf32=flags.allow_bf16_reduced_precision_reduction=flags.allow_fp16_reduced_precision_reduction=False
    dist.init_process_group('nccl',rank=rank,world_size=6,init_method=init_method,timeout=timedelta(seconds=240))
    pairs=wire.groups(dist);report=dict(complete=False,physical_gpu=rank)
    try:
        server=None
        if rank in wire.HEADS:
            with torch.cuda.stream(torch.cuda.Stream(device=device,priority=-1)):
                report['local_native_word_gate']=word_gate(torch,device,plan)
            server=wire.Server(torch,dist,pairs[rank],rank,wire.allocation_lock());server.start()
        # CPU-only readiness; no default-stream collective can gate helper work.
        control=dist.new_group(ranks=list(range(6)),backend='gloo',timeout=timedelta(seconds=240))
        dist.barrier(group=control)
        if rank==wire.OWNER:report.update(owner_gate(torch,dist,pairs,plan,device))
        if server is not None:report['server']=server.finish()
        # Helpers reach the original NCCL operation only after owner EOF and drain.
        value=torch.tensor([float(rank)],device=device)
        dist.all_reduce(value,op=dist.ReduceOp.AVG)
        assert value.item()==2.5
        report.update(complete=True,original_world_NCCL_AVG_after_helper_drain=True,
            GPU_peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
        assert report['GPU_peak_reserved_bytes']<=plan['GPU_GiB']*2**30
    finally:
        (output/f'rank{rank}.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        dist.destroy_process_group()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();plan=validate_plan(json.loads(args.plan.read_text()))
    for path,digest in plan['source_sha256'].items():
        with Path(path).open('rb') as file:assert hashlib.file_digest(file,'sha256').hexdigest()==digest,path
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==plan['GPU_UUIDs']
    import torch.multiprocessing as mp
    args.output.mkdir(parents=True,exist_ok=False);began=time.monotonic()
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('300s two-helper canary')));signal.alarm(300)
    report=dict(complete=False,passed=False,source_sha256=plan['source_sha256'],actual_SFT_FLOPs_credited=0,
        MFU_qualified=False,training_quality_qualified=False,model_integration_admitted=False)
    try:
        rendezvous=args.output/'rendezvous'
        mp.spawn(rank_main,args=(plan,args.output,'file://'+str(rendezvous.resolve())),nprocs=6,join=True)
        ranks=[json.loads((args.output/f'rank{i}.json').read_text()) for i in range(6)]
        assert all(row['complete'] and row['original_world_NCCL_AVG_after_helper_drain'] for row in ranks)
        owner=ranks[4];assert owner['echo_whole_tensor_word_checks']==32
        for rank in (1,5):
            assert len(ranks[rank]['local_native_word_gate'])==4
            server=ranks[rank]['server'];assert server['maximum_raw_frames']==4 and len(server['frames'])==8
            assert server['private_stream_drained_before_world_collective']
        savings=[row['saving_per_global_doc_seconds']*12 for row in owner['performance']]
        report.update(complete=True,passed=True,rank_reports=ranks,
            conservative_12_global_docs_saving_seconds=savings,
            prospective_performance_shortlist_passed=min(savings)>=plan['prospective_saving_seconds_per_update'],
            performance_limit='Isolated synthetic-input attention and RPC. Helpers carry no native model work; full-pipeline contention, memory fit and quality remain unqualified. Includes all measured KV preload; recomputed statistics earn no useful FLOPs.')
    except BaseException as error:
        report['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:
        signal.alarm(0);report['seconds']=time.monotonic()-began
        (args.output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
