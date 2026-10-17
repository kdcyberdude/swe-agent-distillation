"""Actual GPU4/GPU0 KV service proof and bounded warm operation timings.

One genuine32212-token capture plus prefix views at the other natural lengths;
these are attention operands, not six new model trajectories or an MFU run.
"""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import resource
import signal
import time
from types import SimpleNamespace

try:
    from . import large_sft_partitioned_global_probe as previous
    from . import large_sft_KV_peer_service as peer
except ImportError:
    import large_sft_partitioned_global_probe as previous
    import large_sft_KV_peer_service as peer

capture=previous.capture
LENGTHS=[32140,32101,32212,32142,32078,32157]


def validate_plan(plan):
    if (plan['mode']!='peer_operation_only' or plan['updates']!=0 or plan['physical_pair']!=[4,0]
        or plan['lengths']!=LENGTHS or plan['worker_seconds']!=480 or plan['GPU_cap_bytes']!=12*2**30
        or plan['host_cap_bytes']!=24*2**30 or plan['original_FP64_policy']!=capture.PREDECLARED_POLICY
        or plan['additional_FP64_KV_groups']!=[3] or plan['warm_timing_repeats']!=2):
        raise ValueError('Bounded actual4/0 operation proof with original FP64 gates required')
    for path,digest in plan['source_sha256'].items():
        if previous.sha(path)!=digest:raise ValueError('Pinned source changed: '+path)
    record=plan['same_card_admission']
    if previous.sha(record['path'])!=record['sha256'] or not json.loads(Path(record['path']).read_text())['same_card_partition_admitted']:
        raise ValueError('Closed same-card partition admission required')
    return plan


def run(plan,output):
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[UUIDS[i] for i in range(6)]
    assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    rank=int(os.environ['LOCAL_RANK']);assert rank in (0,1) and int(os.environ['WORLD_SIZE'])==2
    physical=plan['physical_pair'][rank];nonce=plan['nonce']
    output.mkdir(parents=True,exist_ok=True)
    report=dict(schema='large_sft_KV_peer_operation_v1',rank=rank,physical_gpu=physical,passed=False,
        source_sha256=plan['source_sha256'],cases=[],scope=__doc__,training_quality_qualified=False,MFU_qualified=False)
    began=time.monotonic();complete=False
    def publish():
        (output/f'rank{rank}.result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('480second peer proof')))
    signal.alarm(plan['worker_seconds']);publish()
    try:
        import torch
        import torch.distributed as dist
        from safetensors.torch import load_file,save_file
        torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.cuda.set_device(physical)
        device=torch.device('cuda',physical)
        props=torch.cuda.get_device_properties(physical)
        assert str(props.uuid).lower().removeprefix('gpu-')==UUIDS[physical].lower().removeprefix('gpu-')
        torch.cuda.set_per_process_memory_fraction(plan['GPU_cap_bytes']/props.total_memory,physical)
        torch.use_deterministic_algorithms(True,warn_only=False)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
        dist.init_process_group('nccl',timeout=timedelta(seconds=120),device_id=device)
        if rank==1:
            report['service_records']=peer.serve(torch,dist,nonce,device,LENGTHS)
        else:
            manifest,geometry,evidence,initial=capture.load_diagnostic_metadata(Path(plan['diagnostic_job']).resolve(),59)
            assert geometry==(None,32212,4)
            report.update(capture_manifest=manifest,evidence_sha256=evidence,
                original_initial_adapter_sha256=initial['initial_adapter_sha256'],original_FP64_policy=plan['original_FP64_policy'])
            operands=[]
            for name in ('Q','K','V','gO'):
                meta=manifest['tensors'][name];cpu=load_file(meta['path'])[name]
                operands.append(capture.rebuild(torch,cpu,meta,device));del cpu
            original_q,original_k,original_v,original_go=operands;del operands
            service=peer.Source(torch,dist,nonce,device);provider=peer.provider(service)
            next_case=0
            def execute(total,label,expected=None,verify=True,zero=False):
                nonlocal next_case
                layer=SimpleNamespace(index=59,mode='forward')
                is_peer=label=='peer'
                _,frame=(provider if is_peer else peer.partition.parent.provider)(layer,torch,total,device)
                q,k,v=original_q[:,:,:total],original_k[:,:,:total],original_v[:,:,:total]
                go=torch.zeros_like(original_go[:,:total]) if zero else original_go[:,:total]
                blocks=[(start,min(start+1024,total)) for start in range(0,total,1024)]
                values=None
                if verify and not zero:
                    values=dict(Y=torch.empty((1,total,32,512),dtype=torch.bfloat16),
                        gQ=torch.empty((1,32,total,512),dtype=torch.bfloat16),
                        gK=torch.empty((1,4,total,512),dtype=torch.bfloat16),gV=torch.empty((1,4,total,512),dtype=torch.bfloat16))
                checks=[];different_moved=0
                def check(name,value,start,end):
                    nonlocal different_moved
                    actual=value.detach().cpu().contiguous()
                    if not bool(torch.isfinite(actual).all()):
                        path=output/f'first_nonfinite_{total}_{name}_{start}.safetensors'
                        save_file(dict(actual=actual),str(path))
                        report['first_divergence']=dict(path=str(path),sha256=previous.sha(path))
                        publish();raise ValueError('Nonfinite peer output '+name)
                    index=(slice(None),slice(start,end)) if name=='Y' else (slice(None),slice(None),slice(start,end))
                    if values is not None:values[name][index].copy_(actual)
                    equal=True
                    if zero and name!='Y':equal=not bool(actual.count_nonzero())
                    elif expected is not None:
                        reference=expected[name][index].contiguous()
                        a,b=(actual,reference) if name=='Y' else (actual[:,8:] if name=='gQ' else actual[:,1:],reference[:,8:] if name=='gQ' else reference[:,1:])
                        equal=torch.equal(a.view(torch.int16),b.view(torch.int16))
                        if name!='Y':
                            moved=8 if name=='gQ' else 1
                            different_moved+=int((actual[:,:moved].view(torch.int16)!=reference[:,:moved].view(torch.int16)).count_nonzero())
                        if not equal:
                            path=output/f'first_local_difference_{total}_{name}_{start}.safetensors'
                            save_file(dict(actual=actual,expected=reference),str(path))
                            report['first_divergence']=dict(path=str(path),sha256=previous.sha(path))
                    checks.append(dict(name=name,start=start,end=end,finite=True,unmoved_or_forward_bytes_equal=equal,zero=zero and name!='Y'))
                    report['active_operation']=dict(label=label,total=total,name=name,start=start,end=end)
                    publish()
                    assert equal,(total,name,start,'Unmoved native bytes or zero semantics differ')
                for start,end in blocks:
                    y=frame.forward(q[:,:,start:end],k[:,:,start:end],v[:,:,start:end],start)
                    if verify:check('Y',y,start,end)
                    del y
                layer.mode='replay';torch.cuda.synchronize();started=time.monotonic()
                frame.begin_backward()
                if is_peer:
                    service.begin(frame,next_case,59,verify,zero);next_case+=1
                for start,end in reversed(blocks):
                    gradients=frame.backward(q[:,:,start:end],go[:,start:end],start)
                    if verify:
                        for name,value in zip(('gQ','gK','gV'),gradients):check(name,value,start,end)
                        del value
                    del gradients
                torch.cuda.synchronize();seconds=time.monotonic()-started
                frame.forward_cursor.finish();frame.backward_cursor.finish();assert frame.context is None
                layer.statistics[1].finish()
                if is_peer:service.complete()
                return values,dict(label=label,total=total,verify=verify,zero=zero,backward_seconds=seconds,
                    checks=checks,moved_gradient_BF16_differences=different_moved,
                    timing_scope='Prefix transfer/pending allocation/all32backward packets/merge/synchronization included. Numerical proof also includes CPUcopy/digest/check overhead; warm timings disable these checks.')
            for total in LENGTHS:
                native,native_record=execute(total,'native')
                actual,peer_record=execute(total,'peer',native)
                row=dict(total=total,genuine_full_capture=total==32212,capture_prefix_view=total!=32212,
                    native=native_record,peer=peer_record,FP64={})
                for label,values in [('native',native),('peer',actual)]:
                    path=output/f'{label}_{total}_represented_outputs.safetensors';save_file(values,str(path))
                    row.setdefault('retained_outputs',{})[label]=dict(path=str(path),sha256=previous.sha(path))
                report['cases'].append(row);publish()
                for head in (0,3):
                    selection=dict(positions=capture.positions(total),query_heads=list(range(head*8,(head+1)*8)),kv_heads=[head])
                    reference=capture.capture_reference(torch,original_q[:,:,:total],original_k[:,:,:total],original_v[:,:,:total],original_go[:,:total],selection,None)
                    for label,values in [('native',native),('peer',actual)]:
                        metrics={name:capture.operation_errors(torch,capture.numeric.select_samples(value,name,selection).to(device),reference[name],name) for name,value in values.items()}
                        row['FP64'].setdefault(str(head),{})[label]=metrics
                        publish()
                        assert all(m['passed'] and not m['significant_outlier_count'] and not m['exact_zero_row_leakage_count'] for m in metrics.values()),(total,head,label,'Fixed FP64/outlier gate')
                    del reference,metrics
                publish();del native,actual,values
            _,zero_record=execute(32212,'peer',zero=True)
            report['zero_incoming']=zero_record;report['warm_timings']=[]
            for repetition in range(2):
                _,native_record=execute(32212,'native',verify=False)
                _,peer_record=execute(32212,'peer',verify=False)
                report['warm_timings'].append(dict(repetition=repetition,native=native_record,peer=peer_record,
                    speedup=native_record['backward_seconds']/peer_record['backward_seconds']))
            service.stop();report['service_records']=service.records
        dist.barrier();torch.cuda.synchronize()
        report.update(passed=True,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),
            peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        assert report['peak_GPU_reserved_bytes']<=plan['GPU_cap_bytes'] and report['peak_host_RSS_bytes']<=plan['host_cap_bytes']
        gathered=[None,None];dist.all_gather_object(gathered,report)
        assert gathered[0]['service_records']==gathered[1]['service_records']
        assert len(report['service_records'])==9 and sum(x['calls'] for x in report['service_records'])==288
        report['all_wire_payload_digests_and_protocol_cursors_match']=True
        if rank==0:
            (output/'result.json').write_text(json.dumps(dict(schema='large_sft_KV_peer_pair_v1',passed=True,
                ranks=gathered,scope=__doc__,MFU_qualified=False,training_quality_qualified=False),indent=2,allow_nan=False)+'\n')
        publish();complete=True
    except BaseException as error:
        report.update(passed=False,error=dict(type=type(error).__name__,message=str(error)))
        publish();raise
    finally:
        report.update(wall_seconds=time.monotonic()-began,peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        publish();signal.alarm(0)
        if complete:dist.destroy_process_group()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(validate_plan(json.loads(args.plan.read_text())),args.output)


if __name__=='__main__':main()
