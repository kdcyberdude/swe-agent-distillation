"""GPU3 cost gate using the grouped native owner and actual model reply banks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import time
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_gpu3_helper_probe as parent
    from . import large_sft_owner_suffix3_frame as owner
    from . import large_sft_gpu3_model_client as client
except ImportError:
    import large_sft_gpu3_helper_probe as parent
    import large_sft_owner_suffix3_frame as owner
    import large_sft_gpu3_model_client as client

wire=SimpleNamespace(**{**vars(parent.wire),'Client':client.Client})
validate_plan=parent.validate_plan


def words(value):
    import torch
    return hashlib.sha256(value.detach().cpu().contiguous().view(torch.int16).numpy().tobytes()).hexdigest()


def reference(torch,device,plan):
    total=32212;q,k,v,incoming=parent.native.inputs(torch,total,device,'normal',1)
    frame,state=parent.native.cached_forward(torch,q,k,v,41);frame.begin_backward();blocks={}
    for start in reversed(range(0,total,1024)):
        end=min(start+1024,total);values=frame.backward(q[:,:,start:end].contiguous(),incoming[:,start:end].contiguous(),start)
        for name,value in zip(('dq','dk','dv'),values):
            cpu=value.cpu();assert bool(torch.isfinite(cpu).all());blocks[f'{start}:{name}']=words(cpu)
        del values,value,cpu
    parent.native.close_cached(frame,state)
    inputs={name:words(value) for name,value in zip(('q','k','v','incoming'),(q,k,v,incoming))}
    Path(plan['_reference']).write_text(json.dumps(dict(inputs=inputs,blocks=blocks),indent=2)+'\n')
    return [dict(total=total,pattern='normal',fresh_native_reference_word_hashes=len(blocks),
        unchanged_helper_numerical_proof=plan['prior_SM89_numerical_readout'])]


def grouped_forward(torch,q,k,v,index):
    layer=SimpleNamespace(index=index,mode='candidate')
    frame,state=owner.provider(layer,torch,q.shape[2],q.device)
    for start in range(0,q.shape[2],1024):
        end=min(start+1024,q.shape[2]);result=frame.forward(q[:,:,start:end].contiguous(),k[:,:,start:end].contiguous(),v[:,:,start:end].contiguous(),start);del result
    return frame,state


def owner_function():
    before='''                    locals=[]
                    for head in (2,3):
                        first,last=head*8,(head+1)*8
                        current,state=cached_forward(torch,q[:,first:last],k[:,head:head+1],v[:,head:head+1],41)
                        current.begin_backward();locals.append((head,current,state))'''
    after='''                    current,state=grouped_forward(torch,q,k,v,41)
                    current.begin_backward()'''
    before2='''                        for head,current,_ in locals:
                            first,last=head*8,(head+1)*8
                            outputs=current.backward(q[:,first:last,start:end].contiguous(),incoming[:,start:end,first:last].contiguous(),start)
                            dq[:,first:last].copy_(outputs[0]);dk[:,head:head+1].copy_(outputs[1]);dv[:,head:head+1].copy_(outputs[2]);del outputs'''
    after2='''                        outputs=current.backward(q[:,:,start:end].contiguous(),incoming[:,start:end].contiguous(),start)
                        dq[:,8:].copy_(outputs[0]);dk[:,1:].copy_(outputs[1]);dv[:,1:].copy_(outputs[2]);del outputs'''
    before3='''                    for _,current,state in locals:close_cached(current,state)
                    del current,state,locals'''
    after3='''                    close_cached(current,state)
                    del current,state'''
    # Rebuild the already reviewed whole-document/echo changes from their
    # source seams, then change only the actual owner operation boundaries.
    original=parent.native.owner_gate
    changes=[
        ("    for doc,index in ((0,41),(0,47),(1,41),(1,47)):\n        for start in range(0,total,1024):\n            end=min(start+1024,total)",
         "    for doc,index in ((0,41),(0,47),(1,41),(1,47)):\n        for start,end in ((0,total),):"),
        ("                    for start in range(0,total,1024):\n                        end=min(start+1024,total);requests=[]",
         "                    for start,end in ((0,total),):\n                        requests=[]"),
        (before,after),(before2,after2),(before3,after3),
        ("    total=32212;q,k,v,incoming=inputs(torch,total,device,'normal',1)",
         "    total=32212;q,k,v,incoming=inputs(torch,total,device,'normal',1)\n    expected=json.loads(Path(plan['_reference']).read_text())\n    assert {name:words(value) for name,value in zip(('q','k','v','incoming'),(q,k,v,incoming))}==expected['inputs']\n    wire_gradient_checks=0"),
        ('                    for value in outputs:assert bool(torch.isfinite(value).all())',
         "                    for name,value in zip(('dq','dk','dv'),outputs):\n                        assert words(value)==expected['blocks'][f'{start}:{name}'];wire_gradient_checks+=1"),
        ('return dict(echo_whole_tensor_word_checks=echo_checks,performance=rows,',
         'return dict(echo_whole_tensor_word_checks=echo_checks,wire_gradient_word_hash_checks=wire_gradient_checks,performance=rows,')]
    return parent.wire.method(original,changes,wire=wire,grouped_forward=grouped_forward,Path=Path,json=json,words=words)


owner_gate=owner_function()
_rank=FunctionType(parent.native.rank_main.__code__,{**parent.native.rank_main.__globals__,'__name__':__name__,
    'wire':wire,'owner_gate':owner_gate,'word_gate':reference},'_rank')


def rank_main(rank,plan,output,init_method):
    runtime={**plan,'_reference':str(output/'SM89_native_word_reference.json')}
    with parent.setup.binding() as proof:_rank(rank,runtime,output,init_method)
    path=output/f'rank{rank}.json';report=json.loads(path.read_text());report['existing_model_setup_cache']=proof
    path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();plan=validate_plan(json.loads(args.plan.read_text()))
    for path,digest in plan['source_sha256'].items():
        with Path(path).open('rb') as file:assert hashlib.file_digest(file,'sha256').hexdigest()==digest,path
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==plan['GPU_UUIDs']
    import torch.multiprocessing as mp
    args.output.mkdir(parents=True,exist_ok=False);began=time.monotonic()
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('300s grouped GPU3 helper canary')));signal.alarm(300)
    report=dict(complete=False,passed=False,source_sha256=plan['source_sha256'],actual_SFT_FLOPs_credited=0,
        MFU_qualified=False,training_quality_qualified=False,model_integration_admitted=False,scope=__doc__)
    try:
        mp.spawn(rank_main,args=(plan,args.output,'file://'+str((args.output/'rendezvous').resolve())),nprocs=6,join=True)
        ranks=[json.loads((args.output/f'rank{i}.json').read_text()) for i in range(6)]
        assert all(row['complete'] and row['original_world_NCCL_AVG_after_helper_drain'] and row['existing_model_setup_cache']['closed'] for row in ranks)
        helper=ranks[3];owner=ranks[4];assert owner['wire_gradient_word_hash_checks']==384 and owner['echo_whole_tensor_word_checks']==16
        server=helper['server'];assert server['maximum_raw_frames']==4 and len(server['frames'])==8
        assert server['preload_packets']==8 and server['backward_packets']==256 and server['echoes']==4
        assert server['private_stream_drained_before_world_collective'] and server['progress_worker_closed']
        assert owner['clients'][0]['fixed_reply_banks_released'] and owner['clients'][0]['reply_bank_main_stream_preserved']
        savings=[row['saving_per_global_doc_seconds']*12 for row in owner['performance']]
        report.update(complete=True,passed=True,rank_reports=ranks,reused_SM89_numerical_proof=plan['prior_SM89_numerical_readout'],
            wire_gradient_word_hash_checks=384,packet_word_echo_scopes=16,native_reference_word_hash_scopes=96,
            conservative_12_global_docs_saving_seconds=savings,prospective_performance_shortlist_passed=min(savings)>=2.3,
            performance_scope='Actualgroupedowner3andmodelreplybanks; helperscarrynonativestagework. NoSFTwork/MFU, modelVRAM/contention/qualitystillunqualified.')
    except BaseException as error:report['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:
        signal.alarm(0);report['seconds']=time.monotonic()-began
        (args.output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
