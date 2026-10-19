"""Bounded same-GPU pending-epilogue word and backward cost screen.

Full actual layer5/59 operands and normal/zero/outlier geometry are separate
from unprofiled balanced timing pairs. No model exports or useful FLOP credit.
"""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import time
from types import SimpleNamespace

try:
    from . import large_sft_pending_KV_epilogue as candidate
    from . import large_sft_single_KV_probe as words
    from . import large_sft_twohelper_probe as geometry
    from . import large_sft_capture_oracle_probe as capture
    from . import large_sft_global_setup_cache as setup
except ImportError:
    import large_sft_pending_KV_epilogue as candidate
    import large_sft_single_KV_probe as words
    import large_sft_twohelper_probe as geometry
    import large_sft_capture_oracle_probe as capture
    import large_sft_global_setup_cache as setup


def word_source():
    original=inspect.getsource(words.execute)
    before="head==0 and torch.equal(cpu.view(torch.int32),expected['statistics'][start,length].view(torch.int32))"
    after="torch.equal(cpu.view(torch.int32),expected['statistics'][head,start,length].view(torch.int32))"
    assert original.count(before)==1
    changed=original.replace(before,after,1)
    assert changed.replace(after,before,1)==original
    return changed


scope={**vars(words),'candidate':SimpleNamespace(ownership=words.candidate.ownership)}
exec(compile(word_source(),__file__+':four_head_word_gate','exec'),scope)
execute=scope['execute']


def backward(torch,provider,q,k,v,incoming):
    total=q.shape[2];layer=SimpleNamespace(index=41,mode='candidate')
    _,frame=provider(layer,torch,total,q.device);state=layer.statistics[1]
    for start in range(0,total,1024):
        end=min(start+1024,total)
        result=frame.forward(q[:,:,start:end].contiguous(),k[:,:,start:end].contiguous(),v[:,:,start:end].contiguous(),start)
        del result
    frame.begin_backward();torch.cuda.synchronize()
    allocated=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
    began=time.monotonic()
    for start in reversed(range(0,total,1024)):
        end=min(start+1024,total)
        result=frame.backward(q[:,:,start:end].contiguous(),incoming[:,start:end].contiguous(),start)
        del result
    torch.cuda.synchronize();seconds=time.monotonic()-began
    extra=torch.cuda.max_memory_allocated()-allocated
    geometry.close_cached(frame,state)
    return dict(backward_seconds=seconds,extra_peak_allocated_bytes=extra)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();plan=json.loads(args.plan.read_text())
    assert plan['physical_gpus']==[4,0] and plan['worker_seconds']==300 and plan['GPU_GiB']==10 and plan['host_GiB']==16
    assert plan['cases']==[[32140,'normal'],[32212,'normal'],[16384,'zero'],[16384,'outlier']]
    assert plan['minimum_backward_speedup']==1.10 and plan['minimum_GPU4_projected_saving_seconds']==1.5
    for path,digest in plan['source_sha256'].items():
        with Path(path).open('rb') as file:assert hashlib.file_digest(file,'sha256').hexdigest()==digest,path
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==plan['GPU_UUIDs']
    import torch
    from safetensors.torch import load_file
    assert not torch.cuda.is_initialized()
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);torch.utils.deterministic.fill_uninitialized_memory=False
    flags=torch.backends.cuda.matmul
    flags.allow_tf32=flags.allow_bf16_reduced_precision_reduction=flags.allow_fp16_reduced_precision_reduction=False
    args.output.mkdir(parents=True,exist_ok=False);began=time.monotonic()
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('300s pending-epilogue gate')));signal.alarm(300)
    report=dict(passed=False,complete=False,source_sha256=plan['source_sha256'],cases=[],performance=[],
        model_admitted=False,MFU_qualified=False,training_quality_qualified=False,actual_SFT_FLOPs_credited=0)
    def publish():
        report['seconds']=time.monotonic()-began
        (args.output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    try:
        with setup.binding() as cached:
            for card in plan['physical_gpus']:
                torch.cuda.set_device(card);props=torch.cuda.get_device_properties(card)
                assert str(props.uuid).lower().removeprefix('gpu-')==plan['GPU_UUIDs'][card].lower().removeprefix('gpu-')
                torch.cuda.set_per_process_memory_fraction(10*2**30/props.total_memory,card)
                device=torch.device('cuda',card)
                operands=[]
                for item in plan['actual_operands']:
                    manifest,shape,evidence,initial=capture.load_diagnostic_metadata(Path(item['diagnostic_job']).resolve(),item['layer'])
                    assert shape==(None,32212,4)
                    operands.append((item,manifest,evidence))
                cases=[('geometry',total,pattern,None) for total,pattern in plan['cases']]
                cases.extend(('actual',32212,str(item['layer']),(manifest,evidence)) for item,manifest,evidence in operands)
                for kind,total,pattern,retained in cases:
                    if kind=='geometry':q,k,v,incoming=geometry.inputs(torch,total,device,pattern,4)
                    else:
                        manifest,evidence=retained;values=[]
                        for name in ('Q','K','V','gO'):
                            meta=manifest['tensors'][name];cpu=load_file(meta['path'])[name]
                            values.append(capture.rebuild(torch,cpu,meta,device));del cpu
                        q,k,v,incoming=values;del values
                    reference,control=execute(torch,candidate.parent.provider,q,k,v,incoming)
                    _,proof=execute(torch,candidate.provider,q,k,v,incoming,reference)
                    report['cases'].append(dict(physical_gpu=card,kind=kind,total=total,pattern=pattern,native=control,candidate=proof,
                        represented_forward_gradients_statistics_words_exact=True))
                    del reference,q,k,v,incoming;publish()
                for total in (32140,32212):
                    q,k,v,incoming=geometry.inputs(torch,total,device,'normal',4)
                    # An unreported complete pair warms both epilogues before timing.
                    for provider in (candidate.parent.provider,candidate.provider):backward(torch,provider,q,k,v,incoming)
                    for repeat in range(2):
                        order=(('native',candidate.parent.provider),('candidate',candidate.provider))
                        if repeat:order=tuple(reversed(order))
                        timing={name:backward(torch,provider,q,k,v,incoming) for name,provider in order}
                        n=timing['native']['backward_seconds'];c=timing['candidate']['backward_seconds']
                        report['performance'].append(dict(physical_gpu=card,total=total,repeat=repeat,**timing,speedup=n/c,
                            projected_12_global_docs_saving_seconds=(n-c)*12))
                        publish()
                    del q,k,v,incoming
                torch.cuda.synchronize();torch.cuda.empty_cache()
                assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=16*2**30
        report.update(passed=True,complete=True,setup_cache=cached,
            prospective_cost_gate_passed=all(row['speedup']>=1.10 for row in report['performance']) and
                min(row['projected_12_global_docs_saving_seconds'] for row in report['performance'] if row['physical_gpu']==4)>=1.5,
            scope='Same-GPU complete BF16 outputs/FP32 statistics match current native high-only frame on retained operands and synthetic edge cases. No transport, actual model contention, memory cap or training-quality claim.')
    except BaseException as error:report['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:signal.alarm(0);publish()


if __name__=='__main__':main()
