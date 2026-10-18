"""Bounded byte-exact field reads from nonconsumed encoded MLP records.

Both GPU architectures, natural tail/full packet geometry, all BF16 words and
no/half/all escaped codec blocks. This tests integer addressing and cross-stream
dependencies, not a live model cache, gradient, speedup or memory-fit claim.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import time

try:
    from . import large_sft_lossless_slice as sliced
except ImportError:
    import large_sft_lossless_slice as sliced


def validate_plan(plan):
    assert plan['physical_gpus']==[0,3] and len(plan['GPU_UUIDs'])==6
    assert plan['tokens']==[397,1024] and plan['patterns']==['no_escape','half_escape','all_escape']
    assert plan['worker_seconds']==180 and plan['updates']==0 and plan['host_GiB']==8 and plan['GPU_GiB']==2
    return plan


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();plan=validate_plan(json.loads(args.plan.read_text()))
    for name,digest in plan['source_sha256'].items():
        with Path(name).open('rb') as file:assert hashlib.file_digest(file,'sha256').hexdigest()==digest,name
    proof=json.loads(Path(plan['root_replay_readout']).read_text());assert proof['all1080_operation_proxy_output_word_checks_exact'] and not proof['model_integration_admitted']
    import torch
    assert not torch.cuda.is_initialized() and os.environ['CUDA_VISIBLE_DEVICES'].split(',')==plan['GPU_UUIDs']
    torch.use_deterministic_algorithms(True);torch.utils.deterministic.fill_uninitialized_memory=False
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('180s read-only lossless fields')));signal.alarm(180)
    began=time.monotonic();args.output.mkdir(parents=True,exist_ok=False)
    report=dict(complete=False,passed=False,source_sha256=plan['source_sha256'],scope=__doc__,records=[],
        actual_SFT_FLOPs_credited=0,cache_implemented=False,model_integration_admitted=False)
    def publish():
        report['seconds']=time.monotonic()-began
        (args.output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    try:
        for card in plan['physical_gpus']:
            torch.cuda.set_device(card);props=torch.cuda.get_device_properties(card)
            assert str(props.uuid).lower().removeprefix('gpu-')==plan['GPU_UUIDs'][card].lower().removeprefix('gpu-')
            torch.cuda.set_per_process_memory_fraction(2*2**30/props.total_memory,card)
            reader=torch.cuda.Stream(device=card)
            for tokens in plan['tokens']:
                n=tokens*48384
                for pattern in plan['patterns']:
                    index=torch.arange(n,device=card,dtype=torch.int32)
                    exponent=index%256
                    if pattern=='no_escape':exponent.fill_(127)
                    elif pattern=='half_escape':exponent=torch.where((index//128)%2==0,127,exponent)
                    source=((exponent<<7)|((index//256)%128)|(((index//32768)%2)<<15)).to(torch.int16).view(torch.bfloat16)
                    del index,exponent
                    packed,metadata=sliced.codec.encode(torch,source)
                    expected_escapes={'no_escape':0,'half_escape':n//256,'all_escape':n//128}[pattern]
                    assert metadata['escaped_blocks']==expected_escapes
                    whole=sliced.codec.decode(torch,packed,metadata)
                    assert torch.equal(whole.view(torch.int16),source.view(torch.int16));del whole
                    immutable=packed.clone();version=packed._version
                    ready=torch.cuda.Event();ready.record();rows=[];offset=0
                    for name,width in (('gate',21504),('up',21504),('down',5376)):
                        count=tokens*width
                        with torch.cuda.stream(reader):
                            reader.wait_event(ready);packed.record_stream(reader)
                            actual=sliced.decode(torch,packed,metadata,offset,count)
                            copied=torch.cuda.Event();copied.record(reader)
                        torch.cuda.current_stream().wait_event(copied)
                        assert torch.equal(actual.view(torch.int16),source[offset:offset+count].view(torch.int16))
                        assert packed._version==version and torch.equal(packed,immutable)
                        rows.append(dict(field=name,offset=offset,values=count,all_words_exact=True,
                            encoded_bytes_unchanged=True,distinct_reader_stream=True,producer_and_consumer_events_joined=True))
                        offset+=count;del actual
                    assert offset==n
                    report['records'].append(dict(physical_gpu=card,tokens=tokens,pattern=pattern,metadata=metadata,
                        packed_bytes=packed.numel(),fields=rows,encoded_record_not_consumed=True))
                    publish();del source,packed,metadata,immutable
                    torch.cuda.synchronize(card);torch.cuda.empty_cache()
            report.setdefault('GPU_peak_reserved_bytes',{})[str(card)]=torch.cuda.max_memory_reserved(card)
            assert torch.cuda.max_memory_reserved(card)<=2*2**30
        assert len(report['records'])==12
        report.update(complete=True,passed=True,all36_field_output_word_checks_exact=True)
    except BaseException as error:
        report['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:
        signal.alarm(0);publish()


if __name__=='__main__':main()
