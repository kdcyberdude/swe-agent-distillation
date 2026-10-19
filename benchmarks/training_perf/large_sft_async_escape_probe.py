"""Bounded GPU4 word/field/overflow and codec-cost screen; no SFT credit."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

try:
    from . import large_sft_async_escape_codec as codec
    from . import large_sft_lossless_slice as sliced
except ImportError:
    import large_sft_async_escape_codec as codec
    import large_sft_lossless_slice as sliced


def validate_plan(plan):
    assert plan['physical_gpu']==4 and len(plan['GPU_UUIDs'])==6
    assert plan['tokens']==[334,357,396,413,1024] and plan['escape_capacity_divisor']==4
    assert plan['worker_seconds']==180 and plan['host_GiB']==8 and plan['GPU_GiB']==2 and plan['updates']==0
    return plan


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--overflow-check',action='store_true');args=parser.parse_args()
    plan=validate_plan(json.loads(args.plan.read_text()))
    for name,digest in plan['source_sha256'].items():
        with Path(name).open('rb') as file:assert hashlib.file_digest(file,'sha256').hexdigest()==digest,name
    import torch
    assert not torch.cuda.is_initialized() and os.environ['CUDA_VISIBLE_DEVICES'].split(',')==plan['GPU_UUIDs']
    torch.cuda.set_device(4);props=torch.cuda.get_device_properties(4)
    assert str(props.uuid).lower().removeprefix('gpu-')==plan['GPU_UUIDs'][4].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(plan['GPU_GiB']*2**30/props.total_memory,4)
    torch.use_deterministic_algorithms(True);torch.utils.deterministic.fill_uninitialized_memory=False
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('180s codec bound')));signal.alarm(180)
    args.output.mkdir(parents=True,exist_ok=False);began=time.monotonic()
    report=dict(complete=False,passed=False,scope=__doc__,records=[],source_sha256=plan['source_sha256'],
        physical_gpu=4,actual_SFT_FLOPs_credited=0,MFU_qualified=False,model_integration_admitted=False)
    def publish():
        report['seconds']=time.monotonic()-began
        (args.output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    try:
        if args.overflow_check:
            index=torch.arange(65536,device=4,dtype=torch.int32)
            value=(((index%256)<<7)|(index%128)).to(torch.int16).view(torch.bfloat16)
            try:
                codec.encode(torch,value);torch.cuda.synchronize(4)
            except RuntimeError as error:
                assert 'device-side assert' in str(error)
                report.update(complete=True,passed=True,over_capacity_rejected=True,error=str(error));return
            raise AssertionError('Overflow silently accepted')
        reader=torch.cuda.Stream(device=4)
        for tokens in plan['tokens']:
            n=tokens*48384
            for pattern in ('all_words_no_escape','one_percent_escape','capacity_escape'):
                index=torch.arange(n,device=4,dtype=torch.int32);blocks=index//128
                exponent=(index//128)%256
                if pattern!='all_words_no_escape':
                    escaped=blocks%(100 if pattern=='one_percent_escape' else 4)==0
                    exponent=torch.where(escaped,index%256,exponent)
                value=((exponent<<7)|(index%128)|(((index//32768)%2)<<15)).to(torch.int16).view(torch.bfloat16)
                del index,blocks,exponent
                native,native_meta=codec.parent.encode(torch,value)
                packed,metadata=codec.encode(torch,value)
                assert native_meta['escaped_blocks']<=metadata['escape_capacity_blocks']
                whole=codec.decode(torch,packed,metadata)
                assert torch.equal(whole.view(torch.int16),value.view(torch.int16));del whole
                event=torch.cuda.Event();event.record();offset=0
                for name,width in (('gate',21504),('up',21504),('down',5376)):
                    count=tokens*width
                    with torch.cuda.stream(reader):
                        reader.wait_event(event);packed.record_stream(reader)
                        actual=codec.decode_slice(torch,packed,metadata,offset,count)
                        done=torch.cuda.Event();done.record(reader)
                    torch.cuda.current_stream().wait_event(done)
                    assert torch.equal(actual.view(torch.int16),value[offset:offset+count].view(torch.int16))
                    offset+=count;del actual
                assert offset==n
                report['records'].append(dict(tokens=tokens,pattern=pattern,values=n,all_words_and_three_fields_exact=True,
                    escaped_blocks=native_meta['escaped_blocks'],escape_capacity_blocks=metadata['escape_capacity_blocks'],
                    native_packed_bytes=native.numel(),candidate_packed_bytes=packed.numel(),distinct_reader_stream_joined=True))
                del native,packed
                if tokens==1024 and pattern=='one_percent_escape':benchmark=value
                else:del value
        timings={}
        for name,backend in (('native',codec.parent.encode),('candidate',codec.encode)):
            for _ in range(3):packed,_=backend(torch,benchmark);del packed
            torch.cuda.synchronize(4);rows=[]
            for _ in range(5):
                start,end=(torch.cuda.Event(enable_timing=True) for _ in range(2));start.record();host=time.perf_counter()
                for _ in range(16):packed,_=backend(torch,benchmark);del packed
                host=time.perf_counter()-host;end.record();end.synchronize()
                rows.append(dict(CUDA_seconds=start.elapsed_time(end)/1000,host_submit_seconds=host,encodes=16))
            timings[name]=rows
        native=statistics.median(r['CUDA_seconds'] for r in timings['native'])
        candidate=statistics.median(r['CUDA_seconds'] for r in timings['candidate'])
        torch.cuda.synchronize(4);del benchmark;torch.cuda.empty_cache()
        overflow=args.output/'overflow'
        child=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--plan',str(args.plan),'--output',str(overflow),'--overflow-check'],timeout=70,check=False)
        assert child.returncode==0
        rejection=json.loads((overflow/'result.json').read_text());assert rejection['passed'] and rejection['over_capacity_rejected']
        assert len(report['records'])==15 and torch.cuda.max_memory_reserved(4)<=plan['GPU_GiB']*2**30
        report.update(complete=True,passed=True,all60_whole_and_field_checks_exact=True,isolated_GPU_overflow_rejected=True,
            timings=timings,codec_CUDA_speedup=native/candidate,nominal_960_encode_saving_seconds=(native-candidate)*960/16,
            GPU_peak_reserved_bytes=torch.cuda.max_memory_reserved(4),shortlist_threshold=1.10,
            qualified_for_model_review=native/candidate>=1.10,
            performance_scope='Synthetic encode-only produce/discard, excludes decoder/model/PCIe/async allocator lag. Host-submission and CUDA spans are separate; repeated geometry earns no useful SFT work.')
    except BaseException as error:
        report['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:
        signal.alarm(0);publish()


if __name__=='__main__':main()
