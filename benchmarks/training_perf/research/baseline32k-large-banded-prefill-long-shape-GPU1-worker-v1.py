"""Default-off exact long D256 attention-core allocation screen; no model or backward."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import time
import traceback

LIMIT_SECONDS=120
MAX_GPU_BYTES=19*2**30
MAX_OUTPUT_BYTES=32*2**20
UUID='GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67'
CANDIDATE_SHA='6c3a49540cd6faba90ad0bf61a9c885f17d91a1520591506984142807ee33ba4'
NATIVE_SHA='43666b3dfdab4f0c12b0c2ac2054c3f61cc39f89112f363635eace4941c30beb'
CANDIDATE=Path('/input/streamed.py')
NATIVE=Path('/env/venv/lib/python3.12/site-packages/unsloth_zoo/temporary_patches/gemma4_banded_attention.py')
B,S,H,HK,D,W=2,31488,32,16,256,1024
TOLERANCES=dict(relative_L2=.01,max_error_over_reference_RMS=.25)
CHUNK_ROWS=128


def load_pinned(path,digest):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest,str(path)
    spec=importlib.util.spec_from_file_location(path.stem.replace('-','_'),path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def agreement_ok(row):
    return (row.get('finite') is True and math.isfinite(row.get('relative_L2',float('inf')))
        and row['relative_L2']<=TOLERANCES['relative_L2']
        and row['max_error_over_reference_RMS']<=TOLERANCES['max_error_over_reference_RMS'])


def qualify_result(result):
    routes=result.get('routes',{})
    return (result.get('closed') is True and 'error' not in result and result.get('early_stop') is None
        and result.get('common_baseline_verified') is True and result.get('no_grad') is True
        and result.get('shape')==[B,S,H,D]
        and all(len(routes.get(name,[]))==3 and all(agreement_ok(x['agreement']) and
            x['peak_allocated_bytes']<=MAX_GPU_BYTES for x in routes[name]) for name in ('native','candidate'))
        and result.get('setup_peak_allocated_bytes',MAX_GPU_BYTES+1)<=MAX_GPU_BYTES)


def run(args):
    import torch
    began=time.monotonic();args.output.mkdir(parents=True,exist_ok=False)
    report=dict(schema='baseline32k_large_banded_prefill_long_shape_v1',closed=False,passed=False,
        shape=[B,S,H,D],key_shape=[B,HK,S,D],window=W,scale=1.,dropout=0.,group=2,no_grad=True,
        routes=dict(native=[],candidate=[]),tolerances=TOLERANCES,early_stop=None,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        candidate_source_sha256=CANDIDATE_SHA,native_source_sha256=NATIVE_SHA,
        scope='Exact attention-core forward allocation and native-control agreement; no backward/model-fit/FP32-oracle/training/MFU qualification',
        timing_scope='Three warmed calls per route, provisional concurrent diagnostic; setup/comparison excluded',
        verification_transfers='Only bounded scalar reduction results; no full tensor CPU copy',
        full_model_fit=None,backward=None,MFU=None,bandwidth=None,board_energy=None)
    def publish():
        raw=json.dumps(report,indent=2,allow_nan=False)+'\n';assert len(raw.encode())<MAX_OUTPUT_BYTES
        temporary=args.output/'result.tmp'
        with temporary.open('w') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
        os.replace(temporary,args.output/'result.json')
    def deadline():assert time.monotonic()-began<LIMIT_SECONDS,'Bounded120s attention-core deadline'
    def comparison(output,reference):
        # SAME native BF16 control; GPU FP32 reductions on <=128 query rows.
        # This is agreement, not a new higher-precision numerical reference.
        assert output.shape==reference.shape==(B,S,H,D) and output.dtype==reference.dtype==torch.bfloat16
        squares=[];reference_squares=[];maximum=0.;finite=True;count=0
        for batch in range(B):
            for start in range(0,S,CHUNK_ROWS):
                deadline();end=min(S,start+CHUNK_ROWS)
                a=output[batch,start:end].float();r=reference[batch,start:end].float();delta=a-r
                finite=finite and bool(torch.isfinite(a).all().item()) and bool(torch.isfinite(r).all().item())
                if not finite:
                    return dict(finite=False,relative_L2=None,max_abs_error=None,reference_RMS=None,
                        max_error_over_reference_RMS=None,elements=B*S*H*D,chunk_query_rows=CHUNK_ROWS,
                        reference='SAME retained native BF16 control')
                squares.append(float(delta.square().sum().item()));reference_squares.append(float(r.square().sum().item()))
                maximum=max(maximum,float(delta.abs().amax().item()));count+=a.numel()
        ss=math.fsum(squares);rs=math.fsum(reference_squares);rms=math.sqrt(rs/count)
        return dict(finite=finite,relative_L2=math.sqrt(ss)/max(math.sqrt(rs),1e-30),
            max_abs_error=maximum,reference_RMS=rms,max_error_over_reference_RMS=maximum/max(rms,1e-30),
            elements=count,chunk_query_rows=CHUNK_ROWS,reference='SAME retained native BF16 control')
    try:
        assert args.expected_uuid==UUID and args.expected_sm=='12.0' and os.environ['CUDA_VISIBLE_DEVICES']==UUID
        assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(12,0)
        prop=torch.cuda.get_device_properties(0)
        assert str(prop.uuid).removeprefix('GPU-').lower()==UUID.removeprefix('GPU-').lower()
        assert torch.version.git_version=='cf30153c4c131c8164ee7798e5022d810682e2cb'
        assert len(os.sched_getaffinity(0))==2
        assert torch.cuda.mem_get_info()[0]>MAX_GPU_BYTES+256*2**20,'19GiB allocated headroom'
        torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        native=load_pinned(NATIVE,NATIVE_SHA);candidate=load_pinned(CANDIDATE,CANDIDATE_SHA).create_candidate(torch)
        report.update(device=prop.name,SM=[12,0],UUID=UUID,torch_version=torch.__version__,
            backend_policy={k:getattr(torch.backends.cuda,k)() for k in ['flash_sdp_enabled','mem_efficient_sdp_enabled','math_sdp_enabled','cudnn_sdp_enabled']},
            no_padding_contract='Core only: original plain causal band, no externally masked/padded source rows; last block native padding discarded by causal+output slicing',
            fair_baseline='Same Q/K/V, retained native control output and initialized private native mask cache live for every route; current measured output is deleted before next baseline',
            fixture_seed=20261013,plain_band_gate_basis='Previously qualified unchanged native predicate on positive/negative short masks; no long square mask or forced router verdict')
        report['stage']='GPU_fixture_and_native_control';publish();setup=time.monotonic()
        with torch.no_grad():
            generator=torch.Generator(device='cuda').manual_seed(report['fixture_seed'])
            query=torch.randn((B,S,H,D),generator=generator,device='cuda',dtype=torch.bfloat16).permute(0,2,1,3)
            key=torch.randn((B,S,HK,D),generator=generator,device='cuda',dtype=torch.bfloat16).permute(0,2,1,3)
            value=torch.randn((B,S,HK,D),generator=generator,device='cuda',dtype=torch.bfloat16).permute(0,2,1,3)
            assert query.stride()==(S*H*D,D,H*D,1) and key.stride()==value.stride()==(S*HK*D,D,HK*D,1)
            report['input_strides']=dict(query=list(query.stride()),key=list(key.stride()),value=list(value.stride()))
            report['input_bytes']=sum(x.numel()*x.element_size() for x in (query,key,value))
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            native_reference=native._banded_sdpa_core(query,key,value,W,1.,0.,2)
            torch.cuda.synchronize();deadline()
            assert native_reference.shape==(B,S,H,D) and native_reference.dtype==torch.bfloat16
            assert not native_reference.requires_grad
            report['setup_peak_allocated_bytes']=torch.cuda.max_memory_allocated()
            assert report['setup_peak_allocated_bytes']<=MAX_GPU_BYTES,'19GiB native-control setup bound'
            report['native_control_finite']=comparison(native_reference,native_reference)
            assert agreement_ok(report['native_control_finite'])
            control_pointer=native_reference.data_ptr()
            warm=candidate(query,key,value,W,1.,0.,2);torch.cuda.synchronize();deadline()
            report['candidate_warmup_agreement']=comparison(warm,native_reference)
            assert agreement_ok(report['candidate_warmup_agreement']);del warm
            report['setup_peak_allocated_bytes']=max(report['setup_peak_allocated_bytes'],torch.cuda.max_memory_allocated())
            assert report['setup_peak_allocated_bytes']<=MAX_GPU_BYTES,'19GiB candidate warmup bound'
            report['setup_seconds']=time.monotonic()-setup;publish()
            common_allocated=None
            for name,function in [('native',native._banded_sdpa_core),('candidate',candidate)]:
                for iteration in range(3):
                    deadline();report['stage']=name+':warm-'+str(iteration);publish()
                    torch.cuda.synchronize();torch.cuda.empty_cache()
                    baseline=torch.cuda.memory_allocated();reserved=torch.cuda.memory_reserved()
                    assert native_reference.data_ptr()==control_pointer and native_reference.shape==(B,S,H,D)
                    if common_allocated is None:common_allocated=baseline
                    assert baseline==common_allocated,'Identical allocated common baseline for both routes'
                    torch.cuda.reset_peak_memory_stats()
                    start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                    host=time.monotonic();start.record()
                    output=function(query,key,value,W,1.,0.,2);end.record();torch.cuda.synchronize()
                    row=dict(iteration=iteration,host_seconds=time.monotonic()-host,CUDA_event_milliseconds=start.elapsed_time(end),
                        baseline_allocated_bytes=baseline,baseline_reserved_bytes=reserved,
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                        after_allocated_bytes=torch.cuda.memory_allocated(),control_data_ptr=control_pointer)
                    row['added_peak_allocated_bytes']=row['peak_allocated_bytes']-baseline
                    report['routes'][name].append(row);publish()
                    assert row['peak_allocated_bytes']<=MAX_GPU_BYTES,'19GiB measured operation allocation bound'
                    row['agreement']=comparison(output,native_reference);assert agreement_ok(row['agreement'])
                    del output,start,end;publish()
                    if name=='candidate' and row['CUDA_event_milliseconds']>2*statistics.median(x['CUDA_event_milliseconds'] for x in report['routes']['native']):
                        report['early_stop']='Candidate >2x native warmed CUDA median; provisional diagnostic stop';publish();break
                if report['early_stop']:break
            report['common_baseline_verified']=True
            if len(report['routes']['native'])==len(report['routes']['candidate'])==3:
                report['median_CUDA_event_ms']={name:statistics.median(x['CUDA_event_milliseconds'] for x in rows) for name,rows in report['routes'].items()}
                report['memory_summary']={name:dict(common_baseline_allocated_bytes=common_allocated,
                    maximum_peak_allocated_bytes=max(x['peak_allocated_bytes'] for x in rows),
                    maximum_added_peak_allocated_bytes=max(x['added_peak_allocated_bytes'] for x in rows)) for name,rows in report['routes'].items()}
                report['observed_added_peak_reduction_bytes']=report['memory_summary']['native']['maximum_added_peak_allocated_bytes']-report['memory_summary']['candidate']['maximum_added_peak_allocated_bytes']
    except BaseException as error:
        report.update(error=type(error).__name__+': '+str(error)[:4096],traceback=traceback.format_exc()[-8192:])
    finally:
        report.update(closed=True,seconds=time.monotonic()-began)
        report['passed']=qualify_result(report);publish()
    print(json.dumps(dict(passed=report['passed'],result=str(args.output/'result.json'))))
    return 0 if report['passed'] else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--output',type=Path);parser.add_argument('--expected-uuid');parser.add_argument('--expected-sm',choices=['12.0'])
    args=parser.parse_args()
    if args.run:
        assert args.output is not None and args.expected_uuid and args.expected_sm
        raise SystemExit(run(args))
    print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
