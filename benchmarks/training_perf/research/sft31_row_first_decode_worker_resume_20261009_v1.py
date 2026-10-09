"""Default-off representative CPU row-first decode; no model, mesh or GPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import time

HERE=Path(__file__).parent.resolve();ROOT=HERE.parents[2];STEM='sft31-row-first-decode-resume-20261009-'
PREP=HERE/(STEM+'preparation-v1.json');AP=HERE/(STEM+'admitted-plan-v1.json');OUTPUT=HERE/(STEM+'result-v1.json')


def require(ok,message):
    if not ok:raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_text())


def bounds(n,rank):
    require(type(n) is int and n>0 and type(rank) is int and 0<=rank<6,'Original row chunk domain')
    chunk=(n+5)//6;begin=min(n,rank*chunk);return begin,min(n,begin+chunk)


def run(plan):
    prep=read(PREP);require(set(plan)==set(prep)|{'root_source_admission'} and prep['default_off'] is True and prep['dispatch_allowed'] is False
        and plan['default_off'] is False and plan['dispatch_allowed'] is True,'Explicit CPU-only decode admission')
    require(all(plan[k]==v for k,v in prep.items() if k not in ('default_off','dispatch_allowed','source_sha256')),'Exact representative input/math/resource contract')
    review=plan['root_source_admission'];require(set(review)=={'path','sha256'} and plan['source_sha256']=={**prep['source_sha256'],str(PREP):sha(PREP),review['path']:review['sha256']},'Exact CPU source closure')
    for path,digest in plan['source_sha256'].items():require(sha(path)==digest,'Pinned decode source/metadata changed')
    checkpoint=Path(plan['checkpoint_identity']['path']);stat=checkpoint.stat()
    require([stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns]==plan['checkpoint_identity']['stat'],'Same retained checkpoint witness; no complete model hash')
    with checkpoint.open('rb') as stream:
        size=int.from_bytes(stream.read(8),'little');require(size<=2**20,'Original bounded header');header=stream.read(size)
    require(hashlib.sha256(header).hexdigest()==plan['checkpoint_identity']['header_sha256'],'Retained header qualification reused')
    import torch
    from compressed_tensors.compressors.pack_quantized.base import PackedQuantizationCompressor
    from compressed_tensors.quantization import QuantizationConfig
    from safetensors import safe_open
    torch.set_num_threads(1);require(torch.get_num_threads()==1,'CPU single-thread decode')
    config=read(plan['config']['path']);scheme=QuantizationConfig.model_validate(config['quantization_config']).config_groups['group_0']
    require(scheme.weights.num_bits==4 and scheme.weights.group_size==32 and scheme.weights.symmetric is True
        and scheme.weights.actorder is None and scheme.weights.strategy=='group','Exact original symmetric group32 INT4 scheme')
    rows=[];input_bytes=0
    with safe_open(checkpoint,framework='pt',device='cpu') as reader:
        for fixture in plan['representatives']:
            stem=fixture['stem'];n,k=fixture['shape']
            packed={key:reader.get_tensor(stem+'.'+key) for key in ('weight_packed','weight_scale','weight_shape')}
            q,s,shape=packed['weight_packed'],packed['weight_scale'],packed['weight_shape']
            require(q.device.type==s.device.type=='cpu' and q.dtype==torch.int32 and s.dtype==torch.bfloat16
                and list(q.shape)==[n,k//8] and list(s.shape)==[n,k//32] and shape.tolist()==[n,k]
                and q.is_contiguous() and s.is_contiguous() and bool(torch.isfinite(s).all()),'Exact actual represented geometry/dtype/scale domain')
            input_bytes+=q.numel()*q.element_size()+s.numel()*s.element_size()+shape.numel()*shape.element_size()
            require(input_bytes<=plan['resources']['represented_input_bytes'],'Bounded representative payload only')
            started=time.monotonic();native=PackedQuantizationCompressor.decompress(packed,scheme)['weight'].to(dtype=torch.bfloat16)
            native_seconds=time.monotonic()-started
            require(native.device.type=='cpu' and native.dtype==torch.bfloat16 and list(native.shape)==[n,k]
                and bool(torch.isfinite(native).all()),'Original full decode finite BF16')
            shards=[]
            for rank in range(6):
                begin,end=bounds(n,rank);local_shape=shape.clone();local_shape[0]=end-begin
                local={'weight_packed':q[begin:end,:],'weight_scale':s[begin:end,:],'weight_shape':local_shape}
                started=time.monotonic();decoded=PackedQuantizationCompressor.decompress(local,scheme)['weight'].to(dtype=torch.bfloat16)
                seconds=time.monotonic()-started
                require(list(decoded.shape)==[end-begin,k] and decoded.is_contiguous()
                    and torch.equal(decoded.view(torch.int16),native[begin:end,:].view(torch.int16)),'Exact old represented BF16 local bytes; no tolerance waiver')
                shards.append({'rank':rank,'row_range':[begin,end],'BF16_bytes':decoded.numel()*decoded.element_size(),
                    'decode_seconds':seconds,'old_slice_and_row_first_bits_equal':True})
                del decoded,local,local_shape
            rows.append({'stem':stem,'shape':[n,k],'full_decode_seconds':native_seconds,'shards':shards,
                'scope':'One full CPU decode and six separate local decodes, not a concurrent-six-rank startup measurement.'})
            del native,q,s,shape,packed
    return {'status':'REPRESENTATIVE_ALL_GEOMETRY_ALL6_LOCAL_BF16_DECODE_BITS_PASS','representatives':rows,'represented_input_bytes':input_bytes,
        'source_qualification':'Same installed CT unpack/dequantize and BF16 cast before shard; crop original packed/scales rows and update only local weight_shape[0].',
        'untested':'DTensor.from_local six-rank identity, full loader/state/seed/head and startup/performance/energy remain unqualified. No model factory/FSDP, optimizer, quality scorer, CUDA or complete checkpoint payload/hash was run.',
        'framework_imports':1,'GPU_calls':0,'automatic_promotion':False}


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--plan',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.run:print('{"default_off":true,"framework_imports":0,"GPU_calls":0}');return
    require(a.plan==AP and a.output==OUTPUT and not OUTPUT.exists() and len(os.sched_getaffinity(0))==1 and os.environ.get('CUDA_VISIBLE_DEVICES','')==''
        and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'Owned CPU1/math1/no visible CUDA, fresh output')
    resource.setrlimit(resource.RLIMIT_AS,(64*2**30,64*2**30));signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Representative CPU decode110s')));signal.alarm(110)
    started=time.monotonic();result=run(read(a.plan));result['CPU']={'affinity':sorted(os.sched_getaffinity(0)),'seconds':time.monotonic()-started,
        'VmHWM_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'AS_bytes':resource.getrlimit(resource.RLIMIT_AS)[0]}
    require(result['CPU']['VmHWM_bytes']<=4*2**30,'Original CPU-only RSS4GiB; AS64 is mappings not residency')
    with OUTPUT.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(result['status'])


if __name__=='__main__':main()
