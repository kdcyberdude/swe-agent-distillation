"""Default-off six CPU Gloo DTensor identity; reduced-column geometry patterns."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import time

HERE=Path(__file__).parent.resolve();ROOT=HERE.parents[2];STEM='sft31-row-first-DTensor-resume-20261009-'
PREP=HERE/(STEM+'preparation-v1.json');AP=HERE/(STEM+'admitted-plan-v1.json')


def require(ok,message):
    if not ok:raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--plan',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.run:print('{"default_off":true,"GPU_calls":0,"framework_imports":0}');return
    require(a.plan==AP and a.output and os.environ.get('CUDA_VISIBLE_DEVICES','')==''
        and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'Explicit CPU-only Gloo route')
    rank=int(os.environ['RANK']);require(int(os.environ['WORLD_SIZE'])==6 and 0<=rank<6,'Original six-way identity')
    assigned=sorted(os.sched_getaffinity(0));require(len(assigned)==6,'Root sixCPU allocation')
    os.sched_setaffinity(0,{assigned[rank]});resource.setrlimit(resource.RLIMIT_AS,(64*2**30,64*2**30))
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('CPU Gloo90s')));signal.alarm(90)
    started=time.monotonic();prep=json.loads(PREP.read_text());plan=json.loads(AP.read_text())
    require(set(plan)==set(prep)|{'root_source_admission'} and plan['default_off'] is False and plan['dispatch_allowed'] is True
        and prep['default_off'] is True and prep['dispatch_allowed'] is False,'Explicit root CPU identity admission')
    require(all(plan[k]==v for k,v in prep.items() if k not in ('default_off','dispatch_allowed','source_sha256')),'Protected original input/seed/state/bounds')
    review=plan['root_source_admission'];require(plan['source_sha256']=={**prep['source_sha256'],str(PREP):sha(PREP),review['path']:review['sha256']},'Exact CPU source closure')
    for path,digest in plan['source_sha256'].items():require(sha(path)==digest,'Pinned input/source changed')
    gate=json.loads(Path(plan['row_decode_gate']['path']).read_text());require(gate['status']=='REPRESENTATIVE_ALL_GEOMETRY_ALL6_LOCAL_BF16_DECODE_BITS_PASS'
        and len(gate['representatives'])==8 and all(s['old_slice_and_row_first_bits_equal'] for x in gate['representatives'] for s in x['shards']),'Earned actual all8/all6 decode gate')
    checkpoint=Path(plan['checkpoint_identity']['path']);stat=checkpoint.stat()
    require([stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns]==plan['checkpoint_identity']['stat'],'Same represented checkpoint stat')
    import datetime
    import torch
    import torch.distributed as dist
    from torch.distributed import init_device_mesh
    from torch.distributed.tensor import DTensor,Shard,distribute_tensor
    from compressed_tensors.compressors.pack_quantized.base import PackedQuantizationCompressor
    from compressed_tensors.quantization import QuantizationConfig
    from safetensors import safe_open
    from sft31_row_first_loader_facade_resume_20261009_v1 import row_first_quantized
    torch.set_num_threads(1);dist.init_process_group('gloo',timeout=datetime.timedelta(seconds=75));mesh=init_device_mesh('cpu',(6,))
    rows=[];closed=False
    try:
        for pattern in plan['row_patterns']:
            n=pattern['rows'];k=8
            full=(torch.arange(n,dtype=torch.float32)[:,None].remainder(64)+torch.arange(k,dtype=torch.float32)[None,:]/16).to(torch.bfloat16)
            original=distribute_tensor(full,mesh,(Shard(0),));chunk=(n+5)//6;begin=min(n,rank*chunk);end=min(n,begin+chunk)
            candidate=DTensor.from_local(full[begin:end,:].clone(),mesh,(Shard(0),),run_check=False,shape=full.shape,stride=full.stride())
            require(candidate.shape==original.shape and candidate.stride()==original.stride() and candidate.placements==original.placements
                and candidate.device_mesh is original.device_mesh and torch.equal(candidate.to_local().view(torch.int16),original.to_local().view(torch.int16)),'Exact CPU synthetic local/global metadata and uneven row bytes')
            rows.append({'original_geometries':pattern['original_geometries'],'tested_synthetic_shape':[n,k],'row_range':[begin,end],'metadata_and_local_bits_equal':True})
            del full,original,candidate
        fixture=plan['real_fixture'];stem=fixture['stem'];scheme=QuantizationConfig.model_validate(json.loads(Path(plan['config']['path']).read_text())['quantization_config']).config_groups['group_0']
        generator=torch.Generator(device='cpu').manual_seed(7);reference_generator=torch.Generator(device='cpu').manual_seed(7)
        import math
        def original_A(gen):
            value=torch.empty((32,5376),dtype=torch.float32);torch.nn.init.kaiming_uniform_(value,a=math.sqrt(5),generator=gen);return value.to(torch.bfloat16)
        require(torch.equal(original_A(generator).view(torch.int16),original_A(reference_generator).view(torch.int16)),'Original initial seed7 A')
        with safe_open(checkpoint,framework='pt',device='cpu') as reader:
            packed={key:reader.get_tensor(stem+'.'+key) for key in ('weight_packed','weight_scale','weight_shape')}
            full=PackedQuantizationCompressor.decompress(packed,scheme)['weight'].to(dtype=torch.bfloat16)
            original=distribute_tensor(full,mesh,(Shard(0),));original.requires_grad_(False)
            candidate=row_first_quantized(reader,stem,original,scheme);candidate.requires_grad_(False)
            reconstructed=candidate.full_tensor()
            require(torch.equal(candidate.to_local().view(torch.int16),original.to_local().view(torch.int16))
                and torch.equal(reconstructed.view(torch.int16),full.view(torch.int16)),'Actual represented CPU helper local/full BF16 bits')
            old_module=torch.nn.Module();old_module.register_parameter('weight',torch.nn.Parameter(original,requires_grad=False))
            new_module=torch.nn.Module();new_module.register_parameter('weight',torch.nn.Parameter(candidate,requires_grad=False))
            old_state,new_state=old_module.state_dict(),new_module.state_dict()
            require(set(old_state)==set(new_state)=={'weight'} and old_state['weight'].shape==new_state['weight'].shape
                and old_state['weight'].stride()==new_state['weight'].stride() and old_state['weight'].dtype==new_state['weight'].dtype
                and old_state['weight'].placements==new_state['weight'].placements and not new_module.weight.requires_grad,'Actual parameter/state metadata contract')
            real={'stem':stem,'shape':fixture['shape'],'local_bits_equal':True,'full_reconstructed_bits_equal':True,'parameter_state_metadata_equal':True}
        require(torch.equal(original_A(generator).view(torch.int16),original_A(reference_generator).view(torch.int16)),'Original next seed7 A preserved across helper')
        dist.barrier();dist.destroy_process_group();closed=True
    finally:
        if dist.is_initialized():dist.destroy_process_group()
    result={'status':'CPU_GLOO_ROW_FIRST_DTENSOR_IDENTITY_PASS','rank':rank,'synthetic_cases':rows,'actual_smallest_geometry':real,
        'original_seed7_A_sequence_unchanged':True,'Gloo_closed':closed,'GPU_calls':0,
        'scope':'All8 originalN row-patterns at syntheticK8 plus one smallest real2048x5376 projection. Actual all8fullK decode bits were qualified separately; this test does not repeat full8 dense reconstructions. Source inverse protects original tiedhead/LoRA/fullstate loading. GPU mesh/FSDP/fullmodel/startup/quality unqualified.',
        'CPU':{'affinity':sorted(os.sched_getaffinity(0)),'math_threads':torch.get_num_threads(),'seconds':time.monotonic()-started,
            'AS_bytes':resource.getrlimit(resource.RLIMIT_AS)[0],'VmHWM_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}}
    require(result['CPU']['VmHWM_bytes']<=plan['resources']['rank_RSS_bytes'],'CPU identity perrank RSS cap')
    a.output.mkdir(parents=True,exist_ok=True)
    with (a.output/f'rank{rank}.json').open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({'rank':rank,'status':result['status'],'CPU':result['CPU']}))


if __name__=='__main__':main()
