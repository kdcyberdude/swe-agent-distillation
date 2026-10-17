"""CPU-only full-prefix token-pipeline cost/memory hypothesis, not admission.

One complete document per accumulation wave; causal prefix attention and
reverse K/V gradient dependencies remain intact. Costs extrapolate the retained
profile, not measured streaming kernels. Model a contiguous six-stage flowshop
and optionally cached local-layer gate/up/down values to avoid MLP replay.
"""
import argparse
import hashlib
import json
from pathlib import Path

try:
    from . import large_sft_pipeline_schedule_screen as parent
except ImportError:
    import large_sft_pipeline_schedule_screen as parent

ORDER=(2,0,3,1,4,5)


def prefix_pairs(tokens,window=None):
    if window is None or tokens<=window:return tokens*(tokens+1)//2
    return window*(window+1)//2+(tokens-window)*window


def flowshop(forward,backward,communication):
    stages=len(forward);chunks=len(forward[0]);f=[[0.]*chunks for _ in range(stages)]
    for j in range(chunks):
        for p in range(stages):
            f[p][j]=max(f[p][j-1] if j else 0,
                f[p-1][j]+communication[j] if p else 0)+forward[p][j]
    start=f[-1][-1];b=[[start]*chunks for _ in range(stages)]
    for j in reversed(range(chunks)):
        for p in reversed(range(stages)):
            b[p][j]=max(b[p][j+1] if j+1<chunks else start,
                b[p+1][j]+communication[j] if p+1<stages else start)+backward[p][j]
    return b[0][0]


def inventory(gpu,start,end,block,allow_GPU_cache):
    total=max(parent.TOKENS)
    kv=sum((8192 if i%6==5 else 16384)*total for i in range(start,end))
    dkv=sum(16384*total if i%6==5 else 32768*min(total,2*block) for i in range(start,end))
    weights=2*(end-start)*16473784320/60
    base=kv+dkv+weights+5*2**30
    cap=(28 if gpu in (0,1,5) else 23)*2**30
    per_layer=2*(43008+5376)*total
    slots=max(0,int((cap-2*2**30-base)//per_layer))
    desired=(3 if gpu in (0,1,5) else 1) if allow_GPU_cache else 0
    available=[i for i in reversed(range(start,end)) if i%6!=5]
    selected=available[:min(slots,desired)]
    return dict(gpu=gpu,KV_and_gradient_bytes=kv+dkv,raw_and_prepared_weight_bytes=weights,
        assumed_workspace_bytes=5*2**30,reserved_margin_bytes=2*2**30,
        GPU_cached_layers=selected,GPU_cached_payload_bytes=len(selected)*per_layer,
        estimated_total_with_margin_bytes=base+len(selected)*per_layer+2*2**30,
        unchanged_allocator_cap_bytes=cap)


def partition(costs,cached,mlp_replay,d2h,h2d,block,GPU_cache):
    def cost(gpu,start,end):
        f=sum(costs[gpu][i][0] for i in range(start,end))
        b=sum(costs[gpu][i][1]-(mlp_replay[gpu] if i in cached else 0) for i in range(start,end))
        gpu_layers=inventory(gpu,start,end,block,GPU_cache)['GPU_cached_layers'] if cached else []
        raw_per_token=2*5376*2*(end-start)*.84185+2*(43008+5376)*sum(i in cached and i not in gpu_layers for i in range(start,end))
        payload=raw_per_token*parent.TOKENS[2]/1e9
        return max(f,payload/d2h)+max(b,payload/h2d)
    dp={(0,0):(0.,[])}
    for p,gpu in enumerate(ORDER,1):
        for end in range(p,61-(6-p)):
            options=[]
            for start in range(p-1,end):
                if (p-1,start) not in dp:continue
                prior,path=dp[p-1,start]
                options.append((max(prior,cost(gpu,start,end)),path+[end]))
            if options:dp[p,end]=min(options,key=lambda x:x[0])
    bounds=dp[6,60][1]
    return [(gpu,start,end) for gpu,start,end in zip(ORDER,[0,*bounds[:-1]],bounds)]


def estimate(profile,block,copy_GBps,cache_local,*,h2d_GBps=None,GPU_cache=False,first_double_tokens=0,cache_all=False):
    h2d_GBps=copy_GBps if h2d_GBps is None else h2d_GBps
    costs=parent.costs_from_profile(profile);cached=set(i for i in range(60) if cache_local and (cache_all or i%6!=5))
    mlp=[];attention=[]
    for record in profile['records']:
        rows=record['objectives'][0]['operations']
        mlp.append(next(x['stream_seconds'] for x in rows if x['label']=='whole_MLP_module' and x['stage']=='recompute')/60)
        values={}
        for kind,count in (('local',50),('global',10)):
            f=next(x['stream_seconds'] for x in rows if x['label']=='attention_core/'+kind+'/forward' and x['stage']=='forward')/count
            b=next(x['stream_seconds'] for x in rows if x['label']=='attention_core/'+kind+'/vjp' and x['stage']=='inner_backward')/count
            if kind=='global':b*=4/(3 if record['rank'] in (2,3,4) else 5)
            values[kind]=(f,b)
        attention.append(values)
    largest_block=max(block,2048 if first_double_tokens else block)
    stages=partition(costs,cached,mlp,copy_GBps,h2d_GBps,largest_block,GPU_cache)
    gpu_memory=[inventory(gpu,start,end,largest_block,GPU_cache and cache_local) for gpu,start,end in stages]
    GPU_cached={i for row in gpu_memory for i in row['GPU_cached_layers']}
    times=[]
    for total in parent.TOKENS:
        chunks=[];start=0
        while start<total:
            end=min(total,start+(2048 if start<first_double_tokens else block))
            chunks.append((start,end));start=end
        forward=[];backward=[]
        for gpu,start_layer,end_layer in stages:
            fs=[];bs=[]
            for start,end in chunks:
                linear=(end-start)/parent.TOKENS[2];f=b=0.
                for layer in range(start_layer,end_layer):
                    kind='global' if layer%6==5 else 'local';window=None if kind=='global' else 1024
                    pairs=(prefix_pairs(end,window)-prefix_pairs(start,window))/prefix_pairs(parent.TOKENS[2],window)
                    af,ab=attention[gpu][kind]
                    f+=costs[gpu][layer][0]*linear+af*(pairs-linear)
                    b+=(costs[gpu][layer][1]-(mlp[gpu] if layer in cached else 0))*linear+ab*(pairs-linear)
                payload=(2*5376*2*(end_layer-start_layer)*.84185
                    +2*(43008+5376)*sum(i in cached and i not in GPU_cached for i in range(start_layer,end_layer)))*(end-start)
                fs.append(max(f,payload/(copy_GBps*1e9)));bs.append(max(b,payload/(h2d_GBps*1e9)))
            forward.append(fs);backward.append(bs)
        communication=[(end-start)*5376*2/(20e9) for start,end in chunks]
        times.append(flowshop(forward,backward,communication))
    maximum=max(parent.TOKENS)
    host_cache=(2*5376*2*60*.84185+2*(43008+5376)*len(cached-GPU_cached))*maximum
    seconds=sum(times)
    return dict(block=block,D2H_GBps_per_endpoint=copy_GBps,H2D_GBps_per_endpoint=h2d_GBps,
        first_double_tokens=first_double_tokens,GPU_cache_requested=GPU_cache,
        cached_MLP_layers=sorted(cached),
        GPU_cached_layers=sorted(GPU_cached),cache_local_MLP_GUP_and_down=cache_local,
        stages=stages,per_document_seconds=times,estimated_seconds=seconds,
        host_cache_GiB=host_cache/2**30,host_cache_plus20GiB_runtime_GiB=host_cache/2**30+20,
        GPU_KV_weights_inventory=gpu_memory,
        overhead_sensitivity=[dict(additional_seconds=extra,estimated_seconds=seconds+extra,
            estimated_MFU_percent=100*parent.USEFUL_FLOPS/((seconds+extra)*parent.PEAK)) for extra in (0,2,4,6,8)])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--transfers',type=Path,required=True)
    args=parser.parse_args();profile=json.loads(args.profile.read_text())
    transfers=json.loads(args.transfers.read_text());bandwidth=transfers['median_directional_GBps_per_GPU']
    calibrated=[estimate(profile,1024,bandwidth['D2H'],True,h2d_GBps=bandwidth['H2D'],
        GPU_cache=cache,first_double_tokens=switch,cache_all=cache_all)
        for cache_all in (False,True) for cache in (False,True) for switch in range(0,32769,2048)]
    report=dict(schema='large_sft_token_pipeline_planning_v3',scope=__doc__,admitted=False,
        MFU_qualified=False,training_quality_qualified=False,
        primary_sources=['https://arxiv.org/html/2102.07988v2','https://arxiv.org/html/2509.21275v1'],
        transfers=dict(path=str(args.transfers),sha256=hashlib.sha256(args.transfers.read_bytes()).hexdigest()),
        profile=dict(path=str(args.profile),sha256=hashlib.sha256(args.profile.read_bytes()).hexdigest()),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        assumptions=['No measured native streaming4KV cost','Ideal compute/copy overlap at each stage','20GBps neighbor activation link','HostcacheuncompressedMLPGUP/down; existingroot/O ratio.84185','Omitted allocation/codec/host protocol/head costs','Token1024maylosepaired2048VJPgain','Crossarchitecture/numerical/native5percentgates unproven','GPUworkspace5GiB+reservedmargin2GiB isassumednotmeasured'],
        calibrated_results=calibrated,
        results=[estimate(profile,block,bandwidth,cache) for block in (1024,2048) for bandwidth in (10,20) for cache in (False,True)])
    snapshot=args.output.with_suffix('.source.py')
    assert not snapshot.exists();snapshot.write_text(Path(__file__).read_text())
    report['source_snapshot']=str(snapshot)
    assert not args.output.exists();args.output.write_text(json.dumps(report,indent=2)+'\n')
