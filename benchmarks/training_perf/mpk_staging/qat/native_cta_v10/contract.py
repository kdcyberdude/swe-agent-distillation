"""Host-side actual native dispatch and original fragment export binding."""
import importlib.util,sys
from pathlib import Path
p=Path(__file__).parent.parent/'full_projection_v8/native_plan.py';spec=importlib.util.spec_from_file_location('qat_native_plan_v10',p);native=importlib.util.module_from_spec(spec);sys.modules[spec.name]=native;spec.loader.exec_module(native)
def binding(N,K,sms,shared_limit=101376):
    graph=native.plan(N,K,sms,shared_limit);config=graph['config']
    if config['threads']!=128:raise NotImplementedError('Native-selected256thread backend absent; dispatch may not be changed')
    offsets=[];rows=0;capacity=16*config['thread_N'];tasks=[]
    for col in range(N//config['thread_N']):
        members=[c for c in graph['chunks'] if c['output_tile']==col]
        offsets.append(rows);rows+=len(members)
    for cta in range(sms):
        chunks=[c for c in graph['chunks'] if c['native_CTA']==cta]
        if chunks:tasks.append(dict(virtual_CTA=cta,virtual_grid=sms,chunks=chunks,output_rows=[offsets[c['output_tile']]+c['slice_idx'] for c in chunks]))
    return dict(N=N,K=K,M=1,config=config,tile_row_offsets=offsets,partials=dict(dtype='FP32',shape=[rows,capacity],int4_per_row=capacity//4,alignment=16),tasks=tasks,inputs=['OriginalBF16A[1,K]','OriginalMarlinRepackedI32[K/16,N*2]','OriginalPermutedBF16scales[K/32,N]','ImmutableI32tile_row_offsets[N/TileN]'],shared_bytes=config['cache_bytes'],scope='Hostbinding and devicecompute source only; no MPKregistrar/worker/nativecontrol qualification')
def fragment_index(tileN,lane,group,f):
    if tileN not in (64,128) or not 0<=lane<tileN//2 or group not in (0,2,4,6) or not 0<=f<4:raise ValueError('Native active fragment coordinates')
    return (group*(tileN//2)+lane)*4+f
def native_B1_epilogue_map(tileN):
    """Exact no-bias/group32 native write_result BF16/shared shuffle indices.

    Returns N output coordinates -> reduced native C_tmp float indices. Actual
    device BF16 conversion must use original Cdtype::float2num before shared
    stores; this host map performs no arithmetic or device lowering.
    """
    if tileN not in (64,128):raise ValueError('Native tileN')
    blocks=tileN//16;stride=2*blocks+1;shared={}
    for thread in range(tileN//2):
        lane=thread%32;warp=thread//32
        base=(8*stride)*((lane%4)*2)+lane//4+64*warp
        for j in range(4):
            for f,delta in enumerate((0,8*stride,8,8+8*stride)):
                index=base+16*j+delta
                if index in shared:raise ValueError('Native shared BF16 shuffle collision')
                shared[index]=fragment_index(tileN,thread,2*j,f)
    # Native B1 output writes one int4 (eight BF16) per active write thread.
    output=[]
    for thread in range(2*blocks):
        read_int4=stride*(thread//(2*blocks))+thread%(2*blocks)
        for f in range(8):output.append(shared[8*read_int4+f])
    return output
def event_DAG(plan):
    """Coalesce V9 per-chunk producers into actual native virtual-CTA calls."""
    nodes=[]
    for task in plan['tasks']:
        nodes.append(dict(name=f'native128_CTA{task["virtual_CTA"]}',kind='native128_CTA_partials_source_ready',depends=[],virtual_CTA=task['virtual_CTA'],virtual_grid=task['virtual_grid'],writes_rows=task['output_rows']))
    for tile,offset in enumerate(plan['tile_row_offsets']):
        contributors=[t for t in plan['tasks'] if any(c['output_tile']==tile for c in t['chunks'])]
        count=sum(c['output_tile']==tile for t in contributors for c in t['chunks'])
        name=f'ordered_reduce_tile{tile}'
        nodes.append(dict(name=name,kind='Task132_prepared',depends=[f'native128_CTA{t["virtual_CTA"]}' for t in contributors],input_row_begin=offset,input_rows=count,tile_N=plan['config']['thread_N']))
        nodes.append(dict(name=f'native_epilogue_tile{tile}',kind='missing_exact_BF16_epilogue',depends=[name]))
    return nodes

def validate_controls(plan,offsets,partial_shape):
    if offsets!=plan['tile_row_offsets'] or tuple(partial_shape)!=tuple(plan['partials']['shape']):raise ValueError('Immutable exact native partial row binding required')
    if any(not 0<=x<2**31 for x in offsets):raise ValueError('Native I32 offset range')
