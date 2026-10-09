"""Held forward-only unused gate/up sibling reuse; original native math is unchanged."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
from types import SimpleNamespace
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREFIX='sft31-current-grouped-forward-reuse-resume-20261009-'
PREP,AP=(HERE/(PREFIX+x+'-v1.json') for x in ('preparation','admitted-plan'))
LABEL='sft31_current_grouped_forward_reuse_resume_20261009_v1'
BYTES=130056192


def require(value,message):
    if not value:raise ValueError(message)


def read(path):return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def write(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def admission(path):
    require(Path(path)==AP,'Exact operation AP');prep,plan=read(PREP),read(path)
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False
        and plan['default_off'] is False and plan['dispatch_allowed'] is True
        and set(plan)==set(prep)|{'root_source_admission'},'Explicit root cost/source admission')
    require(all(plan[k]==v for k,v in prep.items() if k not in ('default_off','dispatch_allowed','source_sha256')),'Protected selected group/fixtures/protocol/cost')
    review=plan['root_source_admission'];require(sha(review['path'])==review['sha256'],'Root review pin')
    require(plan['source_sha256']=={**prep['source_sha256'],str(PREP):sha(PREP),review['path']:review['sha256']},'Exact held source closure')
    for p,digest in plan['source_sha256'].items():require(sha(p)==digest,'Pinned operation dependency '+p)
    require(sha(plan['fixture']['path'])==plan['fixture']['sha256'],'Fresh original represented fixture SHA inside60s worker budget')
    qualified=read(plan['qualification']['path'])
    require(sha(plan['qualification']['path'])==plan['qualification']['sha256']
        and qualified['performance_qualified'] is True
        and qualified['pilot_quality_reuse']['cache_immutable_source_and_actual_versions_verified'] is True,'Actual qualified current CPU cache source')
    return plan


def assess(intervals):
    """Pure readout of a fixed ABBA; no whole-training or quality inference."""
    require([r['arm'] for r in intervals]==['control','candidate','candidate','control'],'Complete original declared ABBA')
    for r in intervals:
        s=r['stats'];candidate=r['arm']=='candidate'
        require(r['seconds']>0 and s['observed_prepared_calls']==(6 if candidate else 12)
            and s['actual_GPU_cache_misses']==1
            and s['actual_GPU_cache_hits']==(5 if candidate else 11)
            and s['logical_H2D_input_bytes']==BYTES
            and s['maximum_live_packed_bytes']==BYTES
            and s['methods_restored'] is s['tensor_versions_unchanged_on_cache_hit'] is True,
            'Exact12slice/6or12GEMM/current retained packed-byte ledger')
        reuse=s['output_reuse'];require(reuse['logical_slice_calls']==12 and reuse['full_group_GEMMs']==(6 if candidate else 12)
            and reuse['sibling_hits']==(6 if candidate else 0) and reuse['lifecycles']==6 and reuse['input_guard_misses']==reuse['source_guard_failures']==0
            and reuse['maximum_retained_sibling_bytes']==(44040192 if candidate else 0)
            and reuse['methods_restored'] is reuse['retained_cache_empty_after_close'] is reuse['source_inverse'] is True
            and len(reuse['actual_input_pairs'])==6 and all(p['same_input'] is True
                and p['first']['input_identity']==p['second']['input_identity']
                and tuple(p['first']['slice'])==(0,21504) and tuple(p['second']['slice'])==(21504,43008)
                for p in reuse['actual_input_pairs']),
            'Actual immutable input/storage/offset/version/generation sibling gate and bounded cleanup')
    means={a:sum(r['seconds'] for r in intervals if r['arm']==a)/2 for a in ('control','candidate')}
    return dict(mean_seconds=means,candidate_control_ratio=means['candidate']/means['control'],
        operation_rate_improvement_pct=100*(means['control']/means['candidate']-1),
        scope='Both arms current immutable CPU layouts and packed retention enabled;12original slice calls/3release demands;candidate6vscontrol12fullgroupGEMMs. Matched allocation-inclusive output/preparation/release lifecycle; setup/fixture/proof outside interval')


def run(plan,output,began):
    require(os.environ.get('CUDA_VISIBLE_DEVICES')==plan['target']['UUID']
        and len(os.sched_getaffinity(0))==1
        and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'One root-leased GPU1/CPU/math1')
    from e2b_actor_density_v1 import inherited_leases
    leases=inherited_leases((1,));output.mkdir()
    write(output/'pre-framework-startup.json',dict(plan_sha256=sha(AP),lease_FDs=leases,framework_imports=0,GPU_calls=0,source_sha256=plan['source_sha256']))
    import torch
    from safetensors import safe_open
    sys.path.insert(0,str(ROOT/'grpo_workstation_lab/adapters'))
    import qat_actor_native_marlin_linear_v4 as native
    from sft31_packed_gpu_retention_resume_20261008 import packed_layer_retention
    helper=load(HERE/'sft31-current-cached6-layout-reuse-resume-20261009-helper-v1.py','qualified_input_layout_lifetime')
    reuse_helper=load(HERE/(PREFIX+'helper-v1.py'),'held_original_grouped_sibling')
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    require(torch.version.git_version==plan['torch_git'] and torch.cuda.device_count()==1,'Pinned original Torch')
    props=torch.cuda.get_device_properties(0)
    require(str(props.uuid).removeprefix('GPU-').lower()==plan['target']['UUID'].removeprefix('GPU-').lower()
        and list(torch.cuda.get_device_capability())==[12,0],'Exact prior-reference GPU1 UUID/architecture')
    torch.cuda.set_per_process_memory_fraction(1.75*2**30/props.total_memory)
    flags=(torch.are_deterministic_algorithms_enabled(),torch.is_deterministic_algorithms_warn_only_enabled(),torch.backends.cuda.matmul.allow_tf32,torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction)
    require(flags[:2]==(False,False),'Original native determinism policy')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False;torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    original=(native._native_prepared,native._cpu_input_layout,native.cache_readout,native._native_forward)
    native.disable_native_marlin_cpu_mirror();native.enable_native_marlin_cpu_input_layout_cache()
    require(native.checkpoint_stat(plan['checkpoint_identity']['path'])==tuple(plan['checkpoint_identity']['stat']),'Immutable original checkpoint stat')
    header=native.checkpoint_header(plan['checkpoint_identity']['path'])
    require(hashlib.sha256(json.dumps(header,separators=(',',':')).encode()).hexdigest()==plan['checkpoint_header_parsed_sha256'],'Original checkpoint header identity')
    specs={}
    stems=tuple(plan['group']['stems'])
    for short,stem,offset in zip(('gate_proj','up_proj'),stems,(0,21504)):
        require(header[stem+'.weight_packed']['shape']==[21504,672]
            and header[stem+'.weight_scale']['shape']==[21504,168]
            and header[stem+'.weight_scale']['dtype']=='BF16','Selected original I32/BF16 group dimensions')
        spec=native.make_native_marlin_spec(native.BASE,stem,(21504,5376));spec.update(group_stems=stems,group_shape=(43008,5376),output_slice=(offset,offset+21504));specs[short]=spec
    key=(plan['checkpoint_identity']['path'],stems,(43008,5376))
    with safe_open(plan['fixture']['path'],framework='pt',device='cpu') as f:x=f.get_tensor('v.X').to('cuda')
    require(tuple(x.shape)==(1,2047,5376) and x.dtype==torch.bfloat16,'Exact original represented BF16 fixture')
    reference=read(plan['reference']['path']);require(sha(plan['reference']['path'])==plan['reference']['sha256'],'Retained original witness pin')
    expected={k:v for k,v in reference['results']['control']['hashes'].items() if k.startswith(('4:mlp.gate_proj:','4:mlp.up_proj:'))};require(len(expected)==4,'Exactly four original gate/up tile witnesses')
    releases=SimpleNamespace(clear_native_marlin_gpu_cache=native.clear_native_marlin_gpu_cache)
    active=time.monotonic();remaining=min(20,60-(active-began));require(remaining>0,'Positive declared active budget');signal.alarm(max(1,int(remaining)))
    def digest(value):
        require(bool(torch.isfinite(value).all()),'Finite unchanged native output/operand')
        return hashlib.sha256(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
    def cycle(arm,prove=False):
        require(time.monotonic()-active<20,'Active20s cap');native.clear_native_marlin_gpu_cache();witnesses={}
        torch.cuda.synchronize();start=time.monotonic()
        with reuse_helper.sibling_output_reuse(native,plan['group'],arm=='candidate') as (reuse_stats,begin_tile,end_tile):
            with packed_layer_retention(native,releases,True) as (stats,clear):
                with torch.no_grad():
                    for demand in range(3):
                        for tile,part in enumerate(x.split(1024,dim=1)):
                            begin_tile(demand,tile)
                            for short,spec in specs.items():
                                require(native.checkpoint_stat(spec['path'])==tuple(plan['checkpoint_identity']['stat'])
                                    and (spec['path'],spec['group_stems'],spec['group_shape'])==key,'Original immutable exact device/key before demand')
                                y=native._native_forward(part,spec)
                                cache=native._GPU_CACHE[0];pair=cache['items'][key]
                                require(cache['bytes']==BYTES and set(cache['items'])=={key}
                                    and all(v.device==x.device for v in pair),'One capped current-device packed group')
                                if prove and demand==0:
                                    name='4:mlp.'+short+':'+str(tile);witness=dict(Y=digest(y),prepared=[digest(v) for v in pair]);require(witness==expected[name],'Actual original Y/prepared byte witness');witnesses[name]=witness
                                del y,pair,cache
                            end_tile()
                        releases.clear_native_marlin_gpu_cache()
                    clear();torch.cuda.synchronize();seconds=time.monotonic()-start
        stats['output_reuse']=reuse_stats
        require(stats['methods_restored'] and not native._GPU_CACHE,'Release and restore after every cycle')
        if prove:require(witnesses==expected,'All four native witnesses')
        return dict(arm=arm,seconds=seconds,stats=dict(stats),witnesses=witnesses)
    try:
        with helper.input_layout_reuse(native,True) as layout_stats:
            # Materialize the same immutable CPU input bytes once; GPU remains cold per interval.
            native._cpu_input_layout(specs['gate_proj'])
            proofs=[cycle(arm,True) for arm in ('control','candidate')]
            intervals=[]
            for arm in ('control','candidate','candidate','control'):
                intervals.append(cycle(arm))
                if len(intervals)==2 and intervals[1]['seconds']>=1.2*intervals[0]['seconds']:break
            performance=assess(intervals) if len(intervals)==4 else None
        require(layout_stats['maximum_CPU_layout_bytes']==BYTES and layout_stats['maximum_entries']==1
            and layout_stats['immutable_versions_unchanged'] is layout_stats['methods_restored'] is layout_stats['owned_cache_empty_after_close'] is True,'One original immutable CPU group and strict close')
        write(output/'operation.json',dict(schema='current_grouped_forward_sibling_operation_v1',status='SLOW_CANDIDATE_STOPPED' if performance is None else 'GROUPED_FORWARD_OPERATION_PENDING_CPU_READOUT',plan_sha256=sha(AP),proofs=proofs,ABBA=intervals,performance=performance,CPU_layout_lifetime=layout_stats,original_native_source_unchanged=True,cache_arithmetic_unchanged=True,complete_VJP_qualified=False,quality_qualified=False,performance_promotion=False,MFU_or_bandwidth_measured=False,structural_dense_owner_replaced=False,resources=dict(actual_UUID=str(props.uuid),affinity=sorted(os.sched_getaffinity(0)),math_threads=1,whole_worker_seconds=time.monotonic()-began,active_seconds=time.monotonic()-active,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved()),scope='Representative original BF16 input/layer4 gate+up native slicing with same packed retention both arms; unused sibling output reuse only; original percall inputVJP unchanged but no completeVJP or training qualification.'))
    finally:
        native.clear_native_marlin_caches();torch.use_deterministic_algorithms(flags[0],warn_only=flags[1]);torch.backends.cuda.matmul.allow_tf32=flags[2];torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=flags[3];torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=flags[4]
        restored=flags==(torch.are_deterministic_algorithms_enabled(),torch.is_deterministic_algorithms_warn_only_enabled(),torch.backends.cuda.matmul.allow_tf32,torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction)
        require(restored and (native._native_prepared,native._cpu_input_layout,native.cache_readout,native._native_forward)==original and not native._GPU_CACHE and not native._CPU_INPUT_LAYOUT_CACHE,'Original native source methods/flags and empty cache cleanup')
        write(output/'cleanup.json',dict(flags_restored=True,original_methods_restored=True,GPU_CPU_cache_empty=True,arithmetic_failure_waiver=False))


def main():
    cli=argparse.ArgumentParser();cli.add_argument('--run',action='store_true');cli.add_argument('--plan',type=Path);cli.add_argument('--output',type=Path);a=cli.parse_args()
    if not a.run:print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"fixture_reads":0}');return
    require(a.plan==AP and a.output and not a.output.exists(),'Exact held route and append-only output')
    began=time.monotonic();signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Whole operation60s including source/fixture hash')));signal.alarm(60)
    plan=admission(a.plan);run(plan,a.output,began);signal.alarm(0)


if __name__=='__main__':main()
