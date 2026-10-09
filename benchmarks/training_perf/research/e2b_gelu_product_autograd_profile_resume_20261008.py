"""Default-off retained-input complete-autograd profile; instrumented timing only."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
UUID = 'GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67'
CASES = [['captured_narrow',7892,1],['duplicated_prefix_wide',1024,2]]
PROFILE = {'warmups_per_arm':4,'ABBA_cycles':2,'calls_per_block':4,
    'record_shapes':True,'with_stack':False,'saved_hooks_inside_profile':False,
    'raw_trace_max_bytes':128*2**20}
BUDGET = {'CPU_threads':1,'host_RAM_GiB':8,'GPU_NVML_added_GiB':4,
    'GPU_allocator_GiB':3.5,'worker_seconds':170,'external_seconds':180}


def require(ok, reason):
    if not ok: raise ValueError(reason)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''): digest.update(chunk)
    return digest.hexdigest()


def read_pin(pin):
    require(sha(pin['path']) == pin['sha256'],'Evidence pin changed')
    return json.loads(Path(pin['path']).read_text())


def preflight(plan):
    require(plan['schema']=='e2b_gelu_product_autograd_profile_plan_v1'
        and plan['dispatch_admitted'] is True and plan['default_off'] is False,'Explicit root admission required')
    require(plan['cases']==CASES and plan['profile']==PROFILE and plan['budget']==BUDGET,
        'Frozen cases/profile/resource contract differs')
    require(plan['physical_GPU']==1 and plan['UUID']==UUID and plan['capability']==[12,0]
        and os.environ.get('CUDA_VISIBLE_DEVICES')==UUID and len(os.sched_getaffinity(0))==1,
        'Single leased GPU1/SM120 and one inherited CPU required')
    require(Path('/proc/sys/kernel/random/boot_id').read_text().strip()==plan['current_boot'],'Current boot differs')
    for path,digest in plan['source_sha256'].items(): require(sha(path)==digest,'Source changed: '+path)
    accuracy=read_pin(plan['autograd_accuracy'])
    require(accuracy['status']=='FULL_FIRST_ORDER_LOCAL_VJP_BYTES_EXACT_RETAINED_CASES'
        and accuracy['both_architectures_all_required_gates_pass'] is True,'Local first-order bytes unqualified')
    expected={s['case']:s for s in accuracy['stages'] if s['physical_GPU']==1}
    require(set(expected)=={'captured_narrow','retained_prefix_narrow','duplicated_prefix_wide'},'GPU1 reference cases missing')
    read_pin(plan['forward_timing']); full=read_pin(plan['full_SFT_readout'])
    require(full['actual_wide_current_norm_training_exact_regression_pass'] is True,'Retained full-width regression missing')
    capture=read_pin(plan['capture_admission'])
    require(capture['eligible_for_paired_mul_operation'] is True
        and capture['fixture']['file_sha256']==plan['fixture']['sha256'],'Original capture admission differs')
    require(sha(plan['fixture']['path'])==plan['fixture']['sha256'],'Original full represented fixture differs')
    return capture,expected


def api_call(torch, candidate, gate, up, incoming, arm, scoped=False):
    """New leaves over fixed operand storage; fresh outputs/local gradients each call."""
    require(arm in ('native','candidate'),'Unknown arm')
    leaf_gate=gate.detach().requires_grad_(True)
    leaf_up=up.detach().requires_grad_(True)
    scope=lambda name:torch.profiler.record_function(name) if scoped else nullcontext()
    with scope('GELU/API/'+arm+'/forward'):
        product=(torch.nn.functional.gelu(leaf_gate,approximate='tanh')*leaf_up
            if arm=='native' else candidate.product(leaf_gate,leaf_up))
    with scope('GELU/API/'+arm+'/autograd.grad'):
        gradients=torch.autograd.grad(product,(leaf_gate,leaf_up),incoming,
            retain_graph=False,create_graph=False)
    require(leaf_gate.grad is None and leaf_up.grad is None,'Leaf gradient accumulation occurred')
    return product,gradients[0],gradients[1]


def saved_observation(torch, candidate, operands, arm):
    """One untimed identity-hook call. Retain metadata only, never tensor objects."""
    rows=[]; unpacked=0
    def pack(tensor):
        rows.append({'shape':list(tensor.shape),'stride':list(tensor.stride()),
            'dtype':str(tensor.dtype),'requires_grad':tensor.requires_grad,
            'logical_bytes':tensor.numel()*tensor.element_size()})
        return tensor
    def unpack(tensor):
        nonlocal unpacked
        unpacked+=1
        return tensor
    with torch.autograd.graph.saved_tensors_hooks(pack,unpack):
        outputs=api_call(torch,candidate,*operands,arm)
    return outputs,{'pack_metadata':rows,'pack_calls':len(rows),'unpack_calls':unpacked,
        'identity_hooks':True,'inside_profile':False,'logical_bytes_are_not_DRAM_or_allocation_bytes':True}


def tensor_hash(torch,tensor):
    require(tensor.dtype==torch.bfloat16 and bool(torch.isfinite(tensor).all()),'BF16 finite proof failed')
    return hashlib.sha256(memoryview(tensor.detach().cpu().contiguous().view(torch.uint8).numpy())).hexdigest()


def write(path,value):
    with Path(path).open('x') as stream: json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def run(plan,plan_path,output):
    began=time.monotonic()
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Profile170s cap')))
    signal.alarm(170)
    capture,expected=preflight(plan)
    from e2b_actor_density_v1 import inherited_leases
    leases=inherited_leases((1,))
    require(not output.exists(),'Fresh output directory required');output.mkdir(parents=True)
    write(output/'executed-plan.json',plan)
    os.environ['TRITON_CACHE_DIR']=str(output/'triton-cache')
    import torch
    from safetensors import safe_open
    import e2b_gelu_product_autograd_resume_20261008 as candidate
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    require(torch.version.git_version=='cf30153c4c131c8164ee7798e5022d810682e2cb','Pinned Torch commit differs')
    torch.cuda.set_device(0);properties=torch.cuda.get_device_properties(0)
    require(list(torch.cuda.get_device_capability(0))==[12,0]
        and str(properties.uuid).removeprefix('GPU-').lower()==UUID.removeprefix('GPU-').lower(),'Actual CUDA identity differs')
    torch.cuda.set_per_process_memory_fraction(3.5*2**30/properties.total_memory,0)
    with safe_open(plan['fixture']['path'],framework='pt',device='cpu') as file:
        original={n:file.get_tensor(n) for n in ('G','U','gZ')}
    require(all(t.dtype==torch.bfloat16 and list(t.shape)==[1,7892,6144] and t.is_contiguous()
        for t in original.values()),'Original input geometry differs')
    stages=[]
    for case,tokens,width in CASES:
        logical={n:t[:,:tokens].repeat(1,1,width).contiguous() for n,t in original.items()}
        input_hashes={n:tensor_hash(torch,t) for n,t in logical.items()}
        if width==1:
            require(all(input_hashes[n]==capture['fixture']['tensors'][n]['payload_sha256'] for n in logical),
                'Captured narrow operand bytes differ')
        operands=tuple(logical[n].to('cuda:0') for n in ('G','U','gZ'));del logical
        proof={};saved={}
        for arm in ('native','candidate'):
            outputs,observation=saved_observation(torch,candidate,operands,arm)
            hashes={n:tensor_hash(torch,t) for n,t in zip(('Z','gG','gU'),outputs)}
            require(all(hashes[n]==expected[case]['proof']['tensors'][arm+'.'+n]['payload_sha256']
                for n in hashes),'Retained GPU1 represented output/local-gradient bytes differ')
            proof[arm]=hashes;saved[arm]=observation;del outputs
            for _ in range(PROFILE['warmups_per_arm']):
                warm=api_call(torch,candidate,*operands,arm);del warm
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        blocks=[]
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA],record_shapes=True,with_stack=False) as prof:
            for cycle in range(2):
                for block,arm in enumerate(('native','candidate','candidate','native')):
                    torch.cuda.synchronize()
                    start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    label=f'GELU/BLOCK/{case}/{cycle}/{block}/{arm}'
                    wall=time.perf_counter();start.record()
                    with torch.profiler.record_function(label):
                        for _ in range(4):
                            values=api_call(torch,candidate,*operands,arm,scoped=True);del values
                    end.record();end.synchronize()
                    blocks.append({'cycle':cycle,'block':block,'arm':arm,'label':label,'calls':4,
                        'synchronized_wall_seconds':time.perf_counter()-wall,'CUDA_event_ms':start.elapsed_time(end)})
        trace=output/(case+'.trace.json');prof.export_chrome_trace(str(trace));del prof
        require(0<trace.stat().st_size<=128*2**20,'Bounded raw Chrome trace required')
        stages.append({'case':case,'tokens':tokens,'repeat_width':width,'shape':[1,tokens,6144*width],
            'input_hashes':input_hashes,'output_gradient_hashes':proof,'saved_tensor_observation':saved,
            'blocks':blocks,'trace':{'path':str(trace),'sha256':sha(trace),'bytes':trace.stat().st_size},
            'peak_allocator_reserved_bytes':torch.cuda.max_memory_reserved(),
            'peak_allocator_allocated_bytes':torch.cuda.max_memory_allocated(),
            'synthetic_feature_duplication':width==2})
        del operands;torch.cuda.synchronize();torch.cuda.empty_cache()
    cache=output/'triton-cache'
    inventory={str(p.relative_to(output)):{'sha256':sha(p),'bytes':p.stat().st_size}
        for p in sorted(cache.rglob('*')) if p.is_file()}
    require(inventory and not any(p.is_symlink() for p in cache.rglob('*')),'Fresh JIT inventory required')
    runtime={'schema':'e2b_gelu_product_autograd_profile_runtime_v1','completed':True,
        'plan_sha256':sha(plan_path),'worker_sha256':sha(__file__),'physical_GPU':1,'UUID':UUID,'capability':[12,0],
        'CPU_affinity':sorted(os.sched_getaffinity(0)),'torch_threads':torch.get_num_threads(),
        'torch_interop_threads':torch.get_num_interop_threads(),'Torch_commit':torch.version.git_version,
        'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'inherited_leases':leases,
        'lease_FD_paths':{str(fd):os.readlink('/proc/self/fd/'+str(fd)) for fd in leases},
        'JIT_artifacts':inventory,'stages':stages,'worker_wall_seconds':time.monotonic()-began,
        'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'fresh_leaf_objects':True,'input_operand_clones_per_API':0,'native_backward_arithmetic_changed':False,
        'saved_hooks_inside_profile':False,'FunctionEvent_decoding':False,'key_averages_table':False,
        'actual_wide_model_inputs_captured':False,'profiling_timings_diagnostic_only':True,
        'full_model_checkpoint_cause_proven':False,'performance_qualified':False,'quality_qualified':False,
        'automatic_promotion':False,'hardware_limit_proven':False}
    require(runtime['worker_wall_seconds']<=170 and runtime['peak_RSS_bytes']<=8*2**30,'Worker resource limit exceeded')
    write(output/'autograd-profile.json',runtime);signal.alarm(0)
    print(json.dumps({'status':'RAW_COMPLETE_AUTOGRAD_PROFILE_RETAINED','worker_seconds':runtime['worker_wall_seconds']}))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:
        print(json.dumps({'dispatch_admitted':False,'framework_imports':0,'GPU_calls':0,'payload_reads':0}));return
    require(args.plan and args.output,'Declare admitted plan/output')
    run(json.loads(args.plan.read_text()),args.plan,args.output)


if __name__=='__main__':main()
