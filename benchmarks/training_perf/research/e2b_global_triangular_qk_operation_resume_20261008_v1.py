"""Default-off retained-fixture global triangular QK operation screen."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREP = HERE/'e2b_global_triangular_qk_preparation_resume_20261008_v1.json'
UUID = 'GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67'
N = 7436
POLICY = dict(coordinate_BF16_ULP=1.5, coordinate_full_raw_QK_RMS_allowance=1e-6,
              each_active_row_error_norm_over_reference_norm=.0045, exact_zero_row_budget=0.,
              heads=list(range(8)), warmups=3, repeats=3, stop_slower_ratio=1.10,
              strict_failure_stop=True, QK_bound=65536., full_attention_VJP_qualified=False)
sys.path[:0] = [str(HERE), str(HERE.parent), str(ROOT/'benchmarks/gpu_setup')]


def require(ok, message):
    if not ok: raise ValueError(message)


def read(path): return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')


def contract(prep, plan):
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False
            and plan['default_off'] is False and plan['dispatch_allowed'] is True and plan['hold_reason'] is None
            and set(plan)-set(prep) == {'root_source_admission'}, 'Explicit root source admission required')
    for key, value in prep.items():
        if key not in ('default_off', 'dispatch_allowed', 'hold_reason', 'source_sha256'):
            require(plan[key] == value, 'Protected operation contract changed:'+key)
    require(all(plan['source_sha256'].get(p) == d for p,d in prep['source_sha256'].items()), 'Prepared sources changed')
    link = plan['root_source_admission']
    require(set(link) == {'path','sha256'} and plan['source_sha256'].get(link['path']) == link['sha256'],
            'Pinned root review required')


def owned_sources(plan):
    roots = [ROOT/'benchmarks/training_perf', ROOT/'benchmarks/gpu_setup', ROOT/'grpo_workstation_lab']
    actual = {}
    for name, module in sorted(sys.modules.items()):
        file = getattr(module, '__file__', None)
        if not isinstance(file, str): continue
        if (name, file) in (('torch.classes','_classes.py'), ('torch.ops','_ops.py')): continue
        path = Path(file).resolve()
        if path.suffix == '.pyc': path = path.with_suffix('.py')
        if any(path.is_relative_to(root) for root in roots):
            require(path.is_file(), 'Missing owned imported source:'+str(path))
            digest = sha(path)
            require(plan['source_sha256'].get(str(path)) == digest, 'Unpinned actual owned import:'+str(path))
            actual[name] = dict(path=str(path), sha256=digest)
    return actual


def qualify_fixture(plan, output):
    import numpy as np
    require(np.__version__ == plan['vendor_versions']['numpy'], 'Pinned NumPy version required')
    link = plan['fixture']; path = Path(link['path']); before = path.stat()
    require([before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns] == link['stat'], 'Frozen fixture identity changed')
    with path.open('rb') as stream:
        count = int.from_bytes(stream.read(8),'little'); header_raw = stream.read(count)
    require(count == link['header_bytes'] and hashlib.sha256(header_raw).hexdigest() == link['header_sha256'],
            'Fixture header changed')
    header = json.loads(header_raw); require(header == link['header'], 'Exact fixture coverage required')
    require(sha(link['metadata']['path']) == link['metadata']['sha256'], 'Fixture metadata changed')
    digest = sha(path)
    arrays = {}; end = 0; checks = {}
    for name, entry in sorted(header.items(), key=lambda row:row[1]['data_offsets'][0]):
        begin, stop = entry['data_offsets']; shape = entry['shape']
        require(entry['dtype'] == 'BF16' and begin == end and stop-begin == 2*math.prod(shape), 'Complete BF16 fixture layout required')
        value = np.memmap(path, mode='r', dtype='<u2', offset=8+count+begin, shape=tuple(shape)); arrays[name] = value; end = stop
        if name != 'mask':
            flat = value.reshape(-1); maximum = 0.
            for pos in range(0,len(flat),2**19):
                bits = np.asarray(flat[pos:pos+2**19]); require(not np.any((bits & 0x7f80) == 0x7f80), 'Nonfinite represented fixture:'+name)
                vals = (bits.astype(np.uint32)<<16).view(np.float32)
                maximum = max(maximum,float(np.max(np.abs(vals))))
            if name in ('query','key'): require(maximum <= POLICY['QK_bound'], 'Finite-mask omission domain exceeded:'+name)
            checks[name] = dict(finite=True, maximum_absolute_value=maximum)
    require(8+count+end == before.st_size, 'Fixture hidden tail/gap')
    mask = arrays['mask'][0,0]
    for row in range(N):
        require(not np.any(mask[row,:row+1]) and np.all(mask[row,row+1:] == 0xff7f), 'Canonical BF16 causal mask required')
    after = path.stat()
    require([after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns] == link['stat'], 'Fixture changed while qualifying')
    result = dict(status='ACTUAL_RETAINED_OPERATION_FIXTURE_QUALIFIED', path=str(path), sha256=digest,
        immutable_stat=link['stat'], header=header, checks=checks, causal_mask='positive zero lower/diagonal; BF16 min0xff7f upper',
        historical_training_source_owner_gap_retained=True, current_training_or_AV48_gradient_provenance=False)
    write(output/'fixture-qualification.json', result)
    del arrays, mask, value
    return result


def library(link, name):
    require(sha(link['path']) == link['sha256'], 'Native library changed')
    spec = importlib.util.spec_from_file_location(name,link['path'])
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    require(Path(module.__file__).resolve() == Path(link['path']).resolve(), 'Actual native library route differs')
    return module


def run(plan_path, output):
    began = time.monotonic(); budget = 150
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('QK operation150s')))
    signal.setitimer(signal.ITIMER_REAL,budget)
    plan = read(plan_path); contract(read(PREP),plan)
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == UUID and len(os.sched_getaffinity(0)) == 1, 'Exactly leased G1/oneCPU required')
    require(not output.exists(), 'Fresh operation directory required'); output.mkdir(); write(output/'executed-plan.json',plan)
    result = dict(completed=False, error=None, cases=[], numerical_status='UNEVALUATED', automatic_promotion=False,
                  full_attention_VJP_qualified=False, training_quality_qualified=False, controlled_whole_training_timing=False)
    flags=[]; previous=[]; torch=None; retained=[]; compiled={}; leases=[]; actual={}
    try:
        for path,digest in plan['source_sha256'].items(): require(sha(path) == digest, 'Frozen source changed:'+path)
        from e2b_actor_density_v1 import inherited_leases, LAB, sample
        from e2b_owner_snapshot_v2 import check_owners
        actual = owned_sources(plan); leases = inherited_leases((1,)); baseline = sample(LAB)
        require(all(row['type'] == 'G' for row in baseline['gpus'][1]['owners']), 'Foreign G1 compute owner before operation')
        baseline_used = baseline['gpus'][1]['memory_mib']
        def gate():
            snapshot,_ = check_owners(os.getpid(),(1,),baseline,output,graphics_exception=plan.get('graphics_session'))
            require(snapshot['gpus'][1]['memory_mib']-baseline_used <= 12288, 'GPU12GiB envelope exceeded')
            require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 <= 16*2**30, 'RAM16GiB envelope exceeded')
            require(time.monotonic()-began <= budget, 'Whole worker150s exceeded')
        result['fixture'] = qualify_fixture(plan,output)
        import numpy as np
        import torch as torch_module
        import triton
        import safetensors
        torch = torch_module
        from safetensors.torch import load_file, save_file
        from e2b_global_triangular_qk_kernel_resume_20261008_v1 import triangular_qk
        from e2b_global_triangular_qk_numerics_resume_20261008_v1 import summarize
        torch.set_num_threads(1); torch.set_num_interop_threads(1)
        require(torch.__version__ == plan['vendor_versions']['torch'] and triton.__version__ == plan['vendor_versions']['triton']
                and safetensors.__version__ == plan['vendor_versions']['safetensors'], 'Pinned framework versions required')
        require(torch.version.git_version == 'cf30153c4c131c8164ee7798e5022d810682e2cb' and torch.cuda.device_count() == 1
                and torch.cuda.get_device_capability(0) == (12,0), 'Pinned Torch/SM120 G1 required')
        torch.cuda.set_per_process_memory_fraction(11*2**30/torch.cuda.get_device_properties(0).total_memory)
        flags = [(torch.backends.cuda.matmul,'allow_tf32'),(torch.backends.cudnn,'allow_tf32'),
                 (torch.backends.cuda.matmul,'allow_bf16_reduced_precision_reduction'),(torch.backends.cuda.matmul,'allow_fp16_reduced_precision_reduction')]
        previous = [getattr(owner,name) for owner,name in flags]
        for owner,name in flags: setattr(owner,name,False)
        native_softmax = library(plan['native_library'],'e2b_softmax_backward')
        forward_softmax = library(plan['forward_library'],'e2b_softmax_resource_head_interleave_resume_20261008')
        stored = load_file(plan['fixture']['path'],device='cpu')
        q = torch.empty_strided((1,8,N,512),tuple(plan['fixture']['query_stride']),device='cuda',dtype=torch.bfloat16)
        q.copy_(stored['query']); k=stored['key'].cuda(); v=stored['value'].cuda(); mask=stored['mask'].cuda()
        go=stored['upstream_gradient'].cuda().transpose(1,2); del stored
        a=q[0]; b=k[0,0].T.unsqueeze(0).expand(8,512,N)
        require(list(q.stride()) == plan['fixture']['query_stride'] and list(b.stride()) == [0,1,512], 'Actual Q/K broadcast strides required')
        actual = owned_sources(plan)
        def native(): return torch.bmm(a,b)
        def candidate():
            y=torch.empty((8,N,N),device='cuda',dtype=torch.bfloat16)
            handle=triangular_qk[((N+63)//64,(N+63)//64,8)](a,k[0,0],y,N,*a.stride(),*k[0,0].stride(),num_warps=4,num_stages=2,enable_fp_fusion=False)
            compiled['handle']=handle
            return y
        def timing(function):
            for _ in range(POLICY['warmups']):
                y=function(); torch.cuda.synchronize(); del y
            samples=[]
            for _ in range(POLICY['repeats']):
                torch.cuda.synchronize(); start=time.perf_counter(); y=function(); torch.cuda.synchronize()
                samples.append((time.perf_counter()-start)*1000); del y
            return dict(samples_ms=samples,median_ms=sorted(samples)[1],full_output_allocation_included=True,
                        all_upper_positive_zero_stores_included=function is candidate, synchronized_wall_time=True)
        timings={'native':timing(native),'candidate':timing(candidate)}
        ratio=timings['candidate']['median_ms']/timings['native']['median_ms']; result.update(timing=timings,ratio_to_native=ratio)
        control=native(); selected=candidate(); torch.cuda.synchronize()
        require(bool(torch.isfinite(control).all()) and bool(torch.isfinite(selected).all()), 'Full dense QK outputs finite required')
        for row in range(0,N,64):
            rows=torch.arange(row,min(row+64,N),device='cuda')[:,None]; cols=torch.arange(N,device='cuda')[None,:]
            require(not bool(torch.any(selected[:,row:row+64].view(torch.int16)[:,cols>rows])), 'Candidate future entries must be positive BF16 zero')
        scores=control.unsqueeze(0)
        probability=forward_softmax.forward_recompute(scores,mask)
        dp=torch.bmm(go[0],v[0,0].T.unsqueeze(0).expand(8,512,N)).unsqueeze(0)
        dscore=native_softmax.backward_recompute(scores,mask,dp.contiguous())
        require(dscore.dtype == torch.bfloat16 and list(dscore.shape) == [1,8,N,N] and bool(torch.isfinite(dscore).all()), 'Represented native dScore contract differs')
        path=output/'native-incoming-dScore.safetensors'; save_file({'dScore':dscore.cpu().contiguous()},str(path))
        retained.append(dict(path=str(path),sha256=sha(path),bytes=path.stat().st_size,role='Fixed original-native BF16 incoming dScore from same represented Q/K/V/mask/gO'))
        result['incoming_gradient'] = dict(shape=list(dscore.shape),dtype=str(dscore.dtype),strides=list(dscore.stride()),
            equation='native.backward_recompute(native.bmm(Q,K^T), canonical_mask, native.bmm(gO,V^T))',
            forward_library=plan['forward_library'],backward_library=plan['native_library'],current_training_gradient=False,
            candidate_full_attention_VJP_not_assessed=True)
        del dscore,dp,probability,go,v,mask,scores
        for arm,value in (('native',control),('candidate',selected)):
            path=output/(arm+'-QK-BF16.npy'); np.save(path,value.cpu().view(torch.uint16).numpy(),allow_pickle=False)
            retained.append(dict(path=str(path),sha256=sha(path),bytes=path.stat().st_size,role=arm+' full8 BF16 QK output'))
        native_bits=np.load(output/'native-QK-BF16.npy',mmap_mode='r',allow_pickle=False)
        selected_bits=np.load(output/'candidate-QK-BF16.npy',mmap_mode='r',allow_pickle=False)
        del control,selected; torch.cuda.empty_cache(); gate()
        actual=owned_sources(plan)
        if ratio > POLICY['stop_slower_ratio']:
            result['numerical_status']='STOPPED_CLEARLY_SLOWER_NUMERICS_UNEVALUATED'
        else:
            result['numerical_status']='ALL8_CANDIDATE_ACTIVE_QK_STRICT_PASS'
            for head in POLICY['heads']:
                reference=torch.mm(a[head].double(),b[head].double())
                require(reference.dtype == torch.float64 and bool(torch.isfinite(reference).all()), 'Same represented fullD512 F64 QK reference required')
                path=output/('head'+str(head)+'-QK-reference64.npy'); np.save(path,reference.cpu().numpy(),allow_pickle=False); del reference
                retained.append(dict(path=str(path),sha256=sha(path),bytes=path.stat().st_size,role='Same represented full raw QK F64 reference head'+str(head)))
                ref=np.load(path,mmap_mode='r',allow_pickle=False)
                metrics={arm:summarize(ref,bits[head]) for arm,bits in (('native',native_bits),('candidate',selected_bits))}
                result['cases'].append(dict(head=head,metrics=metrics,native_candidate_BF16_mismatches_diagnostic=int(np.count_nonzero(native_bits[head]!=selected_bits[head]))))
                del ref; actual=owned_sources(plan); gate()
                if not metrics['candidate']['coordinate_and_each_row_gates_pass']:
                    result['numerical_status']='FIRST_CANDIDATE_STRICT_FAILURE_RETAINED'; break
        handle=compiled.pop('handle'); links={}
        for kind,data in (('ptx',handle.asm['ptx'].encode()),('cubin',handle.asm['cubin'])):
            path=output/('triangular64.'+kind); path.write_bytes(data); links[kind]=dict(path=str(path),sha256=sha(path),bytes=len(data))
        compiled.update(n_regs=handle.n_regs,n_spills=handle.n_spills,shared=getattr(handle.metadata,'shared',None),artifacts=links,
                        BM=64,BN=64,BK=64,D=512,num_warps=4,num_stages=2,enable_fp_fusion=False)
        require(sum(row['bytes'] for row in retained)+sum(row['bytes'] for row in links.values()) <= 6*2**30, 'Retained6GiB disk envelope exceeded')
        result.update(completed=True,compiled_kernel=compiled,retained_arrays=retained,actual_owned_sources=owned_sources(plan),
            actual_operand_contract=dict(Q_shape=list(a.shape),Q_stride=list(a.stride()),K_transposed_shape=list(b.shape),K_transposed_stride=list(b.stride())),
            full8_numerical_coverage=len(result['cases']) == 8, native_reference_failures_are_diagnostic=True,
            historical_training_source_owner_gap_retained=True, exact_native_BF16_hash_is_not_an_accuracy_gate=True)
    except BaseException as error:
        result['error']=dict(type=type(error).__name__,message=str(error)); raise
    finally:
        for (owner,name),value in zip(flags,previous): setattr(owner,name,value)
        signal.setitimer(signal.ITIMER_REAL,0)
        result.update(schema='e2b_global_triangular_QK_operation_v1',worker_sha256=sha(__file__),plan_sha256=sha(plan_path),
            UUID=UUID,physical_GPU=1,CPU_affinity=sorted(os.sched_getaffinity(0)),inherited_leases=list(leases),
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,worker_seconds=time.monotonic()-began,
            precision_flags_restored=all(getattr(owner,name)==value for (owner,name),value in zip(flags,previous)),
            peak_allocated_bytes=torch.cuda.max_memory_allocated() if torch else 0,
            peak_reserved_bytes=torch.cuda.max_memory_reserved() if torch else 0,
            torch_threads=torch.get_num_threads() if torch else None, torch_interop_threads=torch.get_num_interop_threads() if torch else None)
        write(output/'operation-result.json',result)


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path); parser.add_argument('--output',type=Path); args=parser.parse_args()
    if not args.run: print('{"dispatch_allowed":false,"GPU_framework_calls":0}'); return
    require(args.plan and args.output,'Exact admitted plan/fresh output required'); run(args.plan,args.output)


if __name__ == '__main__': main()
