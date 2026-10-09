"""Held q59/q58 same-input native versus exact raw-decode original BF16 input-VJP diagnostic."""
import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time

HERE=Path(__file__).resolve().parent
PREFIX='sft31-current-raw-q59-localization-resume-20261010-'
PREP=HERE/(PREFIX+'common-input-VJP-preparation-v2.json')
AP=HERE/(PREFIX+'common-input-VJP-admitted-plan-v2.json')
TARGETS=('text_model.layers.59.self_attn.q_proj','text_model.layers.58.self_attn.q_proj')

def require(ok,message):
    if not ok:raise ValueError(message)
def read(path):return json.loads(Path(path).read_text())
def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def pinned(item):
    p=Path(item['path']);require(p.stat().st_size==item['bytes'] and sha(p)==item['sha256'],'Pinned source/fixture changed: '+str(p))
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def checkpoint_guard(identity):
    stat=Path(identity['path']).stat()
    require([stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns]==identity['stat'],'Immutable original checkpoint identity')

def admission(path):
    require(Path(path).resolve()==AP,'Exact root common-input VJP AP')
    prep,plan=read(PREP),read(path)
    require(set(plan)==set(prep)|{'root_source_admission','fixture_join'} and prep['default_off'] and not prep['dispatch_allowed']
            and not plan['default_off'] and plan['dispatch_allowed'],'Explicit root diagnostic admission')
    require(all(plan[k]==v for k,v in prep.items() if k not in ('default_off','dispatch_allowed')),'Protected sources/policy/cost')
    for item in plan['sources']:pinned(item)
    pinned(plan['root_source_admission'])
    source_review=read(plan['root_source_admission']['path'])
    require(source_review['source_review_passed'] is True and source_review['reviewed_worker_sha256']==sha(__file__),
            'Actual independent worker source review')
    join=plan['fixture_join']
    require(set(join)=={'closed_capture_review','outer_receipt','controller_AP','metadata'},'Only actual closed native fixture join')
    for item in join.values():pinned(item)
    review=read(join['closed_capture_review']['path']);metadata=read(join['metadata']['path']);controller=read(join['controller_AP']['path'])
    outer=read(join['outer_receipt']['path']);command=outer['command']
    require(outer['exit_code']==0 and review['status']=='CLOSED_NATIVE_Q59_Q58_FIXTURE_ELIGIBLE'
            and command[1]==plan['native_fixture_worker']['path']
            and command[command.index('--plan')+1]==join['controller_AP']['path'],
            'Actual active native V2 entry/AP closure, not historical registry membership')
    require(all(review['gates'][name] is True for name in plan['capture_required_gates']), 'Actual source/lease/initial/update/observer fixture gates')
    require(review['metadata']==join['metadata'] and review['outer_receipt']==join['outer_receipt']
            and review['controller_AP']==join['controller_AP'],'Exact closed review joins actual files')
    require(controller['checkpoint_identity']==plan['checkpoint_identity'] and controller['endpoint_updates']=={'control':1}
            and controller['diagnostic_only'] is True
            and controller['source_sha256'][plan['native_fixture_worker']['path']]==plan['native_fixture_worker']['sha256'],
            'Original source/checkpoint/native warmup-reset-update1 controller')
    require(metadata['completed'] and metadata['observers_restored'] and metadata['rank']==3 and metadata['mode']=='control'
            and metadata['schema']=='original_q59_q58_projection_observation_v1'
            and metadata['step']['repetition']==1 and metadata['step']['batch_index']==0
            and metadata['step']['global_target_tokens']==417 and metadata['step']['batch_sha256']==plan['batch_sha256'],
            'Exact original first productive native context')
    require(set(metadata['records'])=={name+':'+str(part) for name in TARGETS for part in (0,1)},'All four original projection/chunk records')
    require(review['payload']==metadata['payload'],'Actual payload pin in closed review')
    pinned(metadata['payload'])
    flags=review['operation_flags'];require(set(flags)==set(plan['flag_names']) and all(type(v) is bool for v in flags.values())
            and flags['allow_bf16_reduced_precision_reduction'] is False,'Original BF16 reduction and declared source/runtime flags')
    pinned(review['operation_flag_evidence'])
    require(review['operation_flag_scope'] in ('observed_runtime','pinned_source_contract'),'Honest flag evidence scope')
    checkpoint_guard(plan['checkpoint_identity'])
    return plan,metadata,review

def represented_digest(value,torch):
    cpu=value.detach().to('cpu').contiguous()
    return hashlib.sha256(cpu.view(torch.uint8).numpy().tobytes()).hexdigest()

def storage_elements(meta):
    shape,stride=meta['shape'],meta['stride'];offset=meta['storage_offset']
    require(len(shape)==len(stride) and all(type(x) is int and x>0 for x in shape)
            and all(type(x) is int and x>=0 for x in stride) and type(offset) is int and offset>=0,'Recorded nonempty layout/offset')
    extent=1
    for step,dim in sorted((step,dim) for step,dim in zip(stride,shape) if dim>1):
        require(step>=extent,'Nonoverlapping captured storage required');extent+=step*(dim-1)
    count=offset+1+sum((dim-1)*step for dim,step in zip(shape,stride))
    require(count*2<=384*2**20,'Per-boundary384MiB actual strided allocation cap')
    return count

def restore(torch,cpu,meta):
    require(meta['dtype']=='torch.bfloat16' and cpu.dtype==torch.bfloat16 and list(cpu.shape)==meta['shape']
            and represented_digest(cpu,torch)==meta['represented_sha256'],'Original represented BF16 values')
    storage=torch.empty(storage_elements(meta),dtype=torch.bfloat16,device='cuda:0')
    value=storage.as_strided(meta['shape'],meta['stride'],meta['storage_offset']);value.copy_(cpu)
    require(list(value.stride())==meta['stride'] and value.storage_offset()==meta['storage_offset']
            and represented_digest(value,torch)==meta['represented_sha256'],'Exact source strides/storage offset/represented bytes')
    return value

def original_vjp(grad_output,weight):
    grad_input=grad_output.reshape(-1,weight.shape[0]).matmul(weight)
    return grad_input.reshape(*grad_output.shape[:-1],weight.shape[1])

def metrics(torch,actual,reference):
    require(actual.dtype==reference.dtype==torch.bfloat16 and actual.shape==reference.shape,'Same full BF16 gradient geometry')
    x,r=actual.float().reshape(-1,actual.shape[-1]),reference.float().reshape(-1,reference.shape[-1])
    require(bool(torch.isfinite(x).all()) and bool(torch.isfinite(r).all()),'Finite paired/replay gradients')
    error=(x-r).abs();rms=r.square().mean().sqrt()
    ulp=torch.exp2(torch.floor(torch.log2(r.abs())).clamp_min(-126)-7)
    limit=1.5*ulp+1e-6*rms
    row_rms=r.square().mean(-1).sqrt();row_error=(x-r).square().mean(-1).sqrt()
    bad=error>limit;row_bad=row_error>.0045*row_rms+1e-6*rms
    coords=torch.nonzero(bad)[:32].to('cpu').tolist()
    return dict(passed=not bool(bad.any()) and not bool(row_bad.any()),finite=True,
        max_abs=float(error.max()),relative_L2=float((x-r).norm()/r.norm()) if bool(r.norm()) else None,
        coordinate_failures=int(bad.sum()),row_failures=int(row_bad.sum()),first32_coordinate_outliers=coords,
        exact_storage_equal_diagnostic=bool(torch.equal(actual.contiguous().view(torch.uint8),reference.contiguous().view(torch.uint8))),
        scope='Existing same-arithmetic1.5BF16ULP+1e-6RMS coordinate/.0045rowRMS+1e-6RMS row budget; FP32 summaries only. No absolute reference.')

def run_projection(torch,safe_open,decoder,fixture,metadata,plan,name,row):
    first=metadata['records'][name+':0'];spec=first['spec'];n=16384 if '.59.' in name else 8192;k=5376
    require(tuple(spec['shape'])==(n,k) and spec['path']==plan['checkpoint_identity']['path']
            and spec['checkpoint_stat']==plan['checkpoint_identity']['stat'],'Actual original projection spec/checkpoint')
    require(first['W_witness_record']==name+':0','Original first W witness')
    native_W=restore(torch,fixture[name+':0|W'],first['tensors']['W'])
    require(tuple(native_W.shape)==(n,k),'Original full represented W shape')
    checkpoint_guard(plan['checkpoint_identity'])
    with safe_open(plan['checkpoint_identity']['path'],framework='pt',device='cpu') as reader:
        q=reader.get_tensor(spec['stem']+'.weight_packed').to('cuda:0')
        scales=reader.get_tensor(spec['stem']+'.weight_scale').to('cuda:0')
    checkpoint_guard(plan['checkpoint_identity'])
    require(q.dtype==torch.int32 and tuple(q.shape)==(n,k//8) and q.is_contiguous()
            and scales.dtype==torch.bfloat16 and tuple(scales.shape)==(n,k//32) and scales.is_contiguous(),'Original-axis raw group32 packed/scales')
    raw_W=decoder.decode_weight(q,scales)
    require(raw_W.dtype==torch.bfloat16 and tuple(raw_W.shape)==(n,k) and raw_W.is_contiguous(),'Unchanged exact-BF16 raw decoder output')
    row.update(full_W_byte_equal=bool(torch.equal(raw_W.view(torch.uint8),native_W.contiguous().view(torch.uint8))),
        retained_W_SHA256=first['tensors']['W']['represented_sha256'],raw_W_SHA256=represented_digest(raw_W,torch),
        native_W_layout=dict(shape=list(native_W.shape),stride=list(native_W.stride()),storage_offset=native_W.storage_offset()),
        raw_W_layout=dict(shape=list(raw_W.shape),stride=list(raw_W.stride()),storage_offset=raw_W.storage_offset()),chunks=[])
    require(row['full_W_byte_equal'] and row['raw_W_SHA256']==row['retained_W_SHA256'],'Complete represented W equality before any VJP')
    for part,rows in ((0,1024),(1,201)):
        record_id=name+':'+str(part);record=metadata['records'][record_id];m=record['tensors']['gO_base']
        require(record['backward_completed'] and record['W_witness_record']==name+':0' and record['row_range']==([0,1024] if part==0 else [1024,1225])
                and m['shape']==[1,rows,n] and record['tensors']['gI_base']['shape']==[1,rows,k],'Actual original chunk/full incoming/captured gradient')
        incoming=restore(torch,fixture[record_id+'|gO_base'],m)
        captured=fixture[record_id+'|gI_base'].to('cuda:0')
        require(represented_digest(captured,torch)==record['tensors']['gI_base']['represented_sha256'],'Original captured native gI bytes')
        before=(incoming._version,native_W._version,raw_W._version)
        native1=original_vjp(incoming,native_W);native2=original_vjp(incoming,native_W)
        raw1=original_vjp(incoming,raw_W);raw2=original_vjp(incoming,raw_W)
        require(before==(incoming._version,native_W._version,raw_W._version),'Common input and both weights remain unmodified')
        result=dict(part=part,row_range=record['row_range'],original_incoming_layout=m,
            native_repeat=metrics(torch,native2,native1),raw_repeat=metrics(torch,raw2,raw1),
            same_input_paired=metrics(torch,raw1,native1),captured_native_replay=metrics(torch,native1,captured),
            full_VJP_calls=4,captured_replay_scope='Same represented original gO; first captured W layout reused for both chunks. '
                'Second source W layout and captured CUBLAS configuration unknown. Replay difference alone cannot implicate raw decode; '
                'compare native repeat and common-input pair.',
            B_gradient_scope='Metadata only: perchunk gB=gO_B.reshape(-1,out).T@h.reshape(-1,32); incoming already includes original scaling. '
                'No B contraction here. q59 frozen input VJP cannot directly cause its already-present B-gradient difference.')
        row['chunks'].append(result)
        del incoming,captured,native1,native2,raw1,raw2
    del native_W,raw_W,q,scales

def run(plan_path, output):
    started = time.monotonic()
    done = threading.Event()
    threading.Thread(target=lambda: (done.wait(90) or os._exit(124)), daemon=True).start()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Whole common-input VJP90s')))
    signal.alarm(90)
    report = dict(status='FAILED_COMMON_INPUT_VJP_SETUP_OR_OPERATION', numerical_qualified=False,
                  training_quality_qualified=False, performance_promotion=False, cases=[])
    torch, original_flags, initial = None, None, None
    fixture, reference = None, None
    primary_exception = None
    try:
        plan, metadata, closed_review = admission(plan_path)
        from e2b_actor_density_v1 import inherited_leases
        report['observed_lease_FDs'] = inherited_leases((3,))
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == plan['GPU']['UUID'], 'Exact inherited GPU3 lease')
        require(os.environ.get('CUBLAS_WORKSPACE_CONFIG') == plan['inherited_CUBLAS_WORKSPACE_CONFIG'],
                'Required unchanged replay CUBLAS configuration; capture value remains unknown')
        import torch
        import pynvml
        from safetensors.torch import load_file
        from safetensors import safe_open
        require(torch.version.git_version == plan['Torch_git'] and torch.__version__ == plan['Torch_version']
                and torch.version.cuda == plan['CUDA_version'], 'Pinned installed Torch/CUDA')
        torch.set_num_threads(1)
        props = torch.cuda.get_device_properties(0)
        require(str(props.uuid).lower().removeprefix('gpu-') == plan['GPU']['UUID'].lower().removeprefix('gpu-')
                and [props.major, props.minor] == plan['GPU']['capability'], 'Actual original GPU capability')
        original_flags = (torch.are_deterministic_algorithms_enabled(),
                          torch.is_deterministic_algorithms_warn_only_enabled(),
                          torch.backends.cuda.matmul.allow_tf32,
                          torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                          torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction)
        flags=closed_review['operation_flags']
        torch.use_deterministic_algorithms(flags['deterministic_algorithms'],warn_only=flags['deterministic_warn_only'])
        torch.backends.cuda.matmul.allow_tf32=flags['allow_tf32']
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=flags['allow_bf16_reduced_precision_reduction']
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=flags['allow_fp16_reduced_precision_reduction']
        report['operation_flags']=flags;report['operation_flag_scope']=closed_review['operation_flag_scope']
        initial = torch.cuda.memory_allocated()
        pynvml.nvmlInit(); handle = pynvml.nvmlDeviceGetHandleByUUID(plan['GPU']['UUID'])
        board_initial = pynvml.nvmlDeviceGetMemoryInfo(handle).used
        def guard():
            while not done.wait(0.05):
                rss = int(Path('/proc/self/statm').read_text().split()[1]) * os.sysconf('SC_PAGE_SIZE')
                if (rss > 4 * 2**30 or torch.cuda.memory_allocated() > 3 * 2**30
                        or pynvml.nvmlDeviceGetMemoryInfo(handle).used - board_initial > 4 * 2**30):
                    os._exit(125)
        threading.Thread(target=guard, daemon=True).start()
        decoder=load(plan['decode_source']['path'],'held_original_axis_q59_decode')
        require(decoder.triton.__version__==plan['Triton_version'],'Pinned unchanged original raw decoder')
        fixture=load_file(metadata['payload']['path'],device='cpu')
        for name in TARGETS:
            row=dict(name=name,chunks=[]);report['cases'].append(row)
            run_projection(torch,safe_open,decoder,fixture,metadata,plan,name,row)
            gc.collect();torch.cuda.synchronize()
        fixture=None
        report.update(status='COMMON_INPUT_REPRESENTATION_AND_VJP_DIAGNOSTIC_COMPLETE_ALL_QUALIFICATION_HELD',
            full_VJP_calls=sum(chunk['full_VJP_calls'] for case in report['cases'] for chunk in case['chunks']),
            paired_replay_diagnostic_passed=all(chunk[key]['passed'] for case in report['cases'] for chunk in case['chunks']
                for key in ('native_repeat','raw_repeat','same_input_paired')),
            captured_native_replay_passed=all(chunk['captured_native_replay']['passed'] for case in report['cases'] for chunk in case['chunks']),
            peak_allocator_bytes=torch.cuda.max_memory_allocated(),new_reference_contractions=0,new_FP64_contractions=0,
            scope='Same-input representation/original-BF16-matmul localization only; absolute accuracy, native/raw whole-model quality causality and performance remain held.')
    except BaseException as error:
        report['primary_error'] = type(error).__name__ + ': ' + str(error)
        # Store scalar cause and clear traceback before allocator cleanup; no live failing tensor frames.
        error.__traceback__ = None
        error.__context__ = None
        error.__cause__ = None
        primary_exception = error
    finally:
        report['secondary_cleanup_errors'] = []
        try:
            try:
                if original_flags is not None:
                    torch.use_deterministic_algorithms(original_flags[0], warn_only=original_flags[1])
                    torch.backends.cuda.matmul.allow_tf32 = original_flags[2]
                    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = original_flags[3]
                    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = original_flags[4]
                    report['flags_restored'] = (torch.are_deterministic_algorithms_enabled(),
                        torch.is_deterministic_algorithms_warn_only_enabled(), torch.backends.cuda.matmul.allow_tf32,
                        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction) == original_flags
            except BaseException as error:
                report['flags_restored'] = False
                report['secondary_cleanup_errors'].append('flag_restore: ' + type(error).__name__ + ': ' + str(error))
            try:
                if torch is not None and torch.cuda.is_initialized():
                    fixture, reference = None, None
                    gc.collect(); torch.cuda.synchronize()
                    torch._C._cuda_clearCublasWorkspaces(); torch.cuda.empty_cache()
                    report.update(initial_allocator_bytes=initial, final_allocator_bytes=torch.cuda.memory_allocated())
                    report['owned_allocator_cleanup_pass'] = initial is not None and report['final_allocator_bytes'] == initial
            except BaseException as error:
                report['owned_allocator_cleanup_pass'] = False
                report['secondary_cleanup_errors'].append('CUDA_cleanup: ' + type(error).__name__ + ': ' + str(error))
            report['whole_worker_seconds'] = time.monotonic() - started
            try:
                output.mkdir(exist_ok=False)
                encoded = json.dumps(report, indent=2, allow_nan=False) + '\n'
                require(len(encoded.encode()) <= 2**20, 'Bounded1MiB scalar diagnostic report')
                (output / 'common-input-VJP.json').write_text(encoded)
            except BaseException as error:
                report['secondary_cleanup_errors'].append('report_write: ' + type(error).__name__ + ': ' + str(error))
                try:
                    print(json.dumps(dict(primary_error=report.get('primary_error'),
                                          secondary_cleanup_errors=report['secondary_cleanup_errors'],
                                          receipt_written=False)), file=sys.stderr)
                except BaseException:
                    pass
        finally:
            done.set(); signal.alarm(0)
    if primary_exception is not None:
        raise primary_exception from None
    require(not report['secondary_cleanup_errors'], 'Localization cleanup/report failure: '
            + '; '.join(report['secondary_cleanup_errors']))
    require(report.get('owned_allocator_cleanup_pass') and report.get('flags_restored'),
            'Localization setup/operation/cleanup complete; no numerical promotion')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if not args.run:print('{"default_off":true,"framework_GPU_array_calls":0}')
    else:
        require(args.plan==AP and args.output,'Exact held common-input diagnostic')
        run(args.plan,args.output)
