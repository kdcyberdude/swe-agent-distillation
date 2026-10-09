"""Held short warmed actual q58 BF16 cuBLAS shape reference; no training or hardware-limit promotion."""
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
PREFIX='sft31-q58-actual-shape-compute-calibration-resume-20261010-'
PREP=HERE/(PREFIX+'v1.json')
AP=HERE/(PREFIX+'admitted-plan-v1.json')
COMMON=HERE/'sft31-current-raw-q59-localization-resume-20261010-common-input-VJP-preparation-v2.py'
RECORD='text_model.layers.58.self_attn.q_proj:0'
FLOPS=90194313216

def require(ok,message):
    if not ok:raise ValueError(message)

def read(path):return json.loads(Path(path).read_text())

def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def pinned(item):
    p=Path(item['path']);require(p.stat().st_size==item['bytes'] and sha(p)==item['sha256'],'Pinned source/fixture changed: '+str(p))

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def admission(path):
    require(Path(path).resolve()==AP,'Exact root q58 shape calibration AP')
    prep,plan=read(PREP),read(path)
    require(set(plan)==set(prep)|{'root_source_admission'} and prep['default_off'] and not prep['dispatch_allowed']
            and not plan['default_off'] and plan['dispatch_allowed'],'Explicit bounded diagnostic admission')
    require(all(plan[k]==v for k,v in prep.items() if k not in ('default_off','dispatch_allowed')),'Protected actual shape/input/policy/cost')
    for item in plan['sources']:pinned(item)
    pinned(plan['root_source_admission']);review=read(plan['root_source_admission']['path'])
    require(review['source_review_passed'] and review['reviewed_worker_sha256']==sha(__file__),'Exact independent source review')
    for item in plan['fixture_join'].values():pinned(item)
    metadata=read(plan['fixture_join']['metadata']['path']);pinned(metadata['payload'])
    closed=read(plan['fixture_join']['eligible_capture_review']['path'])
    require(closed['status']=='CLOSED_NATIVE_Q59_Q58_FIXTURE_ELIGIBLE' and all(closed['gates'].values())
            and closed['metadata']==plan['fixture_join']['metadata'],'Actual source/lease/initial/update/observer capture gate')
    prior=read(plan['fixture_join']['common_VJP_result']['path'])
    require(read(plan['fixture_join']['common_VJP_receipt']['path'])['exit_code']==0 and prior['flags_restored']
            and prior['owned_allocator_cleanup_pass'] and prior['paired_replay_diagnostic_passed']
            and prior['captured_native_replay_passed'],'Actual same-input replay prerequisite')
    require(metadata['rank']==3 and metadata['mode']=='control' and metadata['completed'] and metadata['observers_restored'],
            'Actual original GPU3 native fixture')
    record=metadata['records'][RECORD]
    require(record['tensors']==plan['actual_record']['tensors'] and record['spec']==plan['actual_record']['spec']
            and record['row_range']==[0,1024] and record['backward_completed'],'Exact actual q58 first chunk')
    require(plan['FLOPs_per_call']==2*1024*8192*5376==FLOPS and plan['operation_flags']==closed['operation_flags']
            and not any(plan['operation_flags'].values()) and plan['batch_count']==3 and plan['target_batch_ms']==1000
            and plan['max_repeats_each_batch']==2048,'Protected original math/False5/calibration bounds')
    return plan,metadata


def snapshot(nvml,handle):
    row={'scope':'Instantaneous board snapshot outside CUDA-event interval; not integrated kernel power or clock.'}
    calls={'SM_clock_MHz':lambda:nvml.nvmlDeviceGetClockInfo(handle,nvml.NVML_CLOCK_SM),
           'memory_clock_MHz':lambda:nvml.nvmlDeviceGetClockInfo(handle,nvml.NVML_CLOCK_MEM),
           'temperature_C':lambda:nvml.nvmlDeviceGetTemperature(handle,nvml.NVML_TEMPERATURE_GPU),
           'board_power_mW':lambda:nvml.nvmlDeviceGetPowerUsage(handle),
           'board_energy_mJ':lambda:nvml.nvmlDeviceGetTotalEnergyConsumption(handle)}
    for name,call in calls.items():
        try:row[name]=call()
        except Exception as error:row[name]=None;row[name+'_unknown_reason']=type(error).__name__+': '+str(error)
    row['host_monotonic_ns']=time.monotonic_ns();return row


def calibrate(torch,nvml,handle,common,fixture,metadata,plan,report):
    record=metadata['records'][RECORD]
    incoming=common.restore(torch,fixture['gO_base'],record['tensors']['gO_base'])
    weight=common.restore(torch,fixture['W'],record['tensors']['W'])
    captured=fixture['gI_base'].to('cuda:0')
    require(tuple(incoming.shape)==(1,1024,8192) and tuple(weight.shape)==(8192,5376)
            and common.represented_digest(captured,torch)==record['tensors']['gI_base']['represented_sha256'],'Actual original shape/captured native gI')
    identity=(incoming._version,weight._version)
    # Exactly two warmups. The second supplies an event estimate for repeat-count selection.
    warm1=common.original_vjp(incoming,weight);torch.cuda.synchronize()
    report['captured_native_replay']=common.metrics(torch,warm1,captured)
    require(report['captured_native_replay']['passed'],'Unchanged same-arithmetic actual native-gI replay gate')
    start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    start.record();warm2=common.original_vjp(incoming,weight);end.record();end.synchronize()
    warm_ms=float(start.elapsed_time(end));report['warmup_repeat']=common.metrics(torch,warm2,warm1)
    require(report['warmup_repeat']['passed'] and warm_ms>0,'Finite repeatable original warm shape')
    repeats=min(plan['max_repeats_each_batch'],max(1,round(plan['target_batch_ms']/warm_ms)))
    report.update(warmup_calls=2,warmup_second_event_ms=warm_ms,repeats_each_batch=repeats,batches=[])
    del warm2
    for batch in range(plan['batch_count']):
        before=snapshot(nvml,handle);torch.cuda.synchronize()
        began=time.monotonic();start.record()
        for _ in range(repeats):result=common.original_vjp(incoming,weight)
        end.record();dispatch_ended=time.monotonic();end.synchronize();finished=time.monotonic()
        event_ms=float(start.elapsed_time(end));after=snapshot(nvml,handle)
        # Exclude this finite/regression check and NVML calls from event interval.
        paired=common.metrics(torch,result,warm1);require(paired['passed'],'Original repeated cuBLAS regression')
        require(identity==(incoming._version,weight._version),'Actual retained operands unmodified')
        seconds=event_ms/1000;rate=repeats*FLOPS/seconds/1e12
        e0,e1=before['board_energy_mJ'],after['board_energy_mJ']
        row=dict(batch=batch,repeats=repeats,event_ms=event_ms,event_ms_per_call=event_ms/repeats,
            host_dispatch_seconds=dispatch_ended-began,host_completion_wall_seconds=finished-began,
            host_after_dispatch_wait_seconds=finished-dispatch_ended,host_wall_minus_event_seconds=(finished-began)-seconds,
            dispatch_idle_gap_seconds=None,dispatch_gap_scope='CUDA events include any GPU stream idle gaps. Host enqueue/wait spans are measured; no per-kernel activity trace or common host/device clock proves idle-gap attribution.',
            TFLOPs_per_second=rate,dense_BF16_nominal_phase_fraction=rate/165.2,
            logical_operand_output_min_bytes_per_call=plan['logical_bytes_per_call'],
            logical_byte_rate_GB_per_second=repeats*plan['logical_bytes_per_call']/seconds/1e9,
            byte_scope='Source logical gO read plus W read plus gI write minimum per call; not measured DRAM traffic. Cache reuse, rereads and algorithm workspace unknown.',
            snapshot_before=before,snapshot_after=after,
            board_energy_delta_J=(e1-e0)/1000 if e0 is not None and e1 is not None and e1>=e0 else None,
            energy_scope='Board counter between outside-event snapshots includes host/synchronization/snapshot overhead; separate from event compute timing.',
            regression=paired,timing_scope='Short warmed regular cuBLAS original BF16 shape, restore excluded, allocation/dispatch included. No CUDA graph/kernel fusion.')
        report['batches'].append(row);del result
    report['all_operands_unchanged']=identity==(incoming._version,weight._version)
    del incoming,weight,captured,warm1,start,end

def run(plan_path, output):
    started = time.monotonic()
    done = threading.Event()
    threading.Thread(target=lambda: (done.wait(45) or os._exit(124)), daemon=True).start()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Whole q58 shape45s')))
    signal.alarm(45)
    report = dict(status='FAILED_SHORT_Q58_SHAPE_SETUP_OR_OPERATION', numerical_qualified=False,
                  training_quality_qualified=False, performance_promotion=False, batches=[])
    torch, original_flags, initial = None, None, None
    fixture = None
    primary_exception = None
    try:
        plan, metadata = admission(plan_path)
        from e2b_actor_density_v1 import inherited_leases
        report['observed_lease_FDs'] = inherited_leases((3,))
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == plan['GPU']['UUID'], 'Exact inherited GPU3 lease')
        require(os.environ.get('CUBLAS_WORKSPACE_CONFIG') == plan['inherited_CUBLAS_WORKSPACE_CONFIG'],
                'Required unchanged replay CUBLAS configuration; capture value remains unknown')
        import torch
        import pynvml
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
        flags=plan['operation_flags']
        torch.use_deterministic_algorithms(flags['deterministic_algorithms'],warn_only=flags['deterministic_warn_only'])
        torch.backends.cuda.matmul.allow_tf32=flags['allow_tf32']
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=flags['allow_bf16_reduced_precision_reduction']
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=flags['allow_fp16_reduced_precision_reduction']
        report['operation_flags']=flags;report['operation_flag_scope']='pinned_source_contract'
        initial = torch.cuda.memory_allocated()
        pynvml.nvmlInit(); handle = pynvml.nvmlDeviceGetHandleByUUID(plan['GPU']['UUID'])
        board_initial = pynvml.nvmlDeviceGetMemoryInfo(handle).used
        def guard():
            while not done.wait(0.05):
                rss = int(Path('/proc/self/statm').read_text().split()[1]) * os.sysconf('SC_PAGE_SIZE')
                if (rss > 2 * 2**30 or torch.cuda.memory_allocated() > 1 * 2**30
                        or pynvml.nvmlDeviceGetMemoryInfo(handle).used - board_initial > 2 * 2**30):
                    os._exit(125)
        threading.Thread(target=guard, daemon=True).start()
        common=load(COMMON,'frozen_actual_q58_original_vjp_helpers')
        with safe_open(metadata['payload']['path'],framework='pt',device='cpu') as reader:
            fixture={name:reader.get_tensor(RECORD+'|'+name) for name in ('W','gO_base','gI_base')}
        calibrate(torch,pynvml,handle,common,fixture,metadata,plan,report)
        fixture=None
        report.update(status='SHORT_WARMED_Q58_SHAPE_REFERENCE_COMPLETE_ALL_PROMOTION_HELD',
            peak_allocator_bytes=torch.cuda.max_memory_allocated(),new_reference_contractions=0,new_FP64_contractions=0,
            FLOPs_per_call=FLOPS,nominal_dense_BF16_TFLOPs=165.2,
            scope='Three short warmed actual cuBLAS batches: shape-local achieved reference only. Not full-training MFU, token throughput, sustainable two-hour bound or physics ceiling.')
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
                    fixture = None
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
                require(len(encoded.encode()) <= 512*2**10, 'Bounded512KiB scalar diagnostic report')
                (output / 'q58-shape-calibration.json').write_text(encoded)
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
        require(args.plan==AP and args.output,'Exact bounded short-shape diagnostic')
        run(args.plan,args.output)
