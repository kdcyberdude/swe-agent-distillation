"""Default-off CUDA-graph retained global operation; imports frameworks only after admission."""
import argparse
import gc
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import sys
import threading
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREFIX='sft31-current-attention-CUDA-graph-resume-20261010-'
CORE=HERE/'sft31-current-attention-centered-BF16-training-resume-20261010-candidate-v1.py'
RETAINED=HERE/'sft31-current-attention-centered-BF16-global-resume-20261010-worker-v1.py'
CANDIDATE=HERE/(PREFIX+'candidate-v2.py')
_retained_failed_graph_owners=[]

def require(ok,message):
    if not ok:
        raise ValueError(message)

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()

def pinned(item):
    require(Path(item['path']).stat().st_size==item['bytes'] and sha(item['path'])==item['sha256'], 'Exact source/metadata pin')

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def admission(path,output):
    plan=json.loads(path.read_text());card=plan['GPU']['index']
    require(card in (0,3) and path.resolve()==HERE/(PREFIX+f'admitted-gpu{card}-v2.json'), 'Private AP/card namespace')
    prep=json.loads((HERE/(PREFIX+f'prepare-gpu{card}-v2.json')).read_text())
    require(prep['default_off'] and not prep['dispatch_allowed'] and not plan['default_off'] and plan['dispatch_allowed']
        and set(plan)==set(prep)|{'root_source_admission'}
        and all(plan[k]==v for k,v in prep.items() if k not in ('default_off','dispatch_allowed')), 'Protected graph preparation')
    require(output.resolve()==ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/plan['job_label']/'worker', 'Exact output/job namespace')
    require(plan['CUBLAS_WORKSPACE_CONFIG']==':4096:8' and plan['full_diagnostic_operations']==2
        and plan['setup_complete_operations']==2 and plan['graph_replay_API_calls']==2
        and plan['metadata'].keys()=={'global'}, 'Exact single control/replay plus setup contract')
    for path,digest in plan['source_sha256'].items():
        require(Path(path).stat().st_size<=16*2**20 and sha(path)==digest,'Actual immutable source/metadata pin: '+path)
    review=plan['root_source_admission'];pinned(review)
    root=json.loads(Path(review['path']).read_text())
    require(root['source_review_passed'] and root['reviewed_source_sha256']==plan['source_sha256'], 'Actual root graph source review')
    original=json.loads(Path(plan['original_reference_AP']['path']).read_text())
    producer=json.loads(Path(plan['retained_reference_producer']['path']).read_text())
    require(original['capture_join']['metadata']['global']==plan['metadata']['global']
        and original['numerical_policy']==plan['reference_numerical_policy'], 'Same represented input/math/reference contract')
    require(producer['owned_allocator_cleanup_pass'] and producer['numerical_qualified'] is False
        and next(c['reference'] for c in producer['cases'] if c['kind']=='global')==plan['retained_references']['global'], 'Same retained independent reference and historical holds')
    provenance=json.loads(Path(plan['capture_provenance']['path']).read_text())
    require(provenance['capture_provenance_passed'] and provenance['root_capture_review_eligible'], 'Actual original capture closure')
    return plan

def profile_summary(profile,trace):
    # Reuse kernel aggregation only with exact graph marker and async-scope seams.
    source=inspect.getsource(profile.summarize)
    seams=(
        ("('attention_forward','attention_backward')", "('graph_replay_forward_total','graph_replay_backward_total')"),
        ("One synchronized host span and intersected kernel/copy union; uncovered time is not fully attributed CPU work or hardware idle.",
         "Asynchronous CPU enqueue marker intersection only; not complete phase GPU time. Use owned CUDA-event copy/replay/output timings; uncovered marker time is not GPU idle or removable cost."),
    )
    for before,after in seams:
        require(source.count(before)==1,'Exact retained profile summary seam')
        source=source.replace(before,after)
    namespace={**vars(profile)}
    exec(compile(source,str(Path(__file__))+':graph_marker_summary','exec'),namespace)
    return namespace['summarize'](trace)

def run(path,output):
    started=time.monotonic();done=threading.Event()
    torch=owner=fixture=reference=inputs=first=results=prof=None
    old_flags=initial=None;primary=None
    retained_failed_storage=False
    report=dict(status='GRAPH_SETUP_OR_EXECUTION_FAILURE',qualification={k:False for k in
        ('numerical','pilot','performance','sustained','hardware_limit','graph_repeatability')})
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Graph worker60s')))
    signal.alarm(60)
    threading.Thread(target=lambda:(done.wait(60) or os._exit(124)),daemon=True).start()
    try:
        plan=admission(path,output)
        require(os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
            and os.environ.get('CUDA_VISIBLE_DEVICES')==plan['GPU']['UUID'], 'Workspace/UUID before framework initialization')
        resource.setrlimit(resource.RLIMIT_FSIZE,(64*2**20,64*2**20))
        sys.path.insert(0,str(HERE))
        from e2b_actor_density_v1 import inherited_leases
        report['lease_FDs']=inherited_leases((plan['GPU']['index'],))
        import torch
        import pynvml
        from safetensors.torch import load_file
        require(torch.version.git_version==plan['Torch_git'],'Installed Torch build')
        torch.set_num_threads(1)
        props=torch.cuda.get_device_properties(0)
        require(str(props.uuid).lower().removeprefix('gpu-')==plan['GPU']['UUID'].lower().removeprefix('gpu-')
            and [props.major,props.minor]==plan['GPU']['capability'],'Physical UUID/architecture')
        retained=load(RETAINED,'owned_retained_global_helpers')
        flags,restore_flags=retained.flags,retained.restore_flags
        old_flags=flags(torch)
        report['initial_process_flags']=old_flags
        require(not restore_flags(torch,[False]*5) and flags(torch)==[False]*5,'Establish owned external False5; retain original process flags')
        initial=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
        pynvml.nvmlInit();handle=pynvml.nvmlDeviceGetHandleByUUID(plan['GPU']['UUID'])
        board_initial=pynvml.nvmlDeviceGetMemoryInfo(handle).used
        def guard():
            while not done.wait(.05):
                rss=int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
                if rss>4*2**30 or torch.cuda.memory_allocated()>4*2**30 or pynvml.nvmlDeviceGetMemoryInfo(handle).used-board_initial>5*2**30:
                    os._exit(125)
        threading.Thread(target=guard,daemon=True).start()
        base=load(plan['operation_source']['path'],'owned_fixture_restore_metrics')
        profile=load(plan['profile_source']['path'],'owned_profile_summary')
        meta=json.loads(Path(plan['metadata']['global']['path']).read_text());retained.validate_manual_meta(meta)
        # One runtime hash of each retained payload; source admission does not read these bytes.
        base.pinned(meta['payload']);base.pinned(plan['retained_references']['global'])
        report['runtime_payload_hash_logical_bytes']=meta['payload']['bytes']+plan['retained_references']['global']['bytes']
        fixture=load_file(meta['payload']['path'],device='cpu')
        reference=load_file(plan['retained_references']['global']['path'],device='cuda:0')
        inputs={n:base.restore(torch,fixture[n],meta['tensors'][n],needs_grad=False) for n in ('Q','K','V','gO')}
        fixture=None
        core=load(CORE,'unchanged_generic_manual_core').create(torch,enabled=True)
        owner=load(CANDIDATE,'private_graph_owner').GraphOwner(torch,core,flags,restore_flags,inputs,enabled=True)
        output.mkdir(exist_ok=False)
        report['setup']=owner.setup()
        first,eager=owner.operation(replay=False)
        energy_before=pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False,profile_memory=False,with_stack=False) as prof:
            results,replay=owner.operation(replay=True)
        energy_after=pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
        trace=output/'graph-replay-trace.json';prof.export_chrome_trace(str(trace));prof=None
        report.update(eager_control=eager,graph_replay=replay,profile=profile_summary(profile,trace),
            trace=dict(path=str(trace),bytes=trace.stat().st_size,sha256=sha(trace)),
            board_energy_joules=(energy_after-energy_before)/1000,
            energy_scope='Board counter around profiled copy+replay/output operation; diagnostic observer overhead.',metrics={})
        for name in ('Y','gQ','gK','gV'):
            require(results[name].dtype==torch.bfloat16 and results[name].device==inputs['Q'].device
                and tuple(results[name].shape)==tuple(meta['tensors'][name]['shape'])
                and bool(torch.isfinite(results[name]).all()) and bool(torch.isfinite(first[name]).all()), 'Finite represented output geometry')
            report['metrics'][name]=dict(eager_vs_graph=base.errors(torch,results[name],first[name],paired=True),
                eager_predeclared_BF16_precision_screen=retained.namespace['precision_errors'](torch,first[name],reference[name],name),
                graph_predeclared_BF16_precision_screen=retained.namespace['precision_errors'](torch,results[name],reference[name],name),
                eager_SHA256=base.represented_digest(first[name],torch),graph_SHA256=base.represented_digest(results[name],torch))
        report['graph_owner']=owner.close(complete=True);owner=None
        report.update(status='ACTUAL_GENERIC_GLOBAL_GRAPH_OPERATION_COMPLETE_ALL_QUALIFICATION_HELD',
            peak_allocator_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),full_diagnostic_operations=2,
            setup_complete_operations=2,graph_repeatability_tested=False,FP64_contractions=0,references_computed=0,
            scope='Retained global T1924 operation only. Warm/capture setup separate; replay includes mandatory copies. Historical separate-run timings do not establish a gain.')
    except BaseException as error:
        report['primary_error']=dict(type=type(error).__name__,message=str(error));primary=error
        error.__traceback__=error.__context__=error.__cause__=None
    finally:
        errors=[]
        try:
            if owner is not None:
                report['failed_graph_owner']=owner.close(primary=primary)
                errors.extend(owner.secondary_errors)
                if not report['failed_graph_owner']['graphs_and_static_outputs_released']:
                    _retained_failed_graph_owners.append(owner)
                    retained_failed_storage=True
        except BaseException as error:
            errors.append(dict(stage='graph_owner',type=type(error).__name__,message=str(error)))
            if owner is not None:
                _retained_failed_graph_owners.append(owner)
                retained_failed_storage=True
                report['graph_owner_release_unknown']=True
        owner=fixture=reference=inputs=first=results=prof=None;gc.collect()
        try:
            if torch is not None and old_flags is not None:
                errors.extend(dict(stage='flags',**e) for e in restore_flags(torch,old_flags))
                report['flags_restored']=flags(torch)==old_flags
            if torch is not None and torch.cuda.is_initialized():
                if retained_failed_storage:
                    report['allocator_cleanup_skipped_for_retained_storage']=True
                    report['owned_allocator_cleanup_pass']=False
                    report['retained_graph_storage_until_process_exit']=True
                else:
                    torch.cuda.synchronize();torch._C._cuda_clearCublasWorkspaces();torch.cuda.empty_cache()
                    report['final_allocator_bytes']=torch.cuda.memory_allocated()
                    report['owned_allocator_cleanup_pass']=report['final_allocator_bytes']==initial
        except BaseException as error:
            errors.append(dict(stage='allocator_flags',type=type(error).__name__,message=str(error)))
        report.update(secondary_cleanup_errors=errors,whole_worker_seconds=time.monotonic()-started)
        try:
            output.mkdir(exist_ok=True);body=json.dumps(report,indent=2,allow_nan=False)+'\n'
            require(len(body.encode())<=2*2**20 and sum(p.stat().st_size for p in output.iterdir())+len(body.encode())<=64*2**20,'Report2MiB/total64MiB cap')
            (output/'graph-screen.json').write_text(body)
        except BaseException as error:
            errors.append(dict(stage='report',type=type(error).__name__,message=str(error)))
            print(json.dumps(dict(primary_error=report.get('primary_error'),secondary_cleanup_errors=errors)),file=sys.stderr)
        finally:
            done.set();signal.alarm(0)
    if primary:
        raise primary from None
    require(not errors and report.get('flags_restored') and report.get('owned_allocator_cleanup_pass'),'Actual graph worker cleanup')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_GPU_calls":0}')
    else:
        require(args.plan and args.output,'Explicit root-admitted graph arguments');run(args.plan,args.output)
