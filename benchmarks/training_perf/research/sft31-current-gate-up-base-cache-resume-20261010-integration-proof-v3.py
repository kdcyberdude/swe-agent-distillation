"""Physical main and complete actual nested lease validator; pre-model controls."""
import argparse
import ast
import builtins
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
from types import SimpleNamespace as NS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'sft31-current-gate-up-base-cache-resume-20261010-'


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def ref(path):
    raw=Path(path).read_bytes();return dict(path=str(Path(path).resolve()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def launch(worker,prep,old_control=False):
    """Run the real physical main through the real nested initializer/lease body."""
    earned=worker.read(worker.pristine.AP)
    cbprovider=load(HERE/(worker.CB+'worker-v1.py'),'strict_declared_original_CB_admission')
    cbpath=cbprovider.AP;cbplan=worker.read(cbpath)
    virtual_review=HERE/(PREFIX+'NEVER_CREATED_ROOT_SOURCE_REVIEW.json')
    review_body=dict(source_review_passed=True,all_qualification_held=True,
        current_MLP_prerequisites=prep['current_MLP_prerequisites'],combined_actual_prerequisites=prep['combined_actual_prerequisites'],
        gate_up_cache_prerequisites=worker._cache_refs,reviewed_source_sha256=dict(prep['source_sha256']))
    review_bytes=json.dumps(review_body,sort_keys=True).encode()
    review={**review_body,'path':str(virtual_review),'bytes':len(review_bytes),'sha256':hashlib.sha256(review_bytes).hexdigest()}
    prep_bytes=json.dumps(prep,indent=2,sort_keys=True).encode()+b'\n'
    ap=worker.APS['integration'];prep_path=worker.PREPS['integration']
    admitted=deepcopy(prep);admitted.update(default_off=False,dispatch_allowed=True,root_source_admission=review)
    for key in ('layer_sharded_binding','inner_mlp_replay','centered_attention','fused_attention','two_buffer_prefetch','gate_up_base_cache'):
        admitted[key].update(root_admitted=True,source_review_passed=True)
    admitted['source_sha256'].update({str(prep_path):hashlib.sha256(prep_bytes).hexdigest(),str(virtual_review):review['sha256']})
    ap_bytes=json.dumps(admitted,sort_keys=True).encode();ap_sha=hashlib.sha256(ap_bytes).hexdigest()
    original_read,original_sha=worker.read,worker.sha
    cached={};observed=[];lease_done=[]
    def pinned(record,label):
        if record==review:return deepcopy(review_body)
        path=Path(record['path']);key=str(path)
        if key not in cached:
            actual=ref(path);assert actual=={key:record[key] for key in ('path','bytes','sha256')};cached[key]=original_read(path)
        return deepcopy(cached[key])
    pristine=NS(AP=worker.pristine.AP,admission=lambda path:deepcopy(earned),worker=NS(base=NS(pinned_record=pinned)))
    cb=NS(AP=cbpath,base=NS(pinned=pinned),admission=lambda path:deepcopy(cbplan))
    with tempfile.TemporaryDirectory(prefix='source_only_cache_V3_leases_') as directory:
        root=Path(directory);out=root/'child';out.mkdir();outer=root/'outer';outer.mkdir()
        # The launch existence check is real; all record reads below are declared in memory.
        (out/'launch.json').write_text('{}')
        command=[str(ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',str(worker.ENTRY),
            '--run','--plan',str(ap),'--mode','candidate','--output',str(out)]
        registry={**admitted['source_sha256'],str(ap):ap_sha}
        manifest=dict(gpus=list(range(6)),source_sha256=registry)
        mf_sha=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
        config=dict(mode='candidate',uuids=prep['GPU_UUIDs'],outer_plan_sha256=ap_sha,outer_job=str(outer),token='source_only_token')
        child=dict(command=command,outer_plan_sha256=ap_sha,controller_pid=1200,pid=1201)
        root_launch=dict(job_sha256=mf_sha,gpus=list(range(6)),uuids=prep['GPU_UUIDs'],pid=1200,source_sha256=registry)
        records={str(out/'config.json'):config,str(out/'launch.json'):child,str(outer/'launch.json'):root_launch,str(outer/'job.json'):manifest}
        hashes={str(ap):ap_sha,str(prep_path):hashlib.sha256(prep_bytes).hexdigest(),str(virtual_review):review['sha256'],
            str(outer/'job.json'):mf_sha,**{path:hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest() for path,value in records.items() if path!=str(outer/'job.json')}}
        def read(path):
            key=str(Path(path).resolve())
            if key==str(prep_path):return deepcopy(prep)
            if key==str(ap):return deepcopy(admitted)
            if key in records:observed.append(Path(key).name);return deepcopy(records[key])
            return original_read(Path(key))
        def sha(path):
            key=str(Path(path).resolve())
            if key in hashes:return hashes[key]
            if key in prep['source_sha256']:return prep['source_sha256'][key]
            return original_sha(Path(key))
        lab=root/'declared_lab'
        expected_locks={str(lab/'lease.lock'):'READ',**{str(lab/'gpu-leases'/f'{uuid}.lock'):'WRITE' for uuid in prep['GPU_UUIDs']}}
        def witness(launch,argv,wanted):
            assert launch==child and argv==command and wanted==expected_locks
            observed.append('all_seven_declared_ancestor_locks');return dict(source_only_declared_lock_witness=True)
        def descendant(child_pid,parent_pid):
            assert (child_pid,parent_pid)==(1201,1200);observed.append('strict_declared_descendant');return True
        imports={'e2b_sft_critical_path_profile_lease_resume_20261008':NS(ancestor_lock_witness=witness,
            __file__=str(ROOT/'benchmarks/training_perf/e2b_sft_critical_path_profile_lease_resume_20261008.py')),
            'gpu_queue':NS(LAB=lab,UUIDS=prep['GPU_UUIDs']), 'pm_sft_controller_v1':NS(descendant=descendant)}
        prior_import=builtins.__import__
        def imported(name,*args,**kwargs):
            if name=='e2b_sft_critical_path_profile_lease_resume_20261008':
                original=prior_import(name,*args,**kwargs)
                return NS(**{**vars(original),'ancestor_lock_witness':witness})
            if name in imports:return imports[name]
            assert name.split('.')[0] not in ('torch','triton','numpy','safetensors','transformers'), 'No framework/model entry'
            return prior_import(name,*args,**kwargs)
        physical=dict(__name__='__main__',__file__=str(worker.ENTRY));admissions=[];nested=[]
        class StopBeforeModel(RuntimeError):pass
        class OwnProcStat:
            def read_text(self):return '1 (source_only) '+' '.join(['0']*19+['777'])
        def path(value):return OwnProcStat() if str(value)=='/proc/self/stat' else Path(value)
        def trace(frame,event,arg):
            if event=='call' and frame.f_globals is physical and frame.f_code.co_name=='admission':
                admissions.append('actual_full_admission')
                original_load=physical['load']
                def strict_load(path,name):
                    if Path(path)==HERE/(worker.CB+'worker-v1.py'):return cb
                    return original_load(path,name)
                physical.update(read=read,sha=sha,pristine=pristine,load=strict_load)
            if event=='call' and frame.f_code.co_name=='main' and frame.f_code.co_filename.endswith(':original_cached6_wrapper_inverse'):
                frame.f_globals.update(os=NS(environ={**os.environ,'LOCAL_RANK':'0','WORLD_SIZE':'6',
                    'CUDA_VISIBLE_DEVICES':','.join(prep['GPU_UUIDs']),**{k:'4' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')}},
                    sched_getaffinity=lambda _:set(range(24))),
                    admission=physical['admission'],queued_leases=frame.f_globals['queued_leases'])
            if event=='call' and frame.f_code.co_name=='run' and frame.f_globals is not physical and frame.f_globals.get('AP')==ap:
                frame.f_globals.update(read=read,sha=sha,write=lambda path,value:observed.append('declared_boot_record'),
                    Path=path,ctypes=NS(CDLL=lambda _:NS(prctl=lambda *args:0)),
                    os=NS(getppid=lambda:1200,getpid=lambda:1202,getpgrp=lambda:1201,environ={**os.environ,'LOCAL_RANK':'0'}))
            if event=='call' and frame.f_code.co_name=='queued_leases' and frame.f_globals.get('AP')==ap:
                nested.append(frame.f_code.co_filename)
                frame.f_globals.update(read=read,sha=sha)
            if event=='return' and frame.f_code.co_name=='queued_leases' and isinstance(arg,dict) and arg.get('source_closure_exact'):
                assert arg['source_only_declared_lock_witness'] and 'strict_declared_descendant' in observed
                lease_done.append(arg);raise StopBeforeModel()
            return trace
        previous=sys.argv;sys.argv=[str(worker.ENTRY),'--run','--plan',str(ap),'--mode','candidate','--output',str(out)]
        builtins.__import__=imported
        try:
            sys.settrace(trace)
            exec(compile(worker.ENTRY.read_text(),str(worker.ENTRY),'exec'),physical)
        except StopBeforeModel:
            assert not old_control and len(lease_done)==1
        except ValueError as error:
            assert old_control and str(error)=='Exact original-resource six-rank child argv', str(error)
        finally:
            sys.settrace(None);sys.argv=previous;builtins.__import__=prior_import
        assert len(admissions)>=2 and len(nested)>=2
        assert bool(lease_done)==(not old_control)
        return dict(physical_main=True,full_actual_admissions=len(admissions),actual_nested_lease_wrappers=nested,
            complete_declared_argv_AP_MF_UUID_source_locks_and_descendant=not old_control,
            retained_V2_first_argv_guard_rejection=old_control,observed=observed,pre_model_stop=not old_control,
            real_queue_or_lock_access=False,framework_or_model_calls=0)


def main():
    begin=time.monotonic()
    assert os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(4<<30,)*2);resource.setrlimit(resource.RLIMIT_CPU,(115,115))
    sys.dont_write_bytecode=True;sys.pycache_prefix=str(HERE/(PREFIX+'NEVER_CREATED_V3_PYC'));tempfile.tempdir='/tmp'
    temporary=[];original_temporary=tempfile.TemporaryDirectory
    class DeclaredTemporary(original_temporary):
        def __enter__(self):
            name=super().__enter__();temporary.append(Path(name).resolve());return name
    tempfile.TemporaryDirectory=DeclaredTemporary
    opened={};declared=set();output=HERE/(PREFIX+'integration-proof-v3.json')
    def audit(event,args):
        if event=='import':assert args[0].split('.')[0] not in ('torch','triton','numpy','safetensors','transformers')
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        path=Path(os.fsdecode(args[0])).resolve();mode,flags=args[1:3]
        writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        if writing:
            assert path==output or any(path.is_relative_to(root) for root in temporary),'Reserved write forbidden';return
        if any(path.is_relative_to(root) for root in temporary):return
        if not path.is_relative_to(ROOT):return
        if not path.is_file():return
        assert (path.is_relative_to(HERE) or str(path) in declared) and path.suffix in ('.py','.json','.md') and '/results/' not in str(path)
        opened[str(path)]=opened.get(str(path),0)+path.stat().st_size;assert sum(opened.values())<=32*2**20
    sys.addaudithook(audit)
    prepare=load(HERE/(PREFIX+'prepare-v3.py'),'cache_V3_metadata_prepare');worker=prepare.worker
    plan=prepare.build()
    declared.update(plan['source_sha256'])
    positive=launch(worker,plan)
    old=load(HERE/(PREFIX+'worker-v2.py'),'retained_failed_actual_cache_V2')
    prior=old.read(HERE/(PREFIX+'prepare-integration-v2.json'))
    negative=launch(old,prior,True)
    route=worker.build_route(plan,None)
    assert route.namespace['__file__']==str(worker.ENTRY) and route.namespace['queued_leases'].__globals__ is route.namespace
    frozen=old.read(HERE/(PREFIX+'integration-proof-v2.json'))
    assert frozen['passed'] and all(frozen['gates'].values())
    allowed={'schema','prepared_utc','job_label','source_check','source_preparation_verification','source_sha256','root_binding','held_commands','future_queue_schema'}
    assert set(plan)==set(prior) and all(plan[key]==value for key,value in prior.items() if key not in allowed)
    assert worker.cache_counts(6)==old.cache_counts(6)
    previous=sys.argv;sys.argv=['source_only_default_off']
    try:
        default=dict(__name__='__main__',__file__=str(worker.ENTRY))
        exec(compile(worker.ENTRY.read_text(),str(worker.ENTRY),'exec'),default)
    finally:sys.argv=previous
    gates=dict(actual_physical_main_complete_admission=True,actual_selected_nested_initializer_and_leases=True,
        exact_declared_current_child_argv_AP_MF_UUID_source=True,all_seven_ancestor_lock_collaborators=True,
        strict_controller_descendant_guard=True,retained_actual_V2_first_guard_negative=True,
        current_private_entry_and_queued_function_namespace=True,whole_V2_math_cache_counts_workload_unchanged=True,
        prior_full_ready_context_and_cleanup_controls_reused=True,default_off_physical_argv_sanitized=True,
        bounded_source_only_and_reserved_writes_forbidden=True)
    result=dict(schema='gate_up_cache_actual_nested_lease_namespace_source_proof_v3',passed=True,gates=gates,
        source_only=True,default_off=True,dispatch_allowed=False,framework_imports=0,GPU_calls=0,payload_reads=0,
        actual_runtime_reads=0,actual_archive_reads=0,actual_queue_calls=0,actual_lock_calls=0,actual_admission_executed=False,
        utc=datetime.now(timezone.utc).isoformat(),positive=positive,negative_V2=negative,
        reused_original_full_context_cache_and_cleanup_proof=ref(HERE/(PREFIX+'integration-proof-v2.json')),
        prior_failed_worker=ref(HERE/(PREFIX+'worker-v2.py')),new_worker=ref(worker.ENTRY),
        new_controller=ref(HERE/(PREFIX+'controller-v3.py')),prepare=ref(HERE/(PREFIX+'prepare-v3.py')),proof=ref(Path(__file__)),guide=ref(HERE/(PREFIX+'guide-v3.md')),
        protected_changes='One private __file__ binding and source/version/job metadata names only; exact unearned comparison retained.',
        expected_cache_counts=worker.cache_counts(6),qualification=frozen['qualification'],
        reviewed_source_sha256={path:ref(path)['sha256'] for path in opened},
        resource_receipt=dict(CPU=44,CUDA_VISIBLE_DEVICES='',math_threads=1,RAM_hard_bytes=4<<30,wall_hard_seconds=120,
            source_metadata_read_bytes=sum(opened.values()),wall_seconds=time.monotonic()-begin,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        scope='Actual complete admission/selected nested initializer/queued lease bodies execute with strict declared virtual metadata and lock/ancestry collaborators; sentinel follows complete lease validator, before model/framework. No real queue/GPU/model evidence or fit claim.')
    assert not output.exists();output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'passed':True,'gates':len(gates),'proof':ref(output),'resource':result['resource_receipt']}))


if __name__=='__main__':main()
