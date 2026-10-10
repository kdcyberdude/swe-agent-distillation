"""Actual physical __main__/admission/factory entry with strict metadata collaborators."""
import argparse
import ast
from copy import deepcopy
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace as NS

HERE=Path(__file__).resolve().parent
PREFIX='sft31-current-gate-up-base-cache-resume-20261010-'
READY='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def ref(path):
    path=Path(path).resolve();data=path.read_bytes()
    return dict(path=str(path),bytes=len(data),sha256=hashlib.sha256(data).hexdigest())


def launch(worker,prep,missing_guard=False):
    """No synthetic main/run/admission bodies: execute the exact physical script."""
    earned=worker.read(worker.pristine.AP)
    cbprovider=load(HERE/(worker.CB+'worker-v1.py'),'launch_frozen_actual_CB_source')
    cbpath=cbprovider.AP
    cbplan=worker.read(cbpath)
    virtual_review=HERE/(PREFIX+'NEVER_CREATED_ROOT_REVIEW.json')
    review_body=dict(source_review_passed=True,all_qualification_held=True,
        current_MLP_prerequisites=prep['current_MLP_prerequisites'],
        combined_actual_prerequisites=prep['combined_actual_prerequisites'],
        gate_up_cache_prerequisites=worker._cache_refs,
        reviewed_source_sha256=dict(prep['source_sha256']))
    review_bytes=json.dumps(review_body,sort_keys=True).encode()
    review={**review_body,'path':str(virtual_review),'bytes':len(review_bytes),
        'sha256':hashlib.sha256(review_bytes).hexdigest()}
    prep_bytes=json.dumps(prep,indent=2,sort_keys=True).encode()+b'\n'
    prep_path=worker.PREPS['integration'];ap_path=worker.APS['integration']
    admitted=deepcopy(prep);admitted.update(default_off=False,dispatch_allowed=True,root_source_admission=review)
    for key in ('layer_sharded_binding','inner_mlp_replay','centered_attention','fused_attention','two_buffer_prefetch','gate_up_base_cache'):
        admitted[key].update(root_admitted=True,source_review_passed=True)
    admitted['source_sha256'].update({str(prep_path):hashlib.sha256(prep_bytes).hexdigest(),str(virtual_review):review['sha256']})
    original_read,original_sha=worker.read,worker.sha
    actual_pins={str(path):ref(path) for path in (worker.pristine.AP,cbpath)}
    pin_cache={}
    def pinned(record,label):
        if record==review:
            assert label=='Actual independent sustained source review';return deepcopy(review_body)
        path=Path(record['path']);key=str(path)
        if key not in pin_cache:
            actual=ref(path);assert actual=={key:record[key] for key in ('path','bytes','sha256')}
            pin_cache[key]=original_read(path)
        return deepcopy(pin_cache[key])
    def read(path):
        resolved=Path(path).resolve()
        if resolved==prep_path:return deepcopy(prep)
        if resolved==ap_path:return deepcopy(admitted)
        return original_read(resolved)
    def sha(path):
        resolved=Path(path).resolve()
        if resolved==prep_path:return hashlib.sha256(prep_bytes).hexdigest()
        if resolved==virtual_review:return review['sha256']
        if str(resolved) in prep['source_sha256']:return prep['source_sha256'][str(resolved)]
        return original_sha(resolved)
    pristine=NS(AP=worker.pristine.AP,worker=NS(base=NS(pinned_record=pinned)))
    def pristine_admission(path):
        assert path==worker.pristine.AP and ref(path)==actual_pins[str(path)]
        return deepcopy(earned)
    pristine.admission=pristine_admission
    cb=NS(AP=cbpath,base=NS(pinned=pinned))
    def cb_admission(path):
        assert path==cbpath and ref(path)==actual_pins[str(path)]
        return deepcopy(cbplan)
    cb.admission=cb_admission
    component=load(HERE/(PREFIX+'proof-v2.py'),'launch_frozen_actual_ready_fixture_binder')
    ready=load(HERE/(READY+'proof-v4.py'),'launch_actual_Ready_V4_callbacks')
    fake=load(HERE/'sft31-current-P2P-two-buffer-prefetch-resume-20261010-proof-v1.py','launch_descriptor_primitives')
    original=load(worker._cache_binding.OWNER,'launch_exact_original_owner')
    geometry=original_read(HERE/'sft31-packed-layer-owner-full-v1-plan.json')
    nested=component.nested_source(ready,worker,worker._cache_binding,fake)
    ns=dict(__name__='__main__',__file__=str(worker.ENTRY))
    calls=[];ready_record=[];old_argv=sys.argv[:]
    class StopBeforeModel(RuntimeError):pass
    physical=worker.ENTRY.read_text()
    def trace(frame,event,arg):
        if event!='call':return trace
        if frame.f_globals is ns and frame.f_code.co_name=='admission':
            calls.append('actual_new_admission')
            assert all(name in ns for name in ('validate_cache_transition','_cache_build_route','grouped_sources'))
            original_load=ns['load']
            def exact_load(path,name):
                if Path(path)==HERE/(worker.CB+'worker-v1.py'):
                    assert name=='untouched_actual_combined_admission';return cb
                return original_load(path,name)
            ns.update(read=read,sha=sha,pristine=pristine,load=exact_load)
            if missing_guard:ns.pop('validate_cache_transition')
        if frame.f_code.co_name=='run' and frame.f_globals is not ns and frame.f_globals.get('AP')==ap_path:
            calls.append('actual_selected_child_before_first_model_statement')
            assert frame.f_globals['admission'] is ns['admission']
            assert frame.f_globals['_gate_up_cache_marker'] and frame.f_globals['_gate_up_cache_terminal']
            selected=NS(**ns)
            ready_record.append(nested(selected,admitted,'after_ready_failure',fake,geometry,original))
            raise StopBeforeModel()
        return trace
    try:
        sys.argv=[str(worker.ENTRY),'--run','--plan',str(ap_path),'--mode','candidate','--output',str(HERE/'NEVER_CREATED_CACHE_MODEL_OUTPUT')]
        sys.settrace(trace)
        exec(compile(physical,str(worker.ENTRY),'exec'),ns)
    except StopBeforeModel:
        assert not missing_guard and len(ready_record)==1
    except NameError as error:
        assert missing_guard and str(error)=="name 'validate_cache_transition' is not defined"
    finally:
        sys.settrace(None);sys.argv=old_argv
    assert calls==(['actual_new_admission'] if missing_guard else ['actual_new_admission','actual_selected_child_before_first_model_statement'])
    return dict(actual_physical_main=True,actual_argument_parser=True,actual_new_admission_body=True,
        strict_virtual_PREP_AP_review_collaborators=True,exact_pinned_pristine_and_CB_metadata=True,
        missing_guard_rejected=missing_guard,actual_selected_factory_and_normal_ready=not missing_guard,
        stopped_before_model_or_framework=True,calls=calls,ready=ready_record,
        actual_metadata_pins=actual_pins,virtual_future_root_admission_was_not_written=True,
        prepared_registry_SHA_collaborator='Only exact known protected prepared digest map plus exact serialized virtual PREP/review; no binary, payload or runtime provider reads. Physical source composition pins are checked by imported provider guards and the final source packet; this step proves admission logic and ordering, not actual external admission.')


def main():
    resource.setrlimit(resource.RLIMIT_AS,(4<<30,4<<30));resource.setrlimit(resource.RLIMIT_CPU,(110,110))
    assert os.sched_getaffinity(0)=={43} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    sys.dont_write_bytecode=True;sys.pycache_prefix=str(HERE/(PREFIX+'NEVER_CREATED_LAUNCH_V2_PYC'))
    opened={}
    def audit(event,values):
        if event=='import':assert not values[0].startswith(('torch','transformers','triton','numpy','safetensors'))
        if event!='open' or not isinstance(values[0],(str,bytes)):return
        path=Path(values[0]).resolve();mode=values[1]
        if isinstance(mode,str) and any(flag in mode for flag in ('w','a','+')):
            assert path==HERE/(PREFIX+'integration-launch-proof-v2.json');return
        if not path.is_file():return
        assert path.suffix in ('.py','.json','.md') or str(path)=='/proc/sys/kernel/random/boot_id'
        assert '/results/' not in str(path) and '/gpu_queue/' not in str(path)
        opened[str(path)]=opened.get(str(path),0)+path.stat().st_size
        assert sum(opened.values())<=32*1024**2
    sys.addaudithook(audit);begin=time.perf_counter()
    prepare=load(HERE/(PREFIX+'prepare-v2.py'),'physical_launch_cache_prepare');worker=prepare.worker
    prep=prepare.build()
    checks=dict(positive=launch(worker,prep),negative_missing_guard=launch(worker,prep,True))
    result=dict(schema='original_six_gate_up_cache_actual_physical_entry_source_proof_v2',passed=True,
        source_only=True,default_off=True,dispatch_allowed=False,runtime_ready=False,framework_imports=0,GPU_calls=0,
        model_calls=0,payload_reads=0,queue_calls=0,root_admission_written=False,actual_root_admission_executed=False,
        checks=checks,scope='Actual physical __main__, parser, new admission body, protected registry and actual selected factory before child model run. Future PREP/AP/review are strict in-memory records; pristine/combined collaborators return exact pinned existing source metadata. Actual normal ready callback chain uses original Scope/MLP/attention bodies with descriptor primitives. No model initializer, numerical math or framework executes.',
        reviewed_source_sha256={path:ref(path)['sha256'] for path in sorted(opened) if path!='/proc/sys/kernel/random/boot_id'},
        resource_receipt=dict(CPU_affinity=[43],CUDA_VISIBLE_DEVICES='',math_threads=1,RAM_hard_bytes=4<<30,
            wall_hard_seconds=120,wall_seconds=time.perf_counter()-begin,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            source_metadata_open_logical_bytes=sum(opened.values())))
    target=HERE/(PREFIX+'integration-launch-proof-v2.json');assert not target.exists();worker.write(target,result)
    print(json.dumps(dict(passed=True,resource_receipt=result['resource_receipt'])))


if __name__=='__main__':main()
