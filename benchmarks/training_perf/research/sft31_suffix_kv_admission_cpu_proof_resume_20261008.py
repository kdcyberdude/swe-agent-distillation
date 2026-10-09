"""Synthetic complete suffix queue/runtime admission; no actual payloads."""
import copy
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
import sft31_suffix_kv_readout_resume_20261008 as reader
import sft31_suffix_kv_operation_resume_20261008 as worker


def main():
    began = time.monotonic(); assert sorted(os.sched_getaffinity(0)) == [38,39]
    assert 'torch' not in sys.modules and 'numpy' not in sys.modules
    checks = []
    def save(path,x): path.write_text(json.dumps(x,sort_keys=True))
    with tempfile.TemporaryDirectory(prefix='sft31-suffix-admission-') as name:
        temp = Path(name); job = temp/'job'; output = job/'worker'; output.mkdir(parents=True); (job/'sources').mkdir()
        entry = str(reader.HERE/'sft31_suffix_kv_operation_resume_20261008.py')
        template = reader.read(reader.HERE/'sft31-suffix-kv-resume-20261008-preparation-v1.json')
        prep = {n:copy.deepcopy(template[n]) for n in worker.FIELDS}
        input_pin = temp/'synthetic-represented-input.pin'; input_pin.write_bytes(b'SYNTHETIC METADATA ONLY')
        prior = temp/'synthetic-reference-admission.json'
        save(prior,{'schema':'sft31_full_KV_FP64_readout_v1','reference_conditional_checks_pass':True,'case_rank':3,
            'tokens':2047,'complete_VJP_qualified':False,'reference_global_RMS':template['reference_global_RMS']})
        prep.update(schema='sft31_suffix_KV_operation_plan_v1',dispatch_allowed=False,
            source_sha256={entry:reader.sha(entry)},fixture_sha256={str(input_pin):reader.sha(input_pin)},reference_sha256={},
            reference_admission={'path':str(prior),'sha256':reader.sha(prior)})
        prep_path = temp/'preparation.json'; save(prep_path,prep)
        plan = copy.deepcopy(prep); plan.update(dispatch_allowed=True,preparation=str(prep_path),preparation_sha256=reader.sha(prep_path),
            root_independent_source_review=str(temp/'root-review.json'),root_independent_source_review_sha256='b'*64)
        plan_path = temp/'admitted-plan.json'; save(plan_path,plan); plan_sha = reader.sha(plan_path)
        pins = {**plan['source_sha256'],str(prep_path):reader.sha(prep_path),str(plan_path):plan_sha}
        for p,d in pins.items(): (job/'sources'/d).write_bytes(Path(p).read_bytes())
        snap = output/'source_snapshots'/'worker.py'; snap.parent.mkdir(); snap.write_bytes(Path(entry).read_bytes())
        (output/'executed-plan.json').write_bytes(plan_path.read_bytes())
        cmd = [str(reader.ROOT/'benchmarks/.venv/bin/python'),entry,'--plan',str(plan_path),'--output','{output}','--run']
        actual = [s.replace('{output}',str(output)) for s in cmd]
        manifest = {'kind':'diagnostic','diagnostic_timing':True,'gpus':[3],'cpu_threads':2,'worker_threads':2,'max_ram_gib':8,
            'timeout_seconds':180,'max_gpu_memory_mib':{'3':4096},'command':cmd,'source_sha256':pins}
        save(job/'job.json',manifest)
        launch = {'job_sha256':reader.sha(job/'job.json'),'source_sha256':pins,'gpus':[3],'command':actual,'cores':[0,1],
            'environment':{'CUDA_VISIBLE_DEVICES':reader.UUID,'CUBLAS_WORKSPACE_CONFIG':':4096:8'}}
        receipt = {'gpus':[3],'command':actual,'reason':'completed','exit_code':0,'timed_out':False,'resource_violation':None,'wall_seconds':10.}
        runtime = {'schema':'sft31_suffix_KV_operation_result_v1','status':'completed','plan_sha256':plan_sha,
            'worker_sha256':pins[entry],'target':plan['target'],'cohort':plan['cohort'],'flags_restored':True,
            'CPU_affinity':[0,1],'inherited_leases':[{'synthetic':0},{'synthetic':1}],'new_native_SDPA_calls':4,
            'actual_native_CUDA_dP_or_delta_observed':False,'complete_VJP_qualified':False,'training_quality':'UNMEASURED',
            'promotion':False,'performance_comparison':False,'wall_seconds':9.,'peak_RSS_bytes':2**20,'max_allocator_reserved_bytes':2**20,
            'source_snapshots':{entry:{'snapshot':str(snap),'sha256':pins[entry]}}}
        prespec = {'operation_preparation':str(prep_path),'operation_preparation_sha256':reader.sha(prep_path),
            'actual_GPU_job':{'path':str(job),'manifest_sha256':reader.sha(job/'job.json'),
                'admitted_plan_path':str(plan_path),'admitted_plan_sha256':plan_sha}}
        def exercise(label,target=None,changes=None,expected=True):
            objects = {'launch':copy.deepcopy(launch),'receipt':copy.deepcopy(receipt),'runtime':copy.deepcopy(runtime),'prespec':copy.deepcopy(prespec)}
            if target: objects[target].update(changes)
            save(job/'launch.json',objects['launch']); save(job/'receipt.json',objects['receipt']); save(output/'suffix-kv.json',objects['runtime'])
            try: reader.admission(job,objects['prespec']); passed = True
            except (AssertionError,ValueError,KeyError): passed = False
            assert passed is expected,label; checks.append(label)
        exercise('complete_synthetic_actual_queue_plan_root_superset_positive')
        assert worker.admitted(plan_path) == plan; checks.append('worker_exact_target_cohort_repeats_budget_preadmission_positive')
        for label,target,changes in (
            ('timeout_rejected','receipt',{'timed_out':True}),('external_cap_rejected','receipt',{'wall_seconds':180.001}),
            ('resource_failure_rejected','receipt',{'resource_violation':'GPU memory'}),('exit_failure_rejected','receipt',{'exit_code':1}),
            ('partial_job_rejected','receipt',{'reason':'terminated'}),('GPU1_job_rejected','receipt',{'gpus':[1]}),
            ('wrong_UUID_rejected','launch',{'environment':{'CUDA_VISIBLE_DEVICES':'GPU-other','CUBLAS_WORKSPACE_CONFIG':':4096:8'}}),
            ('nondeterministic_environment_rejected','launch',{'environment':{'CUDA_VISIBLE_DEVICES':reader.UUID,'CUBLAS_WORKSPACE_CONFIG':':16:8'}}),
            ('executed_argv_rejected','launch',{'command':actual[:-1]}),('manifest_pin_rejected','launch',{'job_sha256':'c'*64}),
            ('runtime_plan_pin_rejected','runtime',{'plan_sha256':'c'*64}),('runtime_worker_pin_rejected','runtime',{'worker_sha256':'c'*64}),
            ('wrong_architecture_rejected','runtime',{'target':{**plan['target'],'GPU_capability':[12,0]}}),
            ('wrong_cohort_rejected','runtime',{'cohort':{**plan['cohort'],'KV_head':0}}),
            ('precision_flags_rejected','runtime',{'flags_restored':False}),('CPU_owner_rejected','runtime',{'CPU_affinity':[2,3]}),
            ('lease_count_rejected','runtime',{'inherited_leases':[]}),('extra_SDPA_rejected','runtime',{'new_native_SDPA_calls':8}),
            ('native_internal_cause_claim_rejected','runtime',{'actual_native_CUDA_dP_or_delta_observed':True}),
            ('full_VJP_claim_rejected','runtime',{'complete_VJP_qualified':True}),('quality_claim_rejected','runtime',{'training_quality':'PASS'}),
            ('promotion_claim_rejected','runtime',{'promotion':True}),('performance_claim_rejected','runtime',{'performance_comparison':True}),
            ('worker_deadline_rejected','runtime',{'wall_seconds':170.001}),('host_RAM_rejected','runtime',{'peak_RSS_bytes':8*2**30+1}),
            ('GPU_allocator_rejected','runtime',{'max_allocator_reserved_bytes':3.5*2**30+1}),('missing_snapshot_rejected','runtime',{'source_snapshots':{}}),
            ('different_job_rejected','prespec',{'actual_GPU_job':{**prespec['actual_GPU_job'],'path':str(temp/'other')}}),
            ('different_operation_plan_rejected','prespec',{'actual_GPU_job':{**prespec['actual_GPU_job'],'admitted_plan_sha256':'c'*64}}),
        ): exercise(label,target,changes,False)
        for label,p in (('archived_source_changed_rejected',job/'sources'/pins[entry]),('worker_snapshot_changed_rejected',snap),
                        ('represented_input_changed_rejected',input_pin),('reference_admission_changed_rejected',prior)):
            original = p.read_bytes(); p.write_bytes(original+b' altered'); exercise(label,expected=False); p.write_bytes(original)
        exercise('positive_after_all_negative_mutations')
    elapsed = time.monotonic()-began; rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    assert elapsed <= 120 and rss <= 2*2**30 and 'torch' not in sys.modules and 'numpy' not in sys.modules
    result = {'schema':'sft31_suffix_KV_CPU_admission_proof_v1','status':'PASS','check_count':len(checks),'checks':checks,
        'reader_sha256':reader.sha(reader.__file__),'worker_sha256':reader.sha(worker.__file__),'proof_source_sha256':reader.sha(__file__),
        'CPU_affinity':sorted(os.sched_getaffinity(0)),'wall_seconds':elapsed,'peak_RSS_bytes':rss,'GPU_calls':0,
        'Torch_imported':False,'numpy_imported':False,'actual_retained_or_new_error_payload_read':False,
        'scope':'Synthetic complete seven-argument root-admitted queue/archive/runtime contract; no fixture, native context, candidate arithmetic or real kernel execution. Source/runtime lease count only tested on synthetic values.'}
    path = reader.HERE/'sft31-suffix-kv-resume-20261008-admission-CPU-proof-v1.json'
    with path.open('x') as f: json.dump(result,f,indent=2); f.write('\n')
    print(json.dumps({'check_count':len(checks),'wall_seconds':elapsed,'peak_RSS_bytes':rss,'report_sha256':reader.sha(path)}))


if __name__ == '__main__': main()
