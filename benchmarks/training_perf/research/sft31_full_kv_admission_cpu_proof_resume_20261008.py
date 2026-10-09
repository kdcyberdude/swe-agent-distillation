"""Small stdlib-only archive/runtime admission proof; no retained payload reads."""
import copy
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
import sft31_full_kv_readout_resume_20261008 as reader


def main():
    began = time.monotonic()
    assert sorted(os.sched_getaffinity(0)) == [38, 39]
    assert 'torch' not in sys.modules and 'numpy' not in sys.modules
    checks = []
    with tempfile.TemporaryDirectory(prefix='sft31-kv-admission-') as name:
        directory = Path(name)
        job, worker = directory/'job', directory/'job'/'worker'
        worker.mkdir(parents=True)
        (job/'sources').mkdir()
        fixture = directory/'represented-fixture.pin'
        fixture.write_bytes(b'SYNTHETIC METADATA ONLY - NO REAL TENSOR')
        entry = str(reader.HERE/'sft31_full_kv_reference_resume_20261008.py')
        prep_path, plan_path = directory/'preparation.json', directory/'admitted-plan.json'
        template = reader.read(reader.HERE/'sft31-full-kv-reference-resume-20261008-rank3-preparation-v1.json')
        prep = {n: copy.deepcopy(template[n]) for n in ('case','target','budget','reference_contract','policy','reference_crosschecks','retained_outputs')}
        prep.update(schema='sft31_full_KV_reference_operation_plan_v1', dispatch_allowed=False,
            fixture_sha256={str(fixture): reader.sha(fixture)}, reference_sha256={}, source_sha256={entry: reader.sha(entry)})

        def save(path, value):
            path.write_text(json.dumps(value, sort_keys=True))

        save(prep_path, prep)
        plan = copy.deepcopy(prep)
        plan.update(dispatch_allowed=True, preparation=str(prep_path), preparation_sha256=reader.sha(prep_path),
            root_independent_source_review=str(directory/'root-review.json'), root_independent_source_review_sha256='a'*64)
        save(plan_path, plan)
        plan_sha = reader.sha(plan_path)
        pins = {**plan['source_sha256'], str(plan_path):plan_sha, str(prep_path):reader.sha(prep_path)}
        for n, d in pins.items():
            (job/'sources'/d).write_bytes(Path(n).read_bytes())
        snapshots = worker/'source_snapshots'
        snapshots.mkdir()
        snap = snapshots/'entry.py'
        snap.write_bytes(Path(entry).read_bytes())
        (worker/'executed-plan.json').write_bytes(plan_path.read_bytes())
        command = [str(reader.ROOT/'benchmarks/.venv/bin/python'),entry,'--plan',str(plan_path),'--output','{output}','--run']
        actual_command = [s.replace('{output}',str(worker)) for s in command]
        manifest = {'kind':'diagnostic','diagnostic_timing':True,'gpus':[3],'cpu_threads':2,'worker_threads':2,
            'max_ram_gib':8,'timeout_seconds':180,'max_gpu_memory_mib':{'3':4096},'command':command,'source_sha256':pins}
        save(job/'job.json', manifest)
        launch = {'job_sha256':reader.sha(job/'job.json'),'source_sha256':pins,'gpus':[3],'command':actual_command,
            'environment':{'CUDA_VISIBLE_DEVICES':plan['target']['UUID'],'CUBLAS_WORKSPACE_CONFIG':':4096:8'},'cores':[0,1]}
        receipt = {'gpus':[3],'command':actual_command,'reason':'completed','exit_code':0,'timed_out':False,
            'resource_violation':None,'wall_seconds':10.0}
        runtime = {'schema':'sft31_full_KV_reference_operation_result_v1','status':'FP64_SHARED_KV_REFERENCE_READY_FOR_INDEPENDENT_READER',
            'plan_sha256':plan_sha,'worker_sha256':pins[entry],'target':plan['target'],'case_rank':3,'tokens':2047,
            'reference_contract':plan['reference_contract'],'reference_crosschecks':plan['reference_crosschecks'],
            'CPU_affinity':[0,1],'inherited_leases':[{'synthetic':0},{'synthetic':1}],
            'flags_restored':True,'new_native_SDPA_calls':0,'candidate_errors_assessed':False,'complete_VJP_qualified':False,
            'training_quality':'UNMEASURED','promotion':False,'performance_comparison':False,'wall_seconds':9.0,
            'peak_RSS_bytes':2**20,'max_allocator_reserved_bytes':2**20,
            'source_snapshots':{entry:{'snapshot':str(snap),'sha256':pins[entry]}}}
        prespec = {'operation_preparation':str(prep_path),'operation_preparation_sha256':reader.sha(prep_path),
            'actual_GPU_job':{'path':str(job),'manifest_sha256':reader.sha(job/'job.json'),
                'admitted_plan_path':str(plan_path),'admitted_plan_sha256':plan_sha}}

        def exercise(label, target=None, changes=None, expected=True):
            objects = {'launch':copy.deepcopy(launch),'receipt':copy.deepcopy(receipt),'runtime':copy.deepcopy(runtime),
                'prespec':copy.deepcopy(prespec)}
            if target:
                objects[target].update(changes)
            for n in ('launch','receipt'):
                save(job/(n+'.json'),objects[n])
            save(worker/'full-kv-reference.json',objects['runtime'])
            try:
                reader.admission(job,objects['prespec'])
                passed = True
            except (AssertionError,ValueError,KeyError):
                passed = False
            assert passed is expected,label
            checks.append(label)

        exercise('complete_actual_manifest_root_superset_runtime_positive')
        for label,target,changes in (
            ('receipt_timeout_rejected','receipt',{'timed_out':True}),
            ('receipt_external_cap_rejected','receipt',{'wall_seconds':180.0001}),
            ('receipt_resource_failure_rejected','receipt',{'resource_violation':'memory'}),
            ('receipt_exit_failure_rejected','receipt',{'exit_code':1}),
            ('receipt_partial_completion_rejected','receipt',{'reason':'terminated'}),
            ('receipt_other_gpu_rejected','receipt',{'gpus':[1]}),
            ('launch_gpu_environment_rejected','launch',{'environment':{'CUDA_VISIBLE_DEVICES':'GPU-other','CUBLAS_WORKSPACE_CONFIG':':4096:8'}}),
            ('launch_nondeterministic_environment_rejected','launch',{'environment':{'CUDA_VISIBLE_DEVICES':plan['target']['UUID'],'CUBLAS_WORKSPACE_CONFIG':':16:8'}}),
            ('launch_executed_argv_rejected','launch',{'command':actual_command[:-1]}),
            ('launch_manifest_hash_rejected','launch',{'job_sha256':'b'*64}),
            ('runtime_wrong_plan_rejected','runtime',{'plan_sha256':'b'*64}),
            ('runtime_wrong_worker_rejected','runtime',{'worker_sha256':'b'*64}),
            ('runtime_case_mismatch_rejected','runtime',{'case_rank':2}),
            ('runtime_shape_mismatch_rejected','runtime',{'tokens':1024}),
            ('runtime_source_scope_rejected','runtime',{'new_native_SDPA_calls':1}),
            ('runtime_outcomes_opened_rejected','runtime',{'candidate_errors_assessed':True}),
            ('runtime_precision_restore_rejected','runtime',{'flags_restored':False}),
            ('runtime_claimed_fullVJP_rejected','runtime',{'complete_VJP_qualified':True}),
            ('runtime_claimed_quality_rejected','runtime',{'training_quality':'PASS'}),
            ('runtime_claimed_promotion_rejected','runtime',{'promotion':True}),
            ('runtime_claimed_performance_rejected','runtime',{'performance_comparison':True}),
            ('runtime_cpu_owner_rejected','runtime',{'CPU_affinity':[2,3]}),
            ('runtime_lease_count_rejected','runtime',{'inherited_leases':[]}),
            ('runtime_worker_cap_rejected','runtime',{'wall_seconds':170.001}),
            ('runtime_host_cap_rejected','runtime',{'peak_RSS_bytes':8*2**30+1}),
            ('runtime_allocator_cap_rejected','runtime',{'max_allocator_reserved_bytes':3.5*2**30+1}),
            ('runtime_snapshot_missing_rejected','runtime',{'source_snapshots':{}}),
            ('actual_job_scope_rejected','prespec',{'actual_GPU_job':{**prespec['actual_GPU_job'],'path':str(directory/'other')}}),
            ('actual_gpu_plan_pin_rejected','prespec',{'actual_GPU_job':{**prespec['actual_GPU_job'],'admitted_plan_sha256':'b'*64}}),
        ):
            exercise(label,target,changes,False)
        archived = job/'sources'/pins[entry]
        original = archived.read_bytes();archived.write_bytes(original+b'\n# changed archive\n')
        exercise('archived_worker_integrity_rejected',expected=False);archived.write_bytes(original)
        original = snap.read_bytes();snap.write_bytes(original+b'\n# changed worker snapshot\n')
        exercise('executed_worker_snapshot_integrity_rejected',expected=False);snap.write_bytes(original)
        original = fixture.read_bytes();fixture.write_bytes(original+b' changed input pin')
        exercise('represented_input_pin_integrity_rejected',expected=False);fixture.write_bytes(original)
        exercise('full_positive_after_all_negative_mutations')
    elapsed = time.monotonic()-began
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    assert elapsed<=120 and rss<=2*2**30 and 'torch' not in sys.modules and 'numpy' not in sys.modules
    result = {'schema':'sft31_full_KV_reference_admission_CPU_proof_v1','status':'PASS','check_count':len(checks),'checks':checks,
        'reader_sha256':reader.sha(reader.__file__),'proof_source_sha256':reader.sha(__file__),
        'wall_seconds':elapsed,'peak_RSS_bytes':rss,'CPU_affinity':sorted(os.sched_getaffinity(0)),
        'GPU_calls':0,'Torch_imported':False,'numpy_imported':False,'actual_tensor_or_new_error_payload_read':False,
        'scope':'Synthetic complete seven-argv diagnostic and executed root-extra plan/source-archive/snapshot/receipt/runtime/pinned metadata routing. Runtime lease values are synthetic: only reader count gate is tested. No reference or native/candidate errors assessed; real kernel/numerical qualification separate.'}
    output=reader.HERE/'sft31-full-kv-reference-resume-20261008-admission-CPU-proof-v1.json'
    with output.open('x') as f:
        json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({'check_count':len(checks),'wall_seconds':elapsed,'peak_RSS_bytes':rss,'report_sha256':reader.sha(output)}))


if __name__=='__main__':
    main()
