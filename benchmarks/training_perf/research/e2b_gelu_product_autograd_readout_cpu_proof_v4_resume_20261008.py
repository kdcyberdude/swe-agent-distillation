"""Synthetic stream/bit/constructed-row/admission proof; no real tensor reads."""
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import struct
import subprocess
import sys
import tempfile
import time
import e2b_gelu_product_autograd_readout_v3_resume_20261008 as reader


def main():
    began=time.monotonic();assert sorted(os.sched_getaffinity(0))==[38,39]
    checks=[]
    def check(n,condition):assert condition,n;checks.append(n)
    def reject(n,callback):
        try:callback()
        except (ValueError,AssertionError,KeyError):checks.append(n);return
        raise AssertionError(n+' accepted')
    check('no_frameworks_on_import',all(n not in sys.modules for n in ('torch','triton','numpy')))
    off=subprocess.run([sys.executable,reader.__file__],capture_output=True,text=True,check=True)
    check('actual_default_off_no_tensor_framework_GPU',json.loads(off.stdout)=={'dispatch_admitted':False,'Torch_imported':False,'tensor_payload_reads':0,'GPU_calls':0})
    allbits=b''.join(struct.pack('<H',n) for n in range(65536))
    check('finite_scanner_all65536_BF16_patterns',reader.count_nonfinite(allbits)==sum(n&0x7f80==0x7f80 for n in range(65536)))
    for n,words in [('signed_zero_subnormal_finite',[0,0x8000,1,0x8001,0x7f7f,0xff7f]),
        ('positive_negative_inf_and_NaN',[0x7f80,0xff80,0x7fc0,0xffff]),('overlapping_odd_offset_pattern',[0x8000,0x7fff,0x3f80])]:
        data=b''.join(struct.pack('<H',v) for v in words)
        check(n,reader.count_nonfinite(data)==sum(v&0x7f80==0x7f80 for v in words))
    reject('unaligned_word_chunk_rejected',lambda:reader.count_nonfinite(b'\0'))
    with tempfile.TemporaryDirectory(prefix='e2b-gelu-autograd-readout-') as name:
        directory=Path(name);file=directory/'toy.safetensors';shape=[1,3,4]
        words=[0,0x8000,0x3f80,0x4000,0x4040,0x4080,0x40a0,0x40c0,0x40e0,0x4100,0x4110,0x4120]
        payload=b''.join(struct.pack('<H',v) for v in words)
        def tensor_file(entries,payloads):
            header=json.dumps(entries).encode();header+=b' '*((-len(header))%8)
            file.write_bytes(struct.pack('<Q',len(header))+header+b''.join(payloads))
        entry={'dtype':'BF16','shape':shape,'data_offsets':[0,len(payload)]}
        tensor_file({'A':entry},[payload]);info=reader.scan(file,{'A'},shape)
        check('full_toy_header_payload_hash_finite',info['tensors']['A']['finite'] and info['tensors']['A']['payload_sha256']==hashlib.sha256(payload).hexdigest())
        check('original_prefix_bytes',reader.logical_digest(file,info['base'],entry,2,1)==hashlib.sha256(payload[:16]).hexdigest())
        duplicate=payload[:8]*2+payload[8:16]*2
        check('wide_features_duplicated_per_row_exact',reader.logical_digest(file,info['base'],entry,2,2)==hashlib.sha256(duplicate).hexdigest())
        check('whole_prefix_duplication_does_not_match',hashlib.sha256(duplicate).hexdigest()!=hashlib.sha256(payload[:16]*2).hexdigest())
        reject('prefix_beyond_actual_rows_rejected',lambda:reader.logical_digest(file,info['base'],entry,4,1))
        reject('unsupported_width_repeat_rejected',lambda:reader.logical_digest(file,info['base'],entry,2,3))
        reject('foreign_tensor_names_rejected',lambda:reader.scan(file,{'B'},shape))
        reject('foreign_shape_rejected',lambda:reader.scan(file,{'A'},[1,2,4]))
        tensor_file({'A':{**entry,'dtype':'F32'}},[payload]);reject('wrong_dtype_rejected',lambda:reader.scan(file,{'A'},shape))
        tensor_file({'A':{**entry,'data_offsets':[1,25]}},[payload]);reject('gapped_extent_rejected',lambda:reader.scan(file,{'A'},shape))
        tensor_file({'A':entry},[payload[:-2]]);reject('truncated_payload_rejected',lambda:reader.scan(file,{'A'},shape))
        tensor_file({'A':entry},[payload+b'\0\0']);reject('trailing_payload_rejected',lambda:reader.scan(file,{'A'},shape))
        tensor_file({'A':entry},[struct.pack('<H',0x7f80)+payload[2:]]);check('one_nonfinite_bit_pattern_retained',reader.scan(file,{'A'},shape)['tensors']['A']['nonfinite_elements']==1)
        reject('duplicate_JSON_tensor_key_rejected',lambda:reader.unique([('A',1),('A',2)]))
        hashes={n:'a'*64 for n in reader.OUTPUTS};represented={n:'a'*64 for n in ('A','Z','gU')}
        full,captured=reader.byte_matches(hashes,represented);check('ten_array_whole_byte_positive',all(full.values()) and all(captured.values()))
        for n in ('candidate.Z','candidate.gG','candidate.gU'):
            altered={**hashes,n:'b'*64};full,_=reader.byte_matches(altered,represented);check(n+'_byte_mismatch_retained',not full[n.split('.')[1]])
        for n in ('A','Z','gU'):
            full,captured=reader.byte_matches(hashes,{**represented,n:'b'*64});check(n+'_represented_original_mismatch_retained',not captured[n])
        zeros={**hashes,'candidate.Z':hashlib.sha256(struct.pack('<H',0x8000)).hexdigest(),'native.Z':hashlib.sha256(struct.pack('<H',0)).hexdigest()}
        check('signed_zero_rawbytes_are_distinct',not reader.byte_matches(zeros,represented)[0]['Z'])
        template=reader.read(reader.HERE/'e2b-gelu-product-autograd-resume-20261008-preparation-v1.json')
        prep_path,plan_path=directory/'preparation.json',directory/'admitted-plan.json'
        def save(path,value):path.write_text(json.dumps(value,sort_keys=True))
        save(prep_path,template);plan=copy.deepcopy(template);plan.update(dispatch_admitted=True,default_off=False,admitted_plan_path=str(plan_path),root_source_admission={'synthetic':True})
        save(plan_path,plan);plan_sha=reader.sha(plan_path)
        job=directory/'e2b_gelu_product_autograd_resume_20261008_gpu1_gpu4_v2';worker=job/'worker';worker.mkdir(parents=True);(job/'sources').mkdir()
        pins={**plan['source_sha256'],str(plan_path):plan_sha}
        for path,digest in pins.items():(job/'sources'/digest).write_bytes(Path(path).read_bytes())
        (worker/'executed-plan.json').write_bytes(plan_path.read_bytes())
        command=[str(reader.ROOT/'benchmarks/.venv/bin/python'),str(reader.WORKER),'--plan',str(plan_path),'--output','{output}','--run']
        actual=[n.replace('{output}',str(worker)) for n in command]
        manifest={'label':job.name,'kind':'diagnostic','diagnostic_timing':True,'environment':{},'gpus':[1,4],'cpu_threads':1,'worker_threads':1,
            'max_ram_gib':8,'timeout_seconds':180,'max_gpu_memory_mib':{'1':4096,'4':4096},'source_sha256':pins,'command':command,'decision':'synthetic admission'}
        save(job/'job.json',manifest);save(directory/'manifest.json',manifest)
        binding={'job':str(job),'manifest':{'path':str(directory/'manifest.json'),'sha256':reader.sha(directory/'manifest.json')},
            'admitted_plan':{'path':str(plan_path),'sha256':plan_sha},'preparation':{'path':str(prep_path),'sha256':reader.sha(prep_path)},
            'root_metadata':{n:v for n,v in plan.items() if n not in template}}
        cpuplan={'operation':binding,'expected_job_label':job.name,'operation_preparation':binding['preparation']}
        launch={'job_sha256':reader.sha(job/'job.json'),'source_sha256':pins,'command':actual,'decision':manifest['decision'],
            'gpus':[1,4],'uuids':reader.UUIDS,'cores':[0],'environment':{'CUDA_VISIBLE_DEVICES':','.join(reader.UUIDS)},'boot_id':template['current_boot']}
        receipt={'label':job.name,'command':actual,'decision':manifest['decision'],'gpus':[1,4],'reason':'completed','exit_code':0,
            'timed_out':False,'resource_violation':None,'wall_seconds':10}
        runtime={'schema':'e2b_gelu_product_autograd_operation_result_v1','status':'COMPLETED_FULL_LOCAL_VJP_BYTE_SCREEN',
            'plan_sha256':plan_sha,'worker_sha256':reader.WORKER_SHA,'CPU_affinity':[0],'inherited_leases':[3,4,5],
            'wall_seconds':9,'peak_RSS_bytes':2**20,'stages':[{'physical_GPU':g,'case':n,'tokens':t,'repeat_width':r} for g in (1,4) for n,t,r in reader.CASES]}
        runtime.update({n:False for n in ('higher_order_autograd_qualified','actual_wide_model_inputs_captured','native_backward_arithmetic_changed',
            'performance_qualified','training_quality_qualified','automatic_promotion')})
        def exercise(n,target=None,changes=None,rejected=False):
            objects={'launch':copy.deepcopy(launch),'receipt':copy.deepcopy(receipt),'runtime':copy.deepcopy(runtime),'plan':copy.deepcopy(cpuplan)}
            if target:objects[target].update(changes)
            save(job/'launch.json',objects['launch']);save(job/'receipt.json',objects['receipt']);save(worker/'autograd-operation.json',objects['runtime'])
            if rejected:reject(n,lambda:reader.admit(objects['plan']))
            else:reader.admit(objects['plan']);checks.append(n)
        exercise('actual_preparation_full_root_v2_admission_positive')
        for n,target,changes in (
            ('wrong_expected_job_label','plan',{'expected_job_label':'other'}),
            ('substituted_prospective_GPU_preparation','plan',{'operation_preparation':{'path':'other','sha256':'b'*64}}),
            ('wrong_boot_epoch','launch',{'boot_id':'other-boot'}),
            ('wrong_source_launch','launch',{'source_sha256':{}}),
            ('wrong_executed_argv','launch',{'command':actual[:-1]}),
            ('wrong_visible_UUID_order','launch',{'environment':{'CUDA_VISIBLE_DEVICES':','.join(reversed(reader.UUIDS))}}),
            ('wrong_physical_GPU_allocation','receipt',{'gpus':[1,3]}),
            ('wrong_CPU_count','launch',{'cores':[0,1]}),
            ('external_timeout','receipt',{'wall_seconds':180.001}),
            ('resource_violation','receipt',{'resource_violation':'memory'}),
            ('worker_timeout','runtime',{'wall_seconds':170.001}),
            ('worker_RAM_cap','runtime',{'peak_RSS_bytes':8*2**30+1}),
            ('wrong_worker_source','runtime',{'worker_sha256':'b'*64}),
            ('wrong_actual_plan','runtime',{'plan_sha256':'b'*64}),
            ('wrong_CPU_affinity','runtime',{'CPU_affinity':[1]}),
            ('missing_GPU_lease','runtime',{'inherited_leases':[3,4]}),
            ('duplicate_lease_descriptors','runtime',{'inherited_leases':[3,4,4]}),
            ('noninteger_lease_descriptor','runtime',{'inherited_leases':[3,4,'5']}),
            ('case_order_changed','runtime',{'stages':list(reversed(runtime['stages']))}),
            ('new_higher_order_claim','runtime',{'higher_order_autograd_qualified':True}),
            ('new_actual_wide_claim','runtime',{'actual_wide_model_inputs_captured':True}),
            ('new_backward_arithmetic_claim','runtime',{'native_backward_arithmetic_changed':True}),
            ('new_performance_claim','runtime',{'performance_qualified':True}),
            ('new_training_quality_claim','runtime',{'training_quality_qualified':True}),
            ('new_promotion_claim','runtime',{'automatic_promotion':True}),
        ):exercise(n,target,changes,True)
        source=job/'sources'/pins[str(reader.WORKER)];saved=source.read_bytes();source.write_bytes(saved+b'\n# mutated\n')
        exercise('archived_worker_change_rejected',rejected=True);source.write_bytes(saved)
        exercise('complete_positive_after_negative_mutations')
        actual_manifest_path=reader.HERE/'e2b-gelu-product-autograd-resume-20261008-manifest-v2.json'
        actual_plan_path=reader.HERE/'e2b-gelu-product-autograd-resume-20261008-admitted-plan-v2.json'
        actual_prep_path=reader.HERE/'e2b-gelu-product-autograd-resume-20261008-preparation-v1.json'
        exact_manifest=reader.read(actual_manifest_path);exact_plan=reader.read(actual_plan_path);exact_prep=reader.read(actual_prep_path)
        for path,digest in exact_manifest['source_sha256'].items():
            (job/'sources'/digest).write_bytes(Path(path).read_bytes())
        (job/'job.json').write_bytes(actual_manifest_path.read_bytes());save(worker/'executed-plan.json',exact_plan)
        exact_command=[n.replace('{output}',str(worker)) for n in exact_manifest['command']]
        exact_binding={'job':str(job),'manifest':{'path':str(actual_manifest_path),'sha256':reader.sha(actual_manifest_path)},
            'admitted_plan':{'path':str(actual_plan_path),'sha256':reader.sha(actual_plan_path)},
            'preparation':{'path':str(actual_prep_path),'sha256':reader.sha(actual_prep_path)},
            'root_metadata':{n:v for n,v in exact_plan.items() if n not in exact_prep}}
        exact_cpu={'operation':exact_binding,'expected_job_label':job.name,'operation_preparation':exact_binding['preparation']}
        save(job/'launch.json',{**launch,'job_sha256':reader.sha(job/'job.json'),'source_sha256':exact_manifest['source_sha256'],
            'command':exact_command,'decision':exact_manifest['decision']})
        save(job/'receipt.json',{**receipt,'command':exact_command,'decision':exact_manifest['decision']})
        save(worker/'autograd-operation.json',{**runtime,'plan_sha256':reader.sha(actual_plan_path)})
        reader.admit(exact_cpu);checks.append('EXACT_actual_v2_manifest_plan_root2extras_sourceclosure_positive')
        reject('actualv2_unknown_root_metadata_rejected',lambda:reader.admit({**exact_cpu,'operation':{**exact_binding,
            'root_metadata':{**exact_binding['root_metadata'],'unexpected':True}}}))
    elapsed=time.monotonic()-began;rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    check('boundedCPU2_RAM2GiB_120s_no_framework_GPU_payload',elapsed<=120 and rss<=2*2**30 and all(n not in sys.modules for n in ('torch','triton','numpy')))
    result={'schema':'e2b_gelu_product_autograd_readout_CPU_proof_v4','status':'PASS','check_count':len(checks),'checks':checks,
        'reader_sha256':reader.sha(reader.__file__),'proof_source_sha256':reader.sha(__file__),'CPU_affinity':sorted(os.sched_getaffinity(0)),
        'wall_seconds':elapsed,'peak_RSS_bytes':rss,'GPU_calls':0,'framework_imports':0,'actual_fixture_or_future_output_payload_reads':0,
        'scope':'Exhaustive65536word finite scanner, synthetic header/extent/fullbyte/rowprefix/featureduplication and actual preparation-shaped source/archive/rootmetadata/runtime/cost/epoch admission. No autograd math execution or future full numerical output assessment.'}
    output=reader.HERE/'e2b-gelu-product-autograd-readout-resume-20261008-CPU-proof-v4.json'
    with output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'checks':len(checks),'wall_seconds':elapsed,'peak_RSS_bytes':rss,'sha256':reader.sha(output)}))


if __name__=='__main__':main()
