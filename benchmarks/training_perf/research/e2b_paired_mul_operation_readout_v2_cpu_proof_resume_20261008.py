"""Tiny independent full-byte operation admission proof, no new GPU outputs."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import struct
import subprocess
import sys
import tempfile
import time

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
SOURCE=HERE/'e2b_paired_mul_operation_readout_v2_resume_20261008.py'
spec=importlib.util.spec_from_file_location('_paired_mul_CPU_reader',SOURCE)
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
began=time.monotonic();checks=[]


def check(name,value):
    if not value:raise AssertionError(name)
    checks.append(name)


def rejected(name,fn):
    try:fn()
    except (ValueError,KeyError,IndexError):checks.append(name);return
    raise AssertionError(name+' did not reject')


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2)+'\n')


def encoded(header,payload):
    raw=json.dumps(header,separators=(',',':')).encode();return struct.pack('<Q',len(raw))+raw+payload


def packed_ptx(physical):
    body=f'.target sm_{89 if physical==2 else 120}\n'
    if physical==2:body+='mov.b32 %r28, -2147450880;\n'
    for index in range(8):
        body+=f"{ 'fma' if physical==2 else 'mul' }.rn.bf16x2 %r{14+index}, %r{1+index}, %r{6+index}"+(", %r28;\n" if physical==2 else ";\n")
    return body


for physical in (2,1):
    parsed=r.compiled_semantics(packed_ptx(physical),physical)
    check(f'packedGPU{physical} RN form preserves original failed FP32 diagnostic',parsed['instruction_count']==8 and not parsed['original_FP32_instruction_gate_passed'])
for name,source in [
    ('positivezero',packed_ptx(2).replace('-2147450880','0')),
    ('wrongconstant',packed_ptx(2).replace('-2147450880','-2147483648')),
    ('reassignment',packed_ptx(2)+'mov.b32 %r28, 0;\n'),
    ('forwarduse',packed_ptx(2).replace('mov.b32 %r28, -2147450880;\n','')+'mov.b32 %r28, -2147450880;\n'),
    ('ftz',packed_ptx(2).replace('fma.rn.bf16x2','fma.rn.ftz.bf16x2',1)),
    ('relu',packed_ptx(2).replace('fma.rn.bf16x2','fma.rn.relu.bf16x2',1)),
    ('sat',packed_ptx(2).replace('fma.rn.bf16x2','fma.rn.sat.bf16x2',1)),
    ('oob',packed_ptx(2).replace('fma.rn.bf16x2','fma.rn.oob.bf16x2',1)),
    ('otherround',packed_ptx(2).replace('fma.rn.bf16x2','fma.rz.bf16x2',1)),
    ('extraF32',packed_ptx(2)+'mul.rn.f32 %f1, %f2, %f3;\n'),
    ('predicatedproduct',packed_ptx(2).replace('fma.rn.bf16x2','@%p1 fma.rn.bf16x2',1)),
    ('branch',packed_ptx(2)+'bra L0;\n')]:
    rejected('compiled semantics '+name,lambda source=source:r.compiled_semantics(source,2))
rejected('wrong packed architecture',lambda:r.compiled_semantics(packed_ptx(1),2))
interpretation=r.read(HERE/'e2b-paired-mul-resume-20261008-compiled-semantic-source-interpretation-v1.json')
actual_compiled={}
for file,digest in interpretation['PTX_sha256'].items():
    check('actual PTX source digest',r.sha(file)==digest)
    physical=2 if 'gpu2_sm89' in file else 1
    actual_compiled[file]={'sha256':digest,'independent_semantics':r.compiled_semantics(Path(file).read_text(),physical)}
check('original compiled v1 FAIL and output-unassessed chronology preserved',interpretation['original_compiled_gate'].startswith('FAIL_RETAINED') and interpretation['actual_output_bytes_assessed'] is False)


with tempfile.TemporaryDirectory(prefix='paired_mul_CPU_reader_') as temporary:
    root=Path(temporary);tiny=root/'tiny.safetensors';shape=[1,2,3]
    payload=struct.pack('<6H',0,0x8000,1,0x3f80,0xbf80,0x7f7f)*4
    header={name:{'shape':shape,'dtype':'BF16','data_offsets':[index*12,(index+1)*12]} for index,name in enumerate(sorted(r.OUTPUTS))}
    tiny.write_bytes(encoded(header,payload));good=r.scan(tiny,r.OUTPUTS,r.OUTPUTS,shape)
    check('all4 raw finite BF16 arrays signedzero subnormal maxnormal',all(value['finite'] and value['nonfinite_elements']==0 for value in good['tensors'].values()))
    check('full exact payload SHA includes signedzero bits',all(value['payload_sha256']==hashlib.sha256(payload[:12]).hexdigest() for value in good['tensors'].values()))
    for name,bits in [('positive_inf',0x7f80),('negative_inf',0xff80),('NaN',0x7fc1)]:
        tiny.write_bytes(encoded(header,struct.pack('<H',bits)+payload[2:]));value=r.scan(tiny,r.OUTPUTS,r.OUTPUTS,shape)
        check('retain '+name+' failed finite verdict',sum(v['nonfinite_elements'] for v in value['tensors'].values())==1)
    for name,edit in [('missing',lambda h:h.pop('native.gA')),('extra',lambda h:h.update(extra=h['native.gA'])),
        ('wrongdtype',lambda h:h['native.gA'].update(dtype='F32')),('wrongshape',lambda h:h['native.gU'].update(shape=[2,1,3])),
        ('overlap',lambda h:h['candidate.gU'].update(data_offsets=[0,12])),('gap',lambda h:h['candidate.gA'].update(data_offsets=[1,13]))]:
        changed=copy.deepcopy(header);edit(changed);tiny.write_bytes(encoded(changed,payload));rejected(name,lambda:r.scan(tiny,r.OUTPUTS,r.OUTPUTS,shape))
    for name,data in [('prefix',b'ab'),('truncate',encoded(header,payload[:-2])),('trailing',encoded(header,payload)+b'xx'),
        ('unbounded',struct.pack('<Q',(1<<20)+1))]:
        tiny.write_bytes(data);rejected(name,lambda:r.scan(tiny,r.OUTPUTS,r.OUTPUTS,shape))
    rejected('duplicate keys',lambda:json.loads('{"x":1,"x":2}',object_pairs_hook=r.unique))
    capture={'case':{'original_tensor_metadata':{name:{'shape':r.SHAPE,'stride':[7892*6144,6144,1],
        'dtype':'torch.bfloat16','device':'cuda:2','requires_grad':name in {'G','A','U','Z'}} for name in r.ORIGINAL}}}
    original={'tensors':{'gA':{'payload_sha256':'a'*64},'gU':{'payload_sha256':'b'*64}}}
    output_tensors={name:{'shape':r.SHAPE,'dtype':'BF16','elements':r.N,'payload_sha256':original['tensors'][name.split('.')[1]]['payload_sha256'],
        'finite':True,'nonfinite_elements':0} for name in r.OUTPUTS}
    check('six exact comparisons independently recomputed',all(r.comparisons(original['tensors'],output_tensors).values()))
    altered=copy.deepcopy(output_tensors);altered['candidate.gA']['payload_sha256']='f'*64
    check('changed candidate bytes do not silently qualify',not all(r.comparisons(original['tensors'],altered).values()))
    for physical in (2,1):
        jobpath=root/f'GPU{physical}';worker=jobpath/'worker';worker.mkdir(parents=True)
        source_worker=HERE/'e2b_paired_mul_operation_resume_20261008.py';kernel=HERE/'e2b_paired_mlp_mul_resume_20261008.py'
        resources={'physical_GPU':physical,'max_GPU_GiB':2,'max_allocator_GiB':1.5,'CPU_threads':2,'torch_threads':1,
            'RAM_GiB':4,'worker_timeout_seconds':110,'external_timeout_seconds':120}
        plan={'dispatch_admitted':True,'source_sha256':{str(source_worker):r.sha(source_worker),str(kernel):r.sha(kernel)},
            'candidate':str(kernel),'worker_sha256':r.sha(source_worker),'capture_admission':{'path':'synthetic_capture','sha256':r.CAPTURE_SHA},
            'fixture':{'path':'synthetic_fixture','sha256':r.FIXTURE_SHA,'header_sha256':'h'*64},'resources':resources,
            'uuid':f'GPU-synthetic{physical}','GPU_capability':[8,9] if physical==2 else [12,0],
            'torch_version':'2.13.0+cu130','torch_commit':'cf30153c4c131c8164ee7798e5022d810682e2cb'}
        preppath=root/f'prep{physical}.json';planpath=root/f'plan{physical}.json';manifestpath=root/f'manifest{physical}.json'
        prep=copy.deepcopy(plan);prep.update(dispatch_admitted=False,capture_admission=None,fixture=None)
        write(preppath,prep);write(planpath,plan);digest=r.sha(planpath)
        for directory in (jobpath/'sources',worker/'sources'):
            directory.mkdir()
            for name,value in plan['source_sha256'].items():(directory/value).write_bytes(Path(name).read_bytes())
        (jobpath/'sources'/digest).write_bytes(planpath.read_bytes());write(worker/'executed-plan.json',plan)
        job={'label':f'synthetic{physical}','gpus':[physical],'cpu_threads':2,'worker_threads':1,'max_ram_gib':4,'timeout_seconds':120,
             'max_gpu_memory_mib':{str(physical):2048},'command':['python',str(source_worker),'--run','--plan',str(planpath),'--output','{output}'],
             'source_sha256':{**plan['source_sha256'],str(planpath):digest}}
        write(manifestpath,job);write(jobpath/'job.json',job)
        actual=[v.replace('{output}',str(worker)) for v in job['command']]
        write(jobpath/'launch.json',{'command':actual,'gpus':[physical],'uuids':[plan['uuid']],'cores':[36,37],
            'job_sha256':r.sha(jobpath/'job.json'),'source_sha256':job['source_sha256']})
        receipt={'command':actual,'gpus':[physical],'exit_code':0,'reason':'completed','timed_out':False,'wall_seconds':5.}
        write(jobpath/'receipt.json',receipt)
        cache=worker/'triton-cache';cache.mkdir();ptx=cache/'kernel.ptx'
        ptx.write_text(packed_ptx(physical))
        (cache/'kernel.cubin').write_bytes(b'synthetic_opaque_cubin')
        artifacts={str(p.relative_to(worker)):{'sha256':r.sha(p),'bytes':p.stat().st_size} for p in cache.iterdir()}
        runtime={'schema':'e2b_paired_mul_operation_runtime_v1','completed':True,'plan_sha256':digest,'worker_sha256':r.sha(source_worker),
            'source_sha256':plan['source_sha256'],'capture_admission':plan['capture_admission'],'fixture':plan['fixture'],
            'physical_GPU':physical,'GPU_capability':plan['GPU_capability'],'visible_UUID':plan['uuid'],'actual_CUDA_UUID':plan['uuid'],
            'logical_device':0,'CPU_affinity':[36,37],'torch_threads':1,'torch_interop_threads':1,'torch_version':plan['torch_version'],
            'torch_commit':plan['torch_commit'],'wall_seconds':4.,'peak_RSS_bytes':1000,'peak_allocated_GPU_bytes':1000,'peak_reserved_GPU_bytes':1000,
            'loaded_original_tensors':['A','U','gZ','gA','gU'],'loaded_G_or_Z':False,'original_input_metadata':capture['case']['original_tensor_metadata'],
            'input_packing':{name:{'original_stride':[7892*6144,6144,1],'packed_stride':[7892*6144,6144,1],
                'represented_bytes_exact':True,'materialized':False} for name in ('A','U','gZ')},'JIT_artifacts':artifacts,
            'PTX_instruction_diagnostics':{'triton-cache/kernel.ptx':{'sha256':r.sha(ptx),'FP32_multiply_instruction_count':0,'BF16_RNE_conversion_present':False}},
            **{key:0 for key in ('full_model_loads','training_calls','optimizer_calls','performance_timing_calls','kernel_integrations')},'automatic_promotion':False}
        runtimepath=worker/'paired-mul-operation-runtime.json';write(runtimepath,runtime)
        proofpath=worker/'paired-mul-operation.safetensors';proofpath.write_bytes(b'synthetic_big_arrays')
        flags=r.comparisons(original['tensors'],output_tensors)
        result={'schema':'e2b_paired_mul_operation_v1','plan_sha256':digest,'worker_sha256':r.sha(source_worker),
            'capture_admission':plan['capture_admission'],'fixture':plan['fixture'],'physical_GPU':physical,'GPU_capability':plan['GPU_capability'],
            'proof':{'path':str(proofpath),'sha256':r.sha(proofpath),'tensors':{name:{k:value[k] for k in ('shape','dtype','elements','payload_sha256','finite')}
                for name,value in output_tensors.items()}},'runtime':{'path':str(runtimepath),'sha256':r.sha(runtimepath)},
            'comparison_policy':'ALL_FULL_BF16_BYTES_EXACT_AND_FINITE_NO_TOLERANCE','full_comparisons':flags,
            'finite':{name:True for name in r.OUTPUTS},'all_required_operation_checks_pass':True,'status':'FULL_BF16_BYTES_EXACT_FINITE',
            'independent_CPU_receipt_and_full_proof_readout_required':True,'performance_evidence':False,'training_quality_evidence':False,'automatic_promotion':False}
        resultpath=worker/'paired-mul-operation.json';write(resultpath,result)
        binding={'physical_GPU':physical,'job':str(jobpath),'manifest':str(manifestpath),'admitted_plan':str(planpath),'preparation':str(preppath)}
        for key in ('manifest','admitted_plan','preparation'):binding[key+'_sha256']=r.sha(binding[key])
        reader_plan={'operation_worker_sha256':r.sha(source_worker),'capture_admission':plan['capture_admission'],'fixture':plan['fixture']}
        actual_scan=r.scan;r.scan=lambda *args,**kwargs:{'path':str(proofpath),'header_sha256':'synthetic','bytes':1,'tensors':copy.deepcopy(output_tensors)}
        try:
            answer=r.analyze_job(binding,reader_plan,capture,original)
            check(f'complete synthetic GPU{physical} launch/source/resource/runtime/JIT/fullproof admission',answer['eligible_for_component_timing'])
            for name,file,edit in [('receipt_budget',jobpath/'receipt.json',lambda d:d.update(wall_seconds=120.01)),
                ('receipt_failure',jobpath/'receipt.json',lambda d:d.update(exit_code=1)),
                ('CPU_affinity',jobpath/'launch.json',lambda d:d.update(cores=[38,39]))]:
                prior=json.loads(file.read_text());bad=copy.deepcopy(prior);edit(bad);write(file,bad)
                rejected(f'GPU{physical} '+name,lambda:r.analyze_job(binding,reader_plan,capture,original));write(file,prior)
            for name,edit in [('wrong_UUID',lambda d:d.update(actual_CUDA_UUID='GPU-foreign')),('wrong_arch',lambda d:d.update(GPU_capability=[9,0])),
                ('RAM',lambda d:d.update(peak_RSS_bytes=4*2**30+1)),('allocator',lambda d:d.update(peak_allocated_GPU_bytes=1.5*2**30+1)),
                ('negative_peak',lambda d:d.update(peak_reserved_GPU_bytes=-1)),
                ('wall',lambda d:d.update(wall_seconds=110.01)),('math_threads',lambda d:d.update(torch_threads=2)),
                ('packing',lambda d:d['input_packing']['gZ'].update(represented_bytes_exact=False)),
                ('training',lambda d:d.update(training_calls=1))]:
                bad=copy.deepcopy(runtime);edit(bad);write(runtimepath,bad)
                rejected(f'GPU{physical} runtime '+name,lambda:r.analyze_job(binding,reader_plan,capture,original));write(runtimepath,runtime)
            ptx.write_text(ptx.read_text()+'fma.rn.f32 %f1,%f2,%f3,%f4;\n')
            rejected(f'GPU{physical} changed raw PTX artifact',lambda:r.analyze_job(binding,reader_plan,capture,original))
            ptx.write_text(packed_ptx(physical))
            old=copy.deepcopy(output_tensors);output_tensors['candidate.gA']['payload_sha256']='f'*64
            bad=copy.deepcopy(result);bad['proof']['tensors']['candidate.gA']['payload_sha256']='f'*64
            bad.update(full_comparisons=r.comparisons(original['tensors'],output_tensors),all_required_operation_checks_pass=False,
                status='FULL_BYTE_OR_FINITE_FAILURE_RETAINED');write(resultpath,bad)
            check(f'GPU{physical} original strict byte failure retained no promotion',not r.analyze_job(binding,reader_plan,capture,original)['eligible_for_component_timing'])
            output_tensors=old;write(resultpath,result)
        finally:r.scan=actual_scan
    proc=subprocess.run([sys.executable,str(SOURCE)],capture_output=True,text=True,check=True)
    check('defaultoff no new arrays/framework/GPU',json.loads(proc.stdout)['tensor_payload_reads']==0)
    held=root/'held.json';write(held,{'dispatch_admitted':False});destination=root/'never.json'
    proc=subprocess.run([sys.executable,str(SOURCE),'--run','--plan',str(held),'--output',str(destination)],capture_output=True,text=True)
    check('held reader rejects before arrays or output',proc.returncode!=0 and 'preparation-only' in proc.stderr and not destination.exists())
check('zero framework/model imports',not any(name=='torch' or name.startswith(('torch.','triton','numpy','safetensors','transformers')) for name in sys.modules))
report={'schema':'e2b_paired_mul_operation_readout_CPU_proof_v2','status':'PASS','reader_sha256':r.sha(SOURCE),
    'proof_source_sha256':r.sha(__file__),'checks':checks,'check_count':len(checks),'actual_operation_outputs_read':False,
    'synthetic_large_output_scan_stubbed':True,'actual_compiled_PTX_source_read':True,'actual_compiled_semantics':actual_compiled,'scope':'Real tiny full BF16 parser + synthetic two-architecture archive/runtime/JIT/admission/failure tests; no new operation arrays or errors.',
    'CPU_resources':{'affinity':sorted(os.sched_getaffinity(0)),'wall_seconds':time.monotonic()-began,
        'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'RAM_cap_GiB':2,'Torch_imports':0,'GPU_calls':0}}
with (HERE/'e2b-paired-mul-operation-readout-resume-20261008-cpu-proof-v2.json').open('x') as stream:json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
print(json.dumps({'status':'PASS','checks':len(checks),'CPU_resources':report['CPU_resources']}))
