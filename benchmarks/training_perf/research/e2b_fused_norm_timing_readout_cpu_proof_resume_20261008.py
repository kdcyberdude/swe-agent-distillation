"""Tiny stdlib synthetic archive proof; never reads actual timing payloads."""
import ast
import copy
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

HERE=Path(__file__).resolve().parent
WORKER=HERE/'e2b_fused_norm_timing_readout_resume_20261008.py'
spec=importlib.util.spec_from_file_location('norm_timing_reader',WORKER)
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
began=time.monotonic();checks=[]
def passed(name,fn):
    fn();checks.append({'name':name,'pass':True})
def rejected(name,fn):
    try:fn()
    except (ValueError,KeyError,TypeError,IndexError):checks.append({'name':name,'pass':True});return
    raise AssertionError('Invalid synthetic evidence accepted: '+name)
def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2)+'\n')

base=r.read(HERE/'e2b-fused-norm-timing-resume-20261008-admitted-plan-v3.json')
blocks=[{'arm':arm,'cycle':i//4,'position':i%4,'iterations':128,
    'cuda_event_ms':12.8 if arm=='native' else 6.4,
    'synchronized_wall_ms':25.6 if arm=='native' else 12.8}
    for i,arm in enumerate(r.SCHEDULE*3)]
passed('independent_ABBA_medians_complete_calls',lambda:r.require(
    r.raw_summary(blocks)['native_over_candidate']=={'cuda_event_ms':2.,'synchronized_wall_ms':2.}
    and r.raw_summary(blocks)['complete_calls_per_arm']==768,'medians'))
for field,value in [('cycle',7),('position',2),('arm','candidate'),('iterations',64),
                    ('cuda_event_ms',float('nan')),('synchronized_wall_ms',0)]:
    bad=copy.deepcopy(blocks);bad[0][field]=value
    rejected('wrong_raw_'+field,lambda bad=bad:r.raw_summary(bad))
rejected('eight_blocks_not_declared_protocol',lambda:r.raw_summary(blocks[:8]))
def case(expected,early=False):
    meta=expected['capture_metadata'];raw=copy.deepcopy(blocks[:4] if early else blocks)
    if early:
        for block in raw:
            if block['arm']=='candidate':
                block.update(cuda_event_ms=16.1,synchronized_wall_ms=32.1)
    return {'kind':expected['kind'],'module':expected['module'],'shape':meta['shape'],
        'input_stride':meta['stride'],'incoming_stride':meta['incoming_stride'],
        'with_scale':meta['with_scale'],'eps':meta['eps'],
        'packing':{'X_is_contiguous':True,'gY_is_contiguous':True,
            'X_contiguous_same_storage':True,'gY_contiguous_same_storage':True,
            'candidate_packing_in_every_complete_call':True},
        'calls':{'native':4+len(raw)//2*128,'candidate':4+len(raw)//2*128},
        'warmup_and_compile_seconds':.01,'peak_allocator_bytes':123456,
        'blocks':raw,'summary':r.raw_summary(raw),'early_stopped_clearly_slower':early,
        'weight_gradients':False,'optimizer_or_training_calls':0}
sample=case(base['cases'][3])
passed('singleton_stride_actual_packing_and_complete_cost',lambda:r.assess_case(sample,base['cases'][3]))
passed('declared_strict_first_cycle_earlystop',lambda:r.assess_case(case(base['cases'][0],True),base['cases'][0]))
for name,change in [('stale_summary',lambda d:d['summary']['native_over_candidate'].update(cuda_event_ms=3.)),
    ('lost_packing',lambda d:d['packing'].update(candidate_packing_in_every_complete_call=False)),
    ('missing_complete_call',lambda d:d['calls'].update(candidate=767)),
    ('wrong_layout',lambda d:d.update(incoming_stride=[1,2,3,4])),
    ('weight_gradient',lambda d:d.update(weight_gradients=True)),
    ('allocator_over_cap',lambda d:d.update(peak_allocator_bytes=4*2**30)),
    ('undeclared_earlystop',lambda d:d.update(early_stopped_clearly_slower=True))]:
    bad=copy.deepcopy(sample);change(bad)
    rejected(name,lambda bad=bad:r.assess_case(bad,base['cases'][3]))
border=case(base['cases'][0],True)
for block in border['blocks']:
    if block['arm']=='candidate':block['synchronized_wall_ms']=32.
border['summary']=r.raw_summary(border['blocks'])
rejected('exact125percent_boundary_cannot_stop',lambda:r.assess_case(border,base['cases'][0]))

with tempfile.TemporaryDirectory(prefix='norm-timing-readout-proof-') as temp:
    path=Path(temp)/r.LABEL;worker=path/'worker';sources=path/'sources'
    worker.mkdir(parents=True);sources.mkdir()
    plan=copy.deepcopy(base);plan['source_sha256']={}
    expected={'python':'/synthetic/python','worker':'/synthetic/timing.py','GPU_plan':'/synthetic/admitted.json',
        'kernel_sha256':'','capture_sha256':r.CAPTURE_SHA,'fixture_sha256':'','worker_sha256':''}
    def archive(name,data):
        file=path/'scratch';file.write_bytes(data);digest=r.sha(file)
        (sources/digest).write_bytes(data);plan['source_sha256'][name]=digest;file.unlink();return digest
    expected['worker_sha256']=archive(expected['worker'],b'synthetic frozen timing source')
    plan['kernel']='/synthetic/kernel.py';expected['kernel_sha256']=archive(plan['kernel'],b'synthetic kernel')
    plan['fixture']='/synthetic/input.safetensors';expected['fixture_sha256']=archive(plan['fixture'],b'BF16 input bytes')
    for physical in (2,1):
        name='/synthetic/accuracy'+str(physical)+'.json'
        accuracy={'schema':'e2b_norm_fp64_accuracy_readout_v1','status':'SCOPED_NUMERICAL_PASS',
            'both_arms_all_initial_and_supplementary_gates_pass':True,'eligible_for_component_timing':True,
            'native_qualified':True,'candidate_qualified':True,'GPU_physical_id':physical,
            'GPU_UUID':plan['uuids'][physical],'GPU_capability':plan['device_capabilities'][str(physical)],
            'candidate_kernel_sha256':expected['kernel_sha256'],'capture_admission_sha256':expected['capture_sha256'],
            'fixture_sha256':expected['fixture_sha256'],'policy_sha256':plan['accuracy_policy_sha256'],
            'evidence_sha256':{plan['accuracy_reader']:plan['accuracy_reader_sha256']}}
        digest=archive(name,json.dumps(accuracy).encode())
        plan['accuracy_admissions'][str(physical)]={'path':name,'sha256':digest}
    planfile=path/'plan';write(planfile,plan);expected['GPU_plan_sha256']=r.sha(planfile)
    (sources/expected['GPU_plan_sha256']).write_bytes(planfile.read_bytes());planfile.unlink()
    command=[expected['python'],expected['worker'],'--plan',expected['GPU_plan'],'--output','{output}','--run']
    actual=[a.replace('{output}',str(worker)) for a in command]
    job={'label':r.LABEL,'kind':'performance','gpus':list(range(6)),'cpu_threads':2,'worker_threads':1,
        'max_ram_gib':4,'timeout_seconds':120,'max_gpu_memory_mib':r.CAPS,'dispatch_admitted':True,
        'automatic_promotion':False,'diagnostic_timing':False,'command':command,'decision':'synthetic controlled timing',
        'source_sha256':{**plan['source_sha256'],expected['GPU_plan']:expected['GPU_plan_sha256']}}
    write(path/'job.json',job);expected['manifest_sha256']=r.sha(path/'job.json')
    launch={'job_sha256':expected['manifest_sha256'],'source_sha256':job['source_sha256'],
        'gpus':list(range(6)),'uuids':plan['uuids'],'cores':[36,37],'pid':123,'command':actual,
        'decision':job['decision'],'started_utc':'2026-10-08T00:00:00+00:00',
        'environment':{'CUDA_VISIBLE_DEVICES':','.join(plan['uuids']),'CUDA_DEVICE_ORDER':'PCI_BUS_ID',
            'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}}
    receipt={'label':r.LABEL,'reason':'completed','exit_code':0,'timed_out':False,'wall_seconds':20.,
        'command':actual,'gpus':list(range(6)),'decision':job['decision'],
        'finished_utc':'2026-10-08T00:00:20+00:00'}
    def snap(second):return {'utc':f'2026-10-08T00:00:{second:02d}+00:00',
        'training_boards':[{'uuid':uuid,'index':str(i)} for i,uuid in enumerate(plan['uuids'])],
        'compute_processes':[{'pid':123,'uuid':plan['uuids'][2],'used_gpu_memory_mib':'100'}]}
    devices=[]
    for index,physical in enumerate((2,1)):
        devices.append({'physical_GPU':physical,'UUID':plan['uuids'][physical],
            'capability':plan['device_capabilities'][str(physical)],'snapshot_before':snap(2+index*4),
            'snapshot_after':snap(5+index*4),'cases':[case(v) for v in plan['cases']]})
    cache=worker/'triton-cache';cache.mkdir();(cache/'prototype.cubin').write_bytes(b'synthetic CUDA binary')
    artifacts={'triton-cache/prototype.cubin':{'sha256':r.sha(cache/'prototype.cubin'),
        'bytes':(cache/'prototype.cubin').stat().st_size}}
    result={'schema':'e2b_fused_norm_complete_timing_v2','status':'CONTROLLED_OPERATION_TIMING_COMPLETED',
        'automatic_promotion':False,'training_calls':0,'plan_sha256':expected['GPU_plan_sha256'],
        'kernel_sha256':expected['kernel_sha256'],'capture_admission_sha256':expected['capture_sha256'],
        'fixture_sha256':expected['fixture_sha256'],'reserved_physical_GPUs':list(range(6)),
        'execution_order':[2,1],'devices':devices,'snapshot_before':snap(1),'snapshot_after':snap(10),
        'timing_protocol':{'ABBA_schedule':list(r.SCHEDULE),'iterations_per_block':128,
            'planned_ABBA_cycles':3,'warmups_per_arm':4},
        'CPU_resources':{'affinity':[36,37],'max_threads':2,'wall_seconds':12.,'peak_RSS_bytes':1024,
            'RAM_cap_GiB':4,'worker_timeout_seconds':112},'JIT_artifacts':artifacts,
        'accuracy_prerequisite':{str(physical):{**plan['accuracy_admissions'][str(physical)],
            'physical_GPU':physical,'GPU_UUID':plan['uuids'][physical],
            'GPU_capability':plan['device_capabilities'][str(physical)]} for physical in (2,1)}}
    runtime={'schema':'e2b_fused_norm_timing_runtime_v2','status':'COMPLETED','automatic_promotion':False,
        'kernel_sha256':result['kernel_sha256'],'fixture_sha256':result['fixture_sha256'],
        'devices':devices,'snapshot_before':result['snapshot_before']}
    def restore():
        for name,value in [('job.json',job),('launch.json',launch),('receipt.json',receipt)]:write(path/name,value)
        write(worker/'norm-timing.json',result);write(worker/'norm-timing-runtime.json',runtime)
    restore()
    passed('full_tiny_archive_receipt_runtime_JIT_two_arch_fourcase_admission',lambda:r.analyze(path,expected))
    for name,key,change in [('receipt_over_original120s','receipt.json',lambda d:d.update(wall_seconds=120.01)),
        ('resource_violation','receipt.json',lambda d:d.update(resource_violation={'ram':True})),
        ('failed_receipt','receipt.json',lambda d:d.update(exit_code=1)),
        ('foreign_UUID_environment','launch.json',lambda d:d['environment'].update(CUDA_VISIBLE_DEVICES='foreign')),
        ('missing_reserved_GPU','launch.json',lambda d:d['gpus'].pop()),
        ('changed_actual_CLI','launch.json',lambda d:d['command'].append('--other')),
        ('launch_source_closure_changed','launch.json',lambda d:d.update(source_sha256={})),
        ('missing_CPU_core','launch.json',lambda d:d.update(cores=[36]))]:
        restore();bad=r.read(path/key);change(bad);write(path/key,bad)
        rejected(name,lambda:r.analyze(path,expected))
    for name,change in [('incomplete_passive_runtime',lambda d:d.update(status='IN_PROGRESS')),
                        ('runtime_devices_differ',lambda d:d['devices'].pop())]:
        restore();bad=copy.deepcopy(runtime);change(bad);write(worker/'norm-timing-runtime.json',bad)
        rejected(name,lambda:r.analyze(path,expected))
    for name,change in [('wrong_physical_order',lambda d:d['devices'].reverse()),
        ('wrong_SM120_capability',lambda d:d['devices'][1].update(capability=[8,9])),
        ('missing_fourth_case',lambda d:d['devices'][0]['cases'].pop()),
        ('worker_wall_over112',lambda d:d['CPU_resources'].update(wall_seconds=112.01)),
        ('worker_RSS_over4GiB',lambda d:d['CPU_resources'].update(peak_RSS_bytes=4*2**30+1)),
        ('missing_arch_accuracy_witness',lambda d:d['accuracy_prerequisite'].pop('1')),
        ('snapshot_foreign_owner',lambda d:d['snapshot_after']['compute_processes'][0].update(pid=999)),
        ('snapshot_outside_lifetime',lambda d:d['snapshot_after'].update(utc='2026-10-08T00:00:30+00:00'))]:
        restore();bad=copy.deepcopy(result);change(bad);write(worker/'norm-timing.json',bad)
        # Bind runtime to changed result so deeper device/cohort guards are exercised.
        bound=copy.deepcopy(runtime);bound['devices']=bad['devices'];bound['snapshot_before']=bad['snapshot_before']
        write(worker/'norm-timing-runtime.json',bound)
        rejected(name,lambda:r.analyze(path,expected))
    restore();(cache/'prototype.cubin').write_bytes(b'changed')
    rejected('changed_JIT_bytes',lambda:r.analyze(path,expected))
    (cache/'prototype.cubin').write_bytes(b'synthetic CUDA binary');(cache/'extra.cubin').write_bytes(b'extra')
    rejected('extra_unreported_JIT_artifact',lambda:r.analyze(path,expected));(cache/'extra.cubin').unlink()
    archived=sources/expected['worker_sha256'];archived.write_bytes(b'changed source')
    rejected('archived_source_changed',lambda:r.analyze(path,expected))
    held=Path(temp)/'held.json';write(held,{'schema':'e2b_fused_norm_timing_readout_preparation_v1','dispatch_admitted':False})
    out=Path(temp)/'forbidden.json'
    process=subprocess.run([sys.executable,str(WORKER),'--plan',str(held),'--output',str(out),'--run'],capture_output=True,text=True)
    passed('held_CPU_run_rejects_before_actual_timing_or_output',lambda:r.require(process.returncode!=0 and not out.exists(),'held'))
process=subprocess.run([sys.executable,str(WORKER)],check=True,capture_output=True,text=True)
passed('defaultoff_no_plan_no_timing_read',lambda:r.require(json.loads(process.stdout)['actual_timing_read'] is False,'defaultoff'))
tree=ast.parse(WORKER.read_text())
passed('stdlib_only_no_framework_import_or_GPU_call',lambda:r.require(
    not any(isinstance(n,(ast.Import,ast.ImportFrom)) and any(a.name.startswith(('torch','numpy','triton','safetensors')) for a in n.names)
            for n in ast.walk(tree)) and 'torch' not in sys.modules and 'numpy' not in sys.modules,'stdlib'))
report={'schema':'e2b_fused_norm_timing_readout_CPU_proof_v1','status':'PASS','check_count':len(checks),'checks':checks,
    'reader_sha256':r.sha(WORKER),'proof_source_sha256':r.sha(__file__),'actual_timing_metrics_read':False,
    'actual_tensor_payloads_read':False,'framework_imports':0,'GPU_calls':0,
    'CPU_resources':{'affinity':sorted(os.sched_getaffinity(0)),'threads':2,'wall_seconds':time.monotonic()-began,
        'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'RAM_cap_GiB':2},
    'limits':['Synthetic tiny receipts/source archives/JIT/raw ABBA values only; no actual timing or error assessment.']}
out=HERE/'e2b-fused-norm-timing-readout-resume-20261008-cpu-proof-v1.json'
with out.open('x') as stream:json.dump(report,stream,indent=2);stream.write('\n')
print(json.dumps({'status':'PASS','checks':len(checks),'sha256':r.sha(out),'CPU_resources':report['CPU_resources']}))
