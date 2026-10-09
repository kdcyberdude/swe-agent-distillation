"""Small stdlib synthetic timing/admission proof; no new timing payload read."""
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
SOURCE=HERE/'e2b_paired_mul_timing_readout_resume_20261008.py'
spec=importlib.util.spec_from_file_location('paired_timing_reader',SOURCE)
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
began=time.monotonic();checks=[]
def passed(name,fn):
    fn();checks.append({'name':name,'pass':True})
def rejected(name,fn):
    try:fn()
    except (ValueError,KeyError,TypeError,IndexError):checks.append({'name':name,'pass':True});return
    raise AssertionError('Bad synthetic evidence accepted: '+name)
def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2)+'\n')

base=r.read(HERE/'e2b-paired-mul-timing-resume-20261008-admitted-plan-v2.json')
blocks=[{'arm':arm,'cycle':i//4,'position':i%4,'iterations':128,
    'cuda_event_ms':12.8 if arm=='native' else 6.4,
    'synchronized_wall_ms':25.6 if arm=='native' else 12.8}
    for i,arm in enumerate(r.SCHEDULE*3)]
def device(physical,early=False):
    raw=copy.deepcopy(blocks[:4] if early else blocks)
    if early:
        for b in raw:
            if b['arm']=='candidate':b.update(cuda_event_ms=16.1,synchronized_wall_ms=32.1)
    return {'physical_GPU':physical,'UUID':base['uuids'][physical],'actual_CUDA_UUID':base['uuids'][physical].removeprefix('GPU-'),
        'capability':base['device_capabilities'][str(physical)],'shape':r.SHAPE,'elements_per_output':48488448,
        'packing':{name:{'original_stride':[48488448,6144,1],'packed_stride':[48488448,6144,1],
            'materialized':False,'packing_in_every_candidate_call':True} for name in ('A','U','gZ')},
        'calls':{'native':4+len(raw)//2*128,'candidate':4+len(raw)//2*128},
        'warmup_and_compile_seconds':.01,'peak_allocator_bytes':775815168,'device_wall_seconds':1.,
        'blocks':raw,'summary':r.raw_summary(raw),'early_stopped_clearly_slower':early,
        'autograd_calls':0,'optimizer_or_training_calls':0,'complete_outputs_per_call':2}
passed('fixed_ABBA_3cycles_768_completecalls_independent_medians',lambda:r.require(
    r.raw_summary(blocks)['native_over_candidate']=={'cuda_event_ms':2.,'synchronized_wall_ms':2.}
    and r.raw_summary(blocks)['complete_calls_per_arm']==768,'raw'))
for field,value in [('arm','candidate'),('cycle',1),('position',1),('iterations',64),
                    ('cuda_event_ms',float('nan')),('synchronized_wall_ms',0)]:
    bad=copy.deepcopy(blocks);bad[0][field]=value
    rejected('raw_'+field,lambda bad=bad:r.raw_summary(bad))
rejected('undeclared_two_cycles',lambda:r.raw_summary(blocks[:8]))
passed('both_architecture_complete_API_positive_gate',lambda:r.require(all(
    r.assess_device(device(p),base,p)['complete_API_gain_gate_pass'] for p in (2,1)),'gain'))
passed('strict_slower_earlystop_retained_and_ineligible',lambda:r.require(
    r.assess_device(device(2,True),base,2)['complete_API_gain_gate_pass'] is False,'earlystop'))
sample=device(2)
for name,change in [('wrong_UUID',lambda x:x.update(actual_CUDA_UUID='foreign')),
    ('wrong_arch',lambda x:x.update(capability=[12,0])),('packing_omitted',lambda x:x['packing']['gZ'].update(packing_in_every_candidate_call=False)),
    ('incomplete_calls',lambda x:x['calls'].update(candidate=768)),('stale_summary',lambda x:x['summary']['native_over_candidate'].update(cuda_event_ms=7.)),
    ('autograd',lambda x:x.update(autograd_calls=1)),('cached_singleoutput',lambda x:x.update(complete_outputs_per_call=1)),
    ('device_timeout',lambda x:x.update(device_wall_seconds=90.01)),('allocator_cap',lambda x:x.update(peak_allocator_bytes=2*2**30)),
    ('wall_not_covering_blocks',lambda x:x.update(device_wall_seconds=.001)),('missed_earlystop',lambda x:x.update(early_stopped_clearly_slower=True))]:
    bad=copy.deepcopy(sample);change(bad)
    rejected(name,lambda bad=bad:r.assess_device(bad,base,2))
noisy=device(2)
for b in noisy['blocks'][:4]:
    if b['arm']=='candidate':b['cuda_event_ms']=13.
noisy['summary']=r.raw_summary(noisy['blocks'])
passed('pooled_gain_but_one_cycle_regression_ineligible',lambda:r.require(
    r.assess_device(noisy,base,2)['complete_API_gain_gate_pass'] is False,'percycle'))
tie=device(2)
for b in tie['blocks']:
    if b['arm']=='candidate':b['cuda_event_ms']=12.8
tie['summary']=r.raw_summary(tie['blocks'])
passed('event_tie_ineligible',lambda:r.require(r.assess_device(tie,base,2)['complete_API_gain_gate_pass'] is False,'tie'))
border=device(2,True)
for b in border['blocks']:
    if b['arm']=='candidate':b['synchronized_wall_ms']=32.
border['summary']=r.raw_summary(border['blocks'])
rejected('exact125percent_boundary_not_earlystop',lambda:r.assess_device(border,base,2))

with tempfile.TemporaryDirectory(prefix='paired-mul-timing-reader-proof-') as tmp:
    path=Path(tmp)/r.LABEL;worker=path/'worker';sources=path/'sources';worker.mkdir(parents=True);sources.mkdir()
    plan=copy.deepcopy(base);plan['source_sha256']={}
    expected={'python':'/synthetic/python','worker':str(HERE/'e2b_paired_mul_timing_resume_20261008.py'),
        'GPU_plan':'/synthetic/admitted-plan.json','worker_sha256':r.WORKER_SHA,'kernel_sha256':r.KERNEL_SHA,
        'capture_sha256':r.CAPTURE_SHA,'fixture_sha256':r.FIXTURE_SHA,'accuracy_sha256':r.ACCURACY_SHA}
    for name in (expected['worker'],plan['kernel'],plan['capture_admission']['path'],plan['accuracy_admission']['path']):
        digest=r.sha(name);(sources/digest).write_bytes(Path(name).read_bytes());plan['source_sha256'][name]=digest
    temporary=path/'plan';write(temporary,plan);expected['GPU_plan_sha256']=r.sha(temporary)
    (sources/expected['GPU_plan_sha256']).write_bytes(temporary.read_bytes());temporary.unlink()
    command=[expected['python'],expected['worker'],'--run','--plan',expected['GPU_plan'],'--output','{output}']
    actual=[arg.replace('{output}',str(worker)) for arg in command]
    job={'label':r.LABEL,'kind':'performance','gpus':list(range(6)),**r.RESOURCES,
        'dispatch_allowed':True,'automatic_promotion':False,'diagnostic_timing':False,
        'command':command,'decision':'synthetic complete API',
        'source_sha256':{**plan['source_sha256'],expected['GPU_plan']:expected['GPU_plan_sha256']}}
    write(path/'job.json',job);expected['manifest_sha256']=r.sha(path/'job.json')
    launch={'job_sha256':expected['manifest_sha256'],'source_sha256':job['source_sha256'],'gpus':list(range(6)),
        'uuids':plan['uuids'],'cores':[36,37],'pid':123,'command':actual,'decision':job['decision'],
        'started_utc':'2026-10-08T00:00:00+00:00','environment':{'CUDA_VISIBLE_DEVICES':','.join(plan['uuids']),
            'CUDA_DEVICE_ORDER':'PCI_BUS_ID','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}}
    receipt={'label':r.LABEL,'reason':'completed','exit_code':0,'timed_out':False,'wall_seconds':12.,
        'command':actual,'gpus':list(range(6)),'decision':job['decision'],'finished_utc':'2026-10-08T00:00:12+00:00'}
    write(path/'launch.json',launch);write(path/'receipt.json',receipt)
    passed('synthetic_archive_receipt_full_admission',lambda:r.admit(path,expected))
    for name,change in [('receipt_timeout',lambda x:x.update(wall_seconds=180.01)),
        ('resource_violation',lambda x:x.update(resource_violation='RAM')),
        ('missing_completed',lambda x:x.update(reason='killed'))]:
        bad=copy.deepcopy(receipt);change(bad);write(path/'receipt.json',bad)
        rejected(name,lambda:r.admit(path,expected))
    write(path/'receipt.json',receipt)
    for name,change in [('foreign_environment',lambda x:x['environment'].update(CUDA_VISIBLE_DEVICES='foreign')),
        ('CPU_oversubscription',lambda x:x.update(cores=[36,37,38])),('changed_argv',lambda x:x['command'].append('--extra'))]:
        bad=copy.deepcopy(launch);change(bad);write(path/'launch.json',bad)
        rejected(name,lambda:r.admit(path,expected))
    write(path/'launch.json',launch)
    def snap(second,foreign=False):
        return {'utc':f'2026-10-08T00:00:{second:02d}+00:00',
            'training_boards':[{'index':p,'uuid':u} for p,u in enumerate(base['uuids'])],
            'compute_processes':[{'pid':124 if foreign else 123,'uuid':base['uuids'][2]}]}
    result={'schema':'e2b_paired_mul_complete_timing_v1','status':'CONTROLLED_OPERATION_TIMING_COMPLETED',
        'automatic_promotion':False,'training_calls':0,'plan_sha256':expected['GPU_plan_sha256'],
        'kernel_sha256':r.KERNEL_SHA,'capture_admission_sha256':r.CAPTURE_SHA,'fixture_sha256':r.FIXTURE_SHA,
        'reserved_physical_GPUs':list(range(6)),'execution_order':[2,1],
        'Torch_version':plan['torch_version'],'Torch_commit':plan['torch_commit'],'Torch_threads':1,
        'Torch_interop_threads':1,'Triton_version':plan['triton_version'],'original_FP32_compiled_gate':'FAIL_RETAINED',
        'CPU_resources':{'affinity':[36,37],'max_threads':2,'RAM_cap_GiB':4,'worker_timeout_seconds':170,
            'per_device_timeout_seconds':90,'wall_seconds':10.,'peak_RSS_bytes':100000000},
        'timing_protocol':{'ABBA_schedule':list(r.SCHEDULE),'iterations_per_block':128,'planned_ABBA_cycles':3,'warmups_per_arm':4},
        'accuracy_prerequisite':plan['accuracy_admission'],'snapshot_before':snap(1),'snapshot_after':snap(8),
        'devices':[device(2),device(1)]}
    for i,value in enumerate(result['devices']):value.update(snapshot_before=snap(2+i*3),snapshot_after=snap(3+i*3))
    interpretation=r.read(HERE/'e2b-paired-mul-resume-20261008-compiled-semantic-source-interpretation-v1.json')
    # Reuse only already inspected primary PTX bytes, never new timing files.
    prior=Path('/home/kd/Desktop/proj/gemma_swe/benchmarks/results/training_perf/gpu_queue/jobs')
    priorpaths={2:prior/'e2b_paired_mul_operation_resume_20261008_gpu2_sm89_v2/worker/triton-cache/7GOAF5QBHBH5TX7LPJ3HMGGEBSAPYOCYTSRPSSXQVVAGP7MPKRXA/_backward.ptx',
        1:prior/'e2b_paired_mul_operation_resume_20261008_gpu1_sm120_v2/worker/triton-cache/5ICWMGZFZHR6XWYAIMGFMCQN2FXDYJ6KEMPBOZQDPFQRHR2Y3UVQ/_backward.ptx'}
    for physical,original in priorpaths.items():
        folder=worker/'triton-cache'/str(physical);folder.mkdir(parents=True)
        (folder/'_backward.ptx').write_bytes(original.read_bytes());(folder/'_backward.cubin').write_bytes(b'tiny synthetic compiled bytes')
    result['JIT_artifacts']={str(file.relative_to(worker)):{'bytes':file.stat().st_size,'sha256':r.sha(file)}
        for file in (worker/'triton-cache').rglob('*') if file.is_file()}
    def runtime(value):return {'schema':'e2b_paired_mul_timing_runtime_v1','status':'COMPLETED',
        'automatic_promotion':False,'devices':value['devices'],'snapshot_before':value['snapshot_before'],
        'kernel_sha256':value['kernel_sha256'],'fixture_sha256':value['fixture_sha256']}
    def save(value):write(worker/'paired-mul-timing.json',value);write(worker/'paired-mul-timing-runtime.json',runtime(value))
    save(result)
    passed('synthetic_endtoend_raw_runtime_JIT_botharch_eligibility',lambda:r.require(
        r.analyze(path,expected)['eligible_for_short_training_regression'] is True,'complete'))
    for name,change in [('foreign_GPU_owner',lambda x:x.update(snapshot_after=snap(8,True))),
        ('runtime_math_threads',lambda x:x.update(Torch_threads=2)),('worker_RAM_cap',lambda x:x['CPU_resources'].update(peak_RSS_bytes=5*2**30)),
        ('worker_time_cap',lambda x:x['CPU_resources'].update(wall_seconds=170.01)),
        ('missing_architecture',lambda x:x['devices'].pop()),('lost_original_compile_failure',lambda x:x.update(original_FP32_compiled_gate='PASS'))]:
        bad=copy.deepcopy(result);change(bad);save(bad)
        rejected(name,lambda:r.analyze(path,expected))
    save(result);jit=worker/'triton-cache/2/_backward.ptx';original=jit.read_bytes();jit.write_bytes(original+b'// mutation')
    rejected('changed_JIT_bytes',lambda:r.analyze(path,expected));jit.write_bytes(original)

source=SOURCE.read_text();tree=ast.parse(source)
passed('stdlib_and_pinned_helpers_only_no_framework_imports',lambda:r.require(not any(
    isinstance(n,(ast.Import,ast.ImportFrom)) and ('torch' in ast.unparse(n) or 'numpy' in ast.unparse(n) or 'triton' in ast.unparse(n))
    for n in ast.walk(tree)),'imports'))
passed('defaultoff_reads_no_actual_timing',lambda:r.require(json.loads(subprocess.check_output(
    [sys.executable,str(SOURCE)],text=True))['actual_timing_read'] is False,'defaultoff'))
with tempfile.TemporaryDirectory() as tmp:
    held=Path(tmp)/'held.json';output=Path(tmp)/'never.json';write(held,{'schema':'e2b_paired_mul_timing_readout_preparation_v1','dispatch_admitted':False})
    process=subprocess.run([sys.executable,str(SOURCE),'--run','--plan',str(held),'--output',str(output)],capture_output=True,text=True)
    passed('held_plan_rejects_before_timing_or_output',lambda:r.require(process.returncode!=0 and not output.exists(),'held'))
passed('no_framework_imported',lambda:r.require('torch' not in sys.modules and 'numpy' not in sys.modules,'module'))
report={'schema':'e2b_paired_mul_timing_readout_CPU_proof_v1','status':'PASS','reader_sha256':r.sha(SOURCE),
    'proof_source_sha256':r.sha(__file__),'checks':checks,'checks_passed':len(checks),
    'CPU_resources':{'affinity':sorted(os.sched_getaffinity(0)),'wall_seconds':time.monotonic()-began,
        'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'GPU_calls':0,'framework_imports':0,
        'actual_new_timing_metrics_read':False,'actual_tensor_payload_reads':0},
    'scope':'Synthetic small archive/result/JIT files and already-admitted capture/operation JSON metadata plus previously inspected PTX source; no new timing data.'}
output=HERE/'e2b-paired-mul-timing-readout-resume-20261008-cpu-proof-v1.json'
output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps({'status':'PASS','checks':len(checks),'proof':str(output),'sha256':r.sha(output),'CPU_resources':report['CPU_resources']}))
