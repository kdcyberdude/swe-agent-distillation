"""Stdlib-only timing admission/schedule/cost-boundary proof; no GPU payloads."""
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
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('timing',HERE/'e2b_fused_norm_timing_v2_resume_20261008.py')
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
began=time.monotonic();checks=[]
def passed(name,fn):
    fn();checks.append({'name':name,'pass':True})
def rejected(name,fn):
    try:fn()
    except (ValueError,KeyError,TypeError,IndexError):checks.append({'name':name,'pass':True});return
    raise AssertionError('Accepted invalid '+name)
plan=r.read(HERE/'e2b-fused-norm-timing-resume-20261008-preparation-v2.json')
capture=r.read(plan['capture_admission']['path'])
passed('actual_admitted_metadata_only_four_cases',lambda:r.admit_metadata(plan,capture))
passed('singleton_incoming_stride_is_logically_contiguous',lambda:r.require(
    r.contiguous([1,7892,1,256],[2020352,256,2020352,1]),'singleton'))
passed('ordinary_contiguous_and_noncontiguous_layouts_distinguished',lambda:r.require(
    r.contiguous([1,3,8,256],[6144,2048,256,1]) and not r.contiguous([1,3,8,256],[6144,256,768,1]),'layout'))
for name,edit in [('scaled_weight_requires_grad',lambda d:d['cases'][0].update(weight_requires_grad=True)),
    ('wrong_global_layer_width',lambda d:d['cases'][2].update(shape=[1,7892,8,256])),
    ('missing_case',lambda d:d['cases'].pop()),('changed_epsilon',lambda d:d['cases'][0].update(eps=1e-5)),
    ('lost_capture_rank_repeatability',lambda d:d['same_implementation_repeatability'][3].update(warmup_and_update1_exact=False))]:
    bad=copy.deepcopy(capture);edit(bad);rejected(name,lambda bad=bad:r.admit_metadata(plan,bad))
blocks=[{'arm':arm,'iterations':128,'cuda_event_ms':10. if arm=='native' else 5.,
    'synchronized_wall_ms':12. if arm=='native' else 7.} for arm in r.SCHEDULE]
passed('ABBA_complete_cost_medians_and_calls',lambda:r.require(
    r.summarize(blocks*3,128)['complete_calls_per_arm']==768
    and r.summarize(blocks*3,128)['native_over_candidate']['cuda_event_ms']==2.,'ABBA'))
for name,edit in [('wrong_ABBA_order',lambda b:b[0].update(arm='candidate')),
    ('nonfinite_duration',lambda b:b[1].update(cuda_event_ms=float('nan'))),
    ('nonpositive_wall_duration',lambda b:b[2].update(synchronized_wall_ms=0)),
    ('wrong_iterations',lambda b:b[0].update(iterations=64))]:
    bad=copy.deepcopy(blocks);edit(bad);rejected(name,lambda bad=bad:r.summarize(bad,128))
rejected('incomplete_ABBA',lambda:r.summarize(blocks[:3],128))
slow=copy.deepcopy(blocks)
for b in slow:
    if b['arm']=='candidate':b.update(cuda_event_ms=13.,synchronized_wall_ms=16.)
passed('clear_slow_stop_requires_both_candidate_blocks_both_measures',lambda:r.require(r.clearly_slower(slow),'stop'))
slow[1]['synchronized_wall_ms']=15.
passed('exact125percent_wall_boundary_not_stop',lambda:r.require(not r.clearly_slower(slow),'strict'))
slow[1]['synchronized_wall_ms']=16.;slow[2]['cuda_event_ms']=12.5
passed('exact125percent_event_boundary_not_stop',lambda:r.require(not r.clearly_slower(slow),'strict'))
passed('fast_candidate_not_early_stopped',lambda:r.require(not r.clearly_slower(blocks),'fast'))
passed('incomplete_cohort_not_early_stopped',lambda:r.require(not r.clearly_slower(blocks[:3]),'incomplete'))
trace=[]
class Event:
    def __init__(self,enable_timing):assert enable_timing;trace.append('new_event')
    def record(self):trace.append('record')
    def synchronize(self):trace.append('end_sync')
    def elapsed_time(self,end):trace.append('event_elapsed');return 2.
class Cuda:
    Event=Event
    @staticmethod
    def synchronize(device):assert device==2;trace.append('device_sync')
def operation():trace.append('complete_operation');return (None,None)
value=r.time_block(SimpleNamespace(cuda=Cuda),2,operation,'candidate',0,1,128)
passed('mock_block_exact128_complete_calls_events_and_endwait',lambda:r.require(
    trace.count('complete_operation')==128 and trace[:4]==['new_event','new_event','device_sync','record']
    and trace[-3:]==['record','end_sync','event_elapsed'] and value['iterations']==128
    and value['cuda_event_ms']==2. and value['synchronized_wall_ms']>0,'events'))
with tempfile.TemporaryDirectory(prefix='norm-timing-proof-') as temp:
    accuracy={'schema':'e2b_norm_fp64_accuracy_readout_v1','status':'SCOPED_NUMERICAL_PASS',
      'both_arms_all_initial_and_supplementary_gates_pass':True,
      'eligible_for_component_timing':True,'native_qualified':True,'candidate_qualified':True,
      'candidate_kernel_sha256':r.KERNEL_SHA,'capture_admission_sha256':r.CAPTURE_SHA,'fixture_sha256':r.FIXTURE_SHA,
      'policy_sha256':plan['accuracy_policy_sha256'],
      'evidence_sha256':{plan['accuracy_reader']:plan['accuracy_reader_sha256']}}
    def bind(edit=None):
        bound=copy.deepcopy(plan);bound['accuracy_admissions']={}
        for physical in (2,1):
            value=copy.deepcopy(accuracy)
            value.update(GPU_physical_id=physical,GPU_UUID=plan['uuids'][physical],
                GPU_capability=plan['device_capabilities'][str(physical)])
            if edit is not None and physical==1:edit(value)
            path=Path(temp)/('accuracy'+str(physical)+'.json')
            path.write_text(json.dumps(value))
            bound['accuracy_admissions'][str(physical)]={'path':str(path),'sha256':r.sha(path)}
        return bound
    passed('both_independent_architecture_accuracy_pass_pinned',lambda:r.require(
        set(r.accuracy_gate(bind()))=={'2','1'},'both gates'))
    for key,value in [('eligible_for_component_timing',False),('candidate_qualified',False),
        ('native_qualified',False),('candidate_kernel_sha256','f'*64),('fixture_sha256','f'*64),
        ('capture_admission_sha256','f'*64),('schema','GPUfinite_only'),('status','SCOPED_NUMERICAL_GATE_FAILURE'),
        ('policy_sha256','f'*64),('GPU_physical_id',2),('GPU_UUID',plan['uuids'][2]),('GPU_capability',[8,9]),
        ('evidence_sha256',{plan['accuracy_reader']:'f'*64})]:
        rejected('SM120_accuracy_reject_'+key,lambda key=key,value=value:r.accuracy_gate(bind(lambda d:d.update({key:value}))))
    rejected('speed_only_override_does_not_clear_prospective_gate',lambda:r.accuracy_gate(
        bind(lambda d:d.update(eligible_for_component_timing=False,speed_only_override=True))))
    bound=bind();bound['accuracy_admissions'].pop('1')
    rejected('missing_SM120_admission',lambda:r.accuracy_gate(bound))
    bound=bind();bound['accuracy_admissions']['2']=None
    rejected('missing_SM89_admission',lambda:r.accuracy_gate(bound))
    bound=bind();bound['accuracy_admissions']['2']['sha256']='f'*64
    rejected('changed_accuracy_result_bytes',lambda:r.accuracy_gate(bound))
    held=Path(temp)/'held.json';held.write_text(json.dumps({'schema':plan['schema'],'dispatch_admitted':False}))
    output=Path(temp)/'no-output'
    process=subprocess.run([sys.executable,str(HERE/'e2b_fused_norm_timing_v2_resume_20261008.py'),
        '--plan',str(held),'--output',str(output),'--run'],text=True,capture_output=True)
    passed('held_run_rejects_before_framework_GPU_or_output',lambda:r.require(process.returncode!=0 and not output.exists(),'held'))
process=subprocess.run([sys.executable,str(HERE/'e2b_fused_norm_timing_v2_resume_20261008.py')],check=True,text=True,capture_output=True)
passed('defaultoff_without_plan_or_jobs',lambda:r.require(json.loads(process.stdout)['GPU_calls']==0,'defaultoff'))
source=(HERE/'e2b_fused_norm_timing_v2_resume_20261008.py').read_text();tree=ast.parse(source)
functions={v.name:v for v in tree.body if isinstance(v,ast.FunctionDef)}
imports=[v for v in tree.body if isinstance(v,(ast.Import,ast.ImportFrom))]
passed('no_top_level_Torch_Triton_safetensors_import',lambda:r.require(not any(
    any(a.name.startswith(('torch','triton','safetensors')) for a in v.names) if isinstance(v,ast.Import)
    else str(v.module).startswith(('torch','triton','safetensors')) for v in imports),'imports'))
case=functions['run_case'];nested={v.name:ast.unparse(v) for v in case.body if isinstance(v,ast.FunctionDef)}
passed('native_call_original_forward_and_local_autograd_only',lambda:r.require(
    'output = native(value)' in nested['native_call']
    and 'torch.autograd.grad(output, value, incoming, retain_graph=False, create_graph=False)' in nested['native_call'],'native'))
passed('candidate_contiguous_packing_and_newstats_inside_each_timed_call',lambda:r.require(
    'packed_x = value.contiguous()' in nested['candidate_call']
    and 'packed_g = incoming.contiguous()' in nested['candidate_call']
    and 'output, mean, rstd = kernel.forward' in nested['candidate_call']
    and 'kernel.backward(packed_x, packed_g, weight, mean, rstd)' in nested['candidate_call'],'completecost'))
passed('resource_guard_and_exclusive_sequential_schedule_frozen',lambda:r.require(
    plan['reserved_physical_GPUs']==list(range(6)) and plan['execution_order']==[2,1]
    and plan['resources']['timeout_seconds']==120 and plan['resources']['worker_timeout_seconds']==112
    and plan['resources']['max_ram_gib']==4 and plan['max_allocator_GiB']==3.5
    and plan['iterations_per_block']==128 and plan['ABBA_cycles']==3 and plan['warmups_per_arm']==4,'resources'))
passed('inherited_queue_cpu_affinity_and_fresh_cache_source',lambda:r.require(
    plan['CPU_affinity_mode']=='inherit_queue_exact_two' and "len(os.sched_getaffinity(0)) == 2" in ast.unparse(functions['main'])
    and "TRITON_CACHE_DIR" in ast.unparse(functions['main'])
    and "JIT_artifacts" in ast.unparse(functions['main']),'resources'))
assert 'torch' not in sys.modules and 'triton' not in sys.modules and 'numpy' not in sys.modules
report={'schema':'e2b_fused_norm_timing_CPU_proof_v2','status':'PASS','check_count':len(checks),'checks':checks,
 'worker_sha256':r.sha(HERE/'e2b_fused_norm_timing_v2_resume_20261008.py'),'proof_source_sha256':r.sha(__file__),
 'actual_fixture_payloads_errors_performance_read':False,'framework_imports':0,'GPU_calls':0,
 'CPU_resources':{'affinity':sorted(os.sched_getaffinity(0)),'max_threads':2,'wall_seconds':time.monotonic()-began,
  'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'RAM_cap_GiB':2},
 'limits':['Source/cost/admission and mocked event machinery only; no GPU compile/execution/performance or numerical qualification.']}
out=HERE/'e2b-fused-norm-timing-resume-20261008-cpu-proof-v2.json'
with out.open('x') as stream:json.dump(report,stream,indent=2);stream.write('\n')
print(json.dumps({'status':'PASS','checks':len(checks),'sha256':r.sha(out),'CPU_resources':report['CPU_resources']}))
