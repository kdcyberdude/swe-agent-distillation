"""Source, completeAPI and mocked ABBA proof; no GPU/performance/fixture reads."""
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

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
SOURCE=HERE/'e2b_paired_mul_timing_resume_20261008.py'
spec=importlib.util.spec_from_file_location('_paired_timing_CPU',SOURCE)
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
began=time.monotonic();checks=[]


def check(name,value):
    if not value:raise AssertionError(name)
    checks.append(name)


def rejected(name,call):
    try:call()
    except (ValueError,KeyError,TypeError,IndexError):checks.append(name);return
    raise AssertionError(name+' did not reject')


plan=r.read(HERE/'e2b-paired-mul-timing-resume-20261008-preparation-v1.json')
r.protocol(plan);r.capture_gate(plan);r.accuracy_gate(plan)
check('admitted capture metadata and independent BOTHarchitecture fullbyte admission only',True)
for name,edit in [('missingarch',lambda d:d['devices'].pop('1')),('SM120identity',lambda d:d['devices']['1'].update(GPU_UUID=plan['uuids'][2])),
    ('SM120bytes',lambda d:d['devices']['1']['full_comparisons'].update(**{'candidate_vs_native.gA':False})),
    ('SM89finite',lambda d:d['devices']['2']['finite'].update(**{'candidate.gU':False})),
    ('candidate_unqualified',lambda d:d.update(candidate_qualified=False)),('oldcompiledfail_hidden',lambda d:d.update(original_FP32_compiled_gate='PASS')),
    ('speedoverride',lambda d:d.update(eligible_for_component_timing=False,speed_only_override=True))]:
    with tempfile.TemporaryDirectory() as temporary:
        actual=r.read(plan['accuracy_admission']['path']);edit(actual)
        path=Path(temporary)/'synthetic.json';path.write_text(json.dumps(actual));bad=copy.deepcopy(plan)
        bad['accuracy_admission']={'path':str(path),'sha256':r.sha(path)}
        rejected(name,lambda:r.accuracy_gate(bad))
for name,edit in [('missingaccuracy',lambda p:p.update(accuracy_admission=None)),('cycles',lambda p:p.update(ABBA_cycles=2)),
    ('iterations',lambda p:p.update(iterations_per_block=64)),('resource',lambda p:p['resources'].update(timeout_seconds=181)),
    ('GPU6',lambda p:p['reserved_physical_GPUs'].append(6))]:
    bad=copy.deepcopy(plan);edit(bad);rejected(name,lambda:r.accuracy_gate(bad) if name=='missingaccuracy' else r.protocol(bad))
trace=[]
class Operand:
    def __init__(self,name):self.name=name
    def __mul__(self,other):trace.append(('nativeproduct',self.name,other.name));return object()
    def contiguous(self):trace.append(('packing',self.name));return self
class Kernel:
    @staticmethod
    def backward(g,a,u):trace.append(('candidate',g.name,a.name,u.name));return object(),object()
calls={'native':0,'candidate':0};operations=r.complete_apis(Operand('gZ'),Operand('A'),Operand('U'),Kernel,calls)
left=operations['native']();right=operations['candidate']()
check('native complete tuple two independent products + fresh outputs',len(left)==2 and left[0] is not left[1] and trace[:2]==[('nativeproduct','gZ','U'),('nativeproduct','gZ','A')])
check('candidate packs all3 in every complete call + returns two outputs',len(right)==2 and trace[2:]==[('packing','gZ'),('packing','A'),('packing','U'),('candidate','gZ','A','U')] and calls=={'native':1,'candidate':1})
trace=[]
class Event:
    def __init__(self,enable_timing):assert enable_timing;trace.append('new_event')
    def record(self):trace.append('record')
    def synchronize(self):trace.append('wait')
    def elapsed_time(self,end):trace.append('elapsed');return 10.
class Cuda:
    Event=Event
    @staticmethod
    def synchronize(device):assert device==2;trace.append('synchronize')
def complete():trace.append('full_tuple_call');return object(),object()
sample=r.time_block(SimpleNamespace(cuda=Cuda),2,complete,'candidate',0,1,128)
check('event and synchronizedwall surround exactly128 complete calls',trace.count('full_tuple_call')==128 and trace[:4]==['new_event','new_event','synchronize','record'] and trace[-3:]==['record','wait','elapsed'] and sample['synchronized_wall_ms']>0)
blocks=[{'arm':arm,'iterations':128,'cuda_event_ms':10. if arm=='native' else 5.,'synchronized_wall_ms':12. if arm=='native' else 7.} for arm in r.SCHEDULE]
summary=r.summarize(blocks*3,128)
check('raw3ABBAcycles768callsperarm independent completecost median',summary['complete_calls_per_arm']==768 and summary['ABBA_cycles']==3 and summary['native_over_candidate']['cuda_event_ms']==2.)
slow=copy.deepcopy(blocks)
for value in slow:
    if value['arm']=='candidate':value.update(cuda_event_ms=13.,synchronized_wall_ms=16.)
check('strict clearlyslow125percent rule bothcandidate blocks bothmeasures',r.clearly_slower(slow))
slow[1]['cuda_event_ms']=12.5;check('exactboundary no earlystop',not r.clearly_slower(slow))
for name,edit in [('wrongorder',lambda b:b[0].update(arm='candidate')),('nonfinite',lambda b:b[1].update(cuda_event_ms=float('nan'))),
    ('zerowall',lambda b:b[1].update(synchronized_wall_ms=0.))]:
    bad=copy.deepcopy(blocks);edit(bad);rejected(name,lambda:r.summarize(bad,128))
rejected('incomplete ABBA',lambda:r.summarize(blocks[:3],128))
tree=ast.parse(SOURCE.read_text());functions={node.name:node for node in tree.body if isinstance(node,ast.FunctionDef)}
check('no top level framework imports',all(not any(alias.name.startswith(('torch','triton','safetensors','numpy')) for alias in node.names) if isinstance(node,ast.Import) else not str(node.module).startswith(('torch','triton','safetensors','numpy')) for node in tree.body if isinstance(node,(ast.Import,ast.ImportFrom))))
main=ast.unparse(functions['main']);execute=ast.unparse(functions['execute']);device=ast.unparse(functions['run_device'])
check('fresh output-local cache + sourcepins + exactqueue two cores',"exist_ok=False" in main and 'TRITON_CACHE_DIR' in main and 'len(os.sched_getaffinity(0)) == 2' in main and 'source_sha256' in main)
check('both architecture qualification before framework import',execute.index('accuracy_gate')<execute.index('import torch') and execute.index('capture_gate')<execute.index('import torch'))
check('90perdevice170worker180external +4RAM1.5allocator guards',plan['resources']['per_device_wall_seconds']==90 and plan['resources']['worker_timeout_seconds']==170 and plan['resources']['timeout_seconds']==180 and 'device_started' in main and '4 * 2 ** 30' in main)
check('actualTorch UUID architecturecommit and maththreads bound',all(value in execute for value in ('properties.uuid','torch_commit','torch_version','triton_version','set_num_threads(1)','set_grad_enabled(False)')))
check('no model/autograd/GEMM/tensorreference evaluation',not any(value in SOURCE.read_text() for value in ('autograd.grad','matmul(','.backward()','get_tensor(\'gA\')','get_tensor(\'gU\')')))
check('candidate and native fresh output noaliases and no leafgrad mutation',all(value in device for value in ('outputs[0].data_ptr() != outputs[1].data_ptr()','value.grad is None','warmup_and_compile_seconds','early_stopped_clearly_slower')))
with tempfile.TemporaryDirectory() as temporary:
    held=Path(temporary)/'held.json';held.write_text(json.dumps({'schema':plan['schema'],'dispatch_admitted':False}));output=Path(temporary)/'never'
    proc=subprocess.run([sys.executable,str(SOURCE),'--run','--plan',str(held),'--output',str(output)],capture_output=True,text=True)
    check('held before output/framework/GPU',proc.returncode!=0 and 'no dispatch admission' in proc.stderr and not output.exists())
proc=subprocess.run([sys.executable,str(SOURCE)],capture_output=True,text=True,check=True)
check('defaultoff zeroGPU/framework/payload',json.loads(proc.stdout)['tensor_payload_reads']==0)
check('proof zero framework imports',not any(name=='torch' or name.startswith(('torch.','triton','numpy','safetensors','transformers')) for name in sys.modules))
report={'schema':'e2b_paired_mul_timing_CPU_proof_v1','status':'PASS','check_count':len(checks),'checks':checks,
    'worker_sha256':r.sha(SOURCE),'proof_source_sha256':r.sha(__file__),'actual_timing_errors_or_fixture_payloads_read':False,
    'admitted_capture_and_operation_JSON_metadata_only':True,'CPU_resources':{'affinity':sorted(os.sched_getaffinity(0)),
        'wall_seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'RAM_cap_GiB':2,'Torch_imports':0,'GPU_calls':0}}
with (HERE/'e2b-paired-mul-timing-resume-20261008-cpu-proof-v1.json').open('x') as stream:json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
print(json.dumps({'status':'PASS','checks':len(checks),'CPU_resources':report['CPU_resources']}))
