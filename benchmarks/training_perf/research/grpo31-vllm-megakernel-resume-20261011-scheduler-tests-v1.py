"""Cheap source/mock event tests; never imports a framework."""
import ast
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

HERE=Path(__file__).resolve().parent
P='grpo31-vllm-megakernel-resume-20261011-scheduler-'
path=HERE/(P+'profile-v1.py')
spec=importlib.util.spec_from_file_location('profile_source',path)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
checks=[]
def check(name,value):
    assert value,name
    checks.append(name)

class Event:
    count=0
    ready=True
    def __init__(self,enable_timing):self.recorded=False;Event.count+=1
    def record(self,stream):self.recorded=True
    def query(self):return self.recorded and self.ready
    def elapsed_time(self,other):return 1.5
cuda=NS(Event=Event,current_stream=lambda: 'same_native_stream')
clock=[0.0]
try:module.DecodeProfile(cuda=cuda,policy_epoch='epoch')
except ValueError:check('default_off',True)
else:raise AssertionError('default active')
def profile():
    out=module.DecodeProfile(cuda=cuda,policy_epoch='epoch',enabled=True,clock=lambda:clock[0])
    for i in range(2):out.register('native'+str(i),seed=2026092900+i,prompt_ids_sha256='a'*64,
        prompt_tokens=2626,requested_output=2048,policy_epoch='epoch')
    return out
probe=profile()
runner=NS(req_states=NS(num_computed_tokens_np=[2626,2627],req_id_to_index={'native0':0,'native1':1}))
sched=NS(num_scheduled_tokens={'native0':1,'native1':1})
batch=NS(req_ids=['native0','native1'],has_prefill=False)
desc=NS(cg_mode='FULL')
check('dummy_excluded',probe.begin(runner,sched,batch,desc,True) is None and Event.count==0)
batch.has_prefill=True
check('prefill_excluded',probe.begin(runner,sched,batch,desc,False) is None and Event.count==0)
batch.has_prefill=False
for _ in range(70):probe.end(probe.begin(runner,sched,batch,desc,False))
check('64_step_128_event_bound',len(probe.rows)==64 and Event.count==128)
Event.ready=False
try:probe.retire()
except RuntimeError:check('retirement_requires_ready_events',True)
else:raise AssertionError('premature retirement')
Event.ready=True
row=probe.retire()
check('ready_events_exported',all(r['cuda_ms']==1.5 and r['rows']==2 and r['graph_mode']=='FULL' for r in row['rows']))
check('bounded_metadata',len(json.dumps(row).encode())<=262144 and not probe.pending)
probe=profile();probe.end(probe.begin(runner,sched,batch,desc,False));clock[0]=31
check('30_second_stop_collection_only',probe.begin(runner,sched,batch,desc,False) is None and probe.closed)
probe=profile();runner.req_states.num_computed_tokens_np[0]=32768
check('context_overflow_disables_observation',probe.begin(runner,sched,batch,desc,False) is None and probe.error)
probe=profile()
try:probe.register('wrong',seed=1,prompt_ids_sha256='a'*64,prompt_tokens=2626,requested_output=2048,policy_epoch='epoch')
except ValueError:check('changed_seed_rejected',True)
else:raise AssertionError('changed seed')
try:probe.register('epochwrong',seed=2026092902,prompt_ids_sha256='a'*64,prompt_tokens=2626,requested_output=2048,policy_epoch='other')
except ValueError:check('changed_epoch_rejected',True)
else:raise AssertionError('changed epoch')
packet=json.loads((HERE/(P+'packet-v1.json')).read_text())
source=(HERE/(P+'execute-model-source-v1.py')).read_text();tree=ast.parse(source)
check('inference_mode_retained',ast.unparse(tree.body[0].decorator_list[0])=='torch.inference_mode()')
check('source_inverse_retained',packet['source_inverse'])
check('no_framework', 'torch' not in sys.modules)
result=dict(status='PASS',checks=checks,runtime_qualified=False,framework_GPU_model_reads=0)
(HERE/(P+'tests-v1.json')).write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
