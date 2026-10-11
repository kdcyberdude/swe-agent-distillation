"""Bounded CPU mock check: no framework import, compile, or device access."""
import ast
from contextlib import nullcontext
import hashlib
import importlib.util
import json
from pathlib import Path
import resource

resource.setrlimit(resource.RLIMIT_AS, (2**30, 2**30))
root=Path(__file__).resolve().parent
prefix='grpo31-vllm-megakernel-resume-20261011-qkv-'
path=root/(prefix+'timing-v2.py')
spec=importlib.util.spec_from_file_location('timing',path)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
class Stream:
    def wait_stream(self,other):pass
class Graph:
    def __init__(self):self.replays=0
    def replay(self):self.replays+=1
class Event:
    def __init__(self,**kwargs):pass
    def record(self):pass
    def synchronize(self):pass
    def elapsed_time(self,other):return .1
class CUDA:
    Stream=Stream;CUDAGraph=Graph;Event=Event
    def current_stream(self):return Stream()
    def stream(self,stream):return nullcontext()
    def synchronize(self):pass
    def graph_pool_handle(self):return object()
    def graph(self,graph,**kwargs):return nullcontext()
class Torch:cuda=CUDA()
calls={'native':0,'candidate':0}
def operation(name):
    def run():
        calls[name]+=1
        return tuple(object() for _ in range(3))
    return run
result,retained=module.matched_graph_timing(Torch(),operation('native'),operation('candidate'))
assert calls=={'native':4,'candidate':4}
assert retained['native'][1] is not retained['candidate'][1]
assert all(len(value[3])==3 and value[0].replays==703 for value in retained.values())
assert all(len(values)==7 for values in result['samples_us'].values())
paths=[root/(prefix+name) for name in ('timing-v2.py','probe-v2.py','candidate-v1.py','kernel-v1.cu','timing-proof-v2.py')]
for source in paths:
    if source.suffix=='.py':ast.parse(source.read_text())
pins={str(source):hashlib.sha256(source.read_bytes()).hexdigest() for source in paths}
receipt=dict(status='CPU_MOCK_PREP_ONLY',passed=True,GPU_calls=0,compiled=False,
             private_pool_mock=True,output_lifetime_mock=True,native_allocations_in_capture_mock=True,
             graph_replays_per_control=703,source_pins=pins,
             numerical_qualified=False,performance_qualified=False,actor_bound=False)
(root/(prefix+'timing-proof-v2.json')).write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
