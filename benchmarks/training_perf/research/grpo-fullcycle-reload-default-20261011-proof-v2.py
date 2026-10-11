"""CPU-only strict single-slot reload order and failure/version regressions."""
from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
from types import SimpleNamespace as NS

resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30))
resource.setrlimit(resource.RLIMIT_CPU,(180,180))
HERE=Path(__file__).resolve().parent
PREFIX='grpo-fullcycle-reload-default-20261011-'
def load(name):
    spec=importlib.util.spec_from_file_location(name,HERE/(PREFIX+name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
bridge=load('bridge-v2');Tensor=load('proof-v1').Tensor


def run(*,fail=None,busy=False,enabled=True,bad_version=False):
    events=[]
    @contextmanager
    def boundary(epoch):
        events.append('lock')
        yield dict(epoch=epoch,complete_group=True,outstanding_requests=int(busy),
            outstanding_KV=0,outstanding_graph_epochs=0,admission_closed=True)
        events.append('unlock')
    prior=NS(loras={'q':NS(lora_a=Tensor((32,5376)),lora_b=Tensor((8192,32)))})
    class Manager:
        lora_slots=adapter_slots=capacity=1
        def __init__(self): self.models={1:prior};self.lora_index_to_id=[1]
        def list_adapters(self): return dict(self.models)
        def get_adapter(self,i): return self.models.get(i)
        def remove_adapter(self,i):
            events.append('retire_old');assert self.models[i] is prior
            del self.models[i];self.lora_index_to_id=[None];return True
        def add_adapter(self,model):
            events.append('add_new');assert not self.models and self.lora_index_to_id==[None]
            self.models[model.id]=model
            if fail=='add': raise RuntimeError('Partial registration')
            return True
        def activate_adapter(self,i):
            events.append('activate_new');assert self.lora_index_to_id==[None]
            self.lora_index_to_id=[i]
            if fail=='activate': raise RuntimeError('Partial slot copy')
            return True
    class Model:
        @staticmethod
        def from_lora_tensors(i,owned,peft,**kwargs):
            events.append('construct');assert all(owned[n] is not tensors[n] for n in owned)
            for n,v in owned.items():
                if n.endswith('.lora_B.weight'):v.scalar*=2
            return NS(id=i,owned=owned)
    stem='base_model.model.model.language_model.layers.0.self_attn.q_proj'
    tensors={stem+'.lora_A.weight':Tensor((32,5376)),stem+'.lora_B.weight':Tensor((8192,32))}
    manager=Manager()
    def guard(*args):
        events.append('version_guard')
        return dict(epoch=7,adapter_version='wrong' if bad_version else 'GPU_epoch7',
            source_lease_verified=True,donor_writes_disabled=True,
            asynchronous_optimizer_writers=0,graph_epoch_drained=True)
    def sync():
        events.append('sync')
        if fail=='sync':raise RuntimeError('Copy not complete')
    def publish(*args):
        events.append('publish');assert manager.lora_index_to_id==[2]
        assert prior.loras['q'].lora_b.is_cuda
    before=len(bridge.FAILED_RELOADS)
    try:
        result=bridge.reload_adapter(tensors=tensors,expected_shapes={n:v.shape for n,v in tensors.items()},
            peft_helper=NS(r=32,lora_alpha=64,vllm_lora_scaling_factor=2),manager=manager,
            model_class=Model,adapter_id=2,prior_id=1,epoch=7,device='cuda:0',dtype='BF16',
            boundary=boundary,source_lease_guard=guard,synchronize=sync,publish=publish,
            fail_closed=lambda error:events.append('poison'),adapter_version='GPU_epoch7',enabled=enabled)
    except (ValueError,RuntimeError):
        assert fail or busy or not enabled or bad_version
        assert ('poison' in events)==bool(fail)
        assert 'publish' not in events
        if fail:
            assert bridge.FAILED_RELOADS[-1]['prior'] is prior
        else:
            assert manager.models=={1:prior} and manager.lora_index_to_id==[1]
    else:
        assert result['single_slot'] is True
        assert events==['lock','version_guard','construct','version_guard','retire_old',
                       'add_new','activate_new','sync','version_guard','publish','unlock']
    assert all(t.scalar==1 for t in tensors.values()),'Original donor changed'
    if not fail: assert len(bridge.FAILED_RELOADS)==before


for options in ({},{'fail':'add'},{'fail':'activate'},{'fail':'sync'},
                {'busy':True},{'enabled':False},{'bad_version':True}):run(**options)
transport=load('transport-v2')
try: transport.PeerExport(source_version='epoch7',version_guard=lambda:None)
except ValueError: pass
else: raise AssertionError('Versioned transport default-off accepted')
export=transport.PeerExport.__new__(transport.PeerExport)
export.source_version='epoch7'
export.version_guard=lambda:dict(source_version='epoch7',donor_writes_disabled=True,asynchronous_optimizer_writers=0)
export.check_version()
for bad in (dict(source_version='epoch8',donor_writes_disabled=True,asynchronous_optimizer_writers=0),
            dict(source_version='epoch7',donor_writes_disabled=False,asynchronous_optimizer_writers=0),
            dict(source_version='epoch7',donor_writes_disabled=True,asynchronous_optimizer_writers=1)):
    export.version_guard=lambda bad=bad:bad
    try:export.check_version()
    except ValueError:pass
    else:raise AssertionError('Unsafe donor writer/version accepted')
installed=Path('/home/kd/anaconda3/envs/vllm/lib/python3.12/site-packages/vllm/lora/model_manager.py')
source=installed.read_text()
assert 'return self.lora_config.max_loras' in source and 'return self.lora_config.max_cpu_loras' in source
assert 'def remove_adapter(self, adapter_id: int)' in source and 'def get_adapter(self, adapter_id: int)' in source
report=dict(passed=True,cases=7,framework_imports=0,GPU_calls=0,model_payload_reads=0,
    single_slot_order_verified=True,failed_prior_CUDA_object_retained=True,version_guard_before_retirement=True,
    transport_version_change_and_async_writer_rejected=True,
    installed_manager_sha256=hashlib.sha256(installed.read_bytes()).hexdigest(),
    frozen_v1_sha256=hashlib.sha256((HERE/(PREFIX+'bridge-v1.py')).read_bytes()).hexdigest(),
    runtime_qualified=False)
(HERE/(PREFIX+'proof-v2.json')).write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
