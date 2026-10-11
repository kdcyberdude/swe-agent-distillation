"""Strict CPU mocks: clone isolation, exact scaling and fail-closed activation."""
from contextlib import contextmanager
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PREFIX = 'grpo-fullcycle-reload-default-20261011-'
spec = importlib.util.spec_from_file_location('reload_bridge', HERE / (PREFIX + 'bridge-v1.py'))
bridge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bridge)


class Tensor:
    count = 0
    def __init__(self, shape, scalar=1):
        Tensor.count += 1
        self.pointer = Tensor.count
        self.shape, self.scalar = shape, scalar
        self.ndim, self.dtype, self.device, self.is_cuda = 2, 'BF16', 'cuda:0', True
    def detach(self): return self
    def clone(self): return Tensor(self.shape, self.scalar)
    def data_ptr(self): return self.pointer


def case(fail=False, boundary_bad=False, enabled=True):
    events = []
    @contextmanager
    def boundary(epoch):
        events.append('lock')
        yield dict(epoch=epoch, complete_group=True, outstanding_requests=int(boundary_bad),
                   outstanding_KV=0, outstanding_graph_epochs=0, admission_closed=True)
        events.append('unlock')
    class Model:
        @staticmethod
        def from_lora_tensors(adapter_id, owned, peft, **kwargs):
            assert kwargs == dict(device='cuda:0', dtype='BF16', weights_mapper=None)
            assert all(owned[n] is not tensors[n] for n in owned)
            # Faithful installed optimize() semantic: mutate B, then scaling=1.
            for n in owned:
                if n.endswith('.lora_B.weight'): owned[n].scalar *= peft.vllm_lora_scaling_factor
            events.append('construct')
            return SimpleNamespace(id=adapter_id, tensors=owned)
    class Manager:
        def get_adapter(self, adapter_id): return None
        def add_adapter(self, model): self.model = model; events.append('add'); return True
        def activate_adapter(self, adapter_id):
            events.append('activate')
            if fail: raise RuntimeError('Partial installed slot copy')
            return True
        def remove_adapter(self, adapter_id): events.append('retire'); return True
    stem = 'base_model.model.model.language_model.layers.0.self_attn.q_proj'
    tensors = {stem+'.lora_A.weight':Tensor((32, 5376)), stem+'.lora_B.weight':Tensor((8192, 32))}
    manager = Manager()
    try:
        result = bridge.reload_adapter(tensors=tensors, expected_shapes={n:v.shape for n,v in tensors.items()},
            peft_helper=SimpleNamespace(r=32,lora_alpha=64,vllm_lora_scaling_factor=2),
            manager=manager,model_class=Model,adapter_id=2,prior_id=1,epoch=7,device='cuda:0',dtype='BF16',
            boundary=boundary,source_lease_guard=lambda *a:events.append('guard'),
            synchronize=lambda:events.append('sync'),publish=lambda *a:events.append('publish'),
            fail_closed=lambda error:events.append('poison'),enabled=enabled)
    except (RuntimeError,ValueError):
        assert fail or boundary_bad or not enabled
        assert ('poison' in events) == fail
        assert 'publish' not in events and 'retire' not in events
    else:
        assert result['alpha']==64 and result['rank']==32
        assert events == ['lock','guard','construct','guard','add','activate','sync','guard','publish','retire','unlock']
        assert manager.model.tensors[stem+'.lora_B.weight'].scalar == 2
    assert all(v.scalar == 1 for v in tensors.values()), 'Donor tensors mutated'


def main():
    for options in ({}, {'fail':True}, {'boundary_bad':True}, {'enabled':False}): case(**options)
    installed = Path('/home/kd/anaconda3/envs/vllm/lib/python3.12/site-packages/vllm/lora')
    pins = {}
    for name in ('lora_model.py','lora_weights.py','model_manager.py','worker_manager.py'):
        path=installed/name; source=path.read_text(); ast.parse(source)
        pins[str(path)]=hashlib.sha256(source.encode()).hexdigest()
    assert 'self.lora_b *= self.scaling' in (installed/'lora_weights.py').read_text()
    assert 'def from_lora_tensors(' in (installed/'lora_model.py').read_text()
    report=dict(passed=True,framework_imports=0,GPU_calls=0,model_payload_reads=0,
                cases=['owned_clone_scaling_order','partial_activation_fail_closed','busy_epoch_rejected','default_off_rejected'],
                installed_source_sha256=pins,runtime_qualified=False,TP2_qualified=False)
    (HERE/(PREFIX+'proof-v1.json')).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__': main()
