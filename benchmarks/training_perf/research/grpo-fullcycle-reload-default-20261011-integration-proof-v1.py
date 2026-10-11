"""CPU source-only original K6 ordering, actor API seam and full shape checks."""
import asyncio
import ast
from contextlib import nullcontext
import hashlib
import importlib.util
import json
import resource
from pathlib import Path
import time
from types import SimpleNamespace

resource.setrlimit(resource.RLIMIT_AS, (2**30, 2**30))
resource.setrlimit(resource.RLIMIT_CPU, (180, 180))
HERE=Path(__file__).resolve().parent
PREFIX='grpo-fullcycle-reload-default-20261011-'
spec=importlib.util.spec_from_file_location('resident_cycle', HERE/(PREFIX+'cycle-v1.py'))
cycle=importlib.util.module_from_spec(spec);spec.loader.exec_module(cycle)
events=[]
def validate(document, **kwargs):
    assert len(document['rollouts']) == 6
    events.append('validate_K6'); return document['rollouts']
namespace=SimpleNamespace(time=time,validate_group=validate,required=cycle.require,
                          full_cycle=lambda:None)
node=next(n for n in ast.parse(cycle.ORIGINAL.read_text()).body
          if isinstance(n,ast.FunctionDef) and n.name=='full_cycle')
exec(compile(ast.Module(body=[node],type_ignores=[]),str(cycle.ORIGINAL),'exec'),namespace.__dict__)
bound=cycle.bind_e2b_cycle(namespace,enabled=True)
export=dict(adapter_sha256='mock_epoch_byte_identity',optimizer_steps=1)
def collect(i,*args): events.append('collect'+str(i)); return dict(direct_source_sha256={})
def learn(*args): events.append('update_GPU_export');return export
def reload(export):
    events.append('slot_reload');return dict(actual_adapter_bytes_loaded=True,
        adapter_projection_count=50,actual_nonzero_B_bytes_loaded=True,adapter_sha256=export['adapter_sha256'])
def retained(export):
    events.append('retained_audit');return dict(adapter_sha256=export['adapter_sha256'],
        optimizer_steps=1,adam_preserved=True,rank_rng_preserved=True,fresh_process=False,retained_state_verified=True)
result=bound(collect_attempt=collect,identity={},cycle_id='new',learn_export=learn,
             actor_reload=reload,fresh_learner_reload=retained)
assert events==['collect'+str(i) for i in range(6)]+['validate_K6','update_GPU_export','slot_reload','retained_audit']
assert result['kind']=='e2b_resident_GPU_reload_complete_K6_cycle_v1'
current_spec=importlib.util.spec_from_file_location('current_offpolicy_core',HERE/'e2b_offpolicy_cycle_core_v2.py')
current=importlib.util.module_from_spec(current_spec);current_spec.loader.exec_module(current)
current_bound=cycle.bind_e2b_cycle(current._private(),enabled=True)
assert 'e2b_prospective_offpolicy_fresh_K6_group_v2' in current_bound.__code__.co_consts
assert 'prospective_actual_q_clipped_token_surrogate_v1' in current_bound.__code__.co_consts
def old_restart(export):
    value=retained(export);value['fresh_process']=True;return value
try:
    bound(collect_attempt=collect,identity={},cycle_id='old_rejected',learn_export=learn,
          actor_reload=reload,fresh_learner_reload=old_restart)
except ValueError: pass
else: raise AssertionError('Old fresh-process witness accepted')
class Engine:
    def __init__(self,fail=False): self.fail=fail;self.events=[]
    async def pause_generation(self,**kwargs):
        assert kwargs==dict(mode='wait',clear_cache=True);self.events.append('pause_drain_clear')
    async def is_paused(self): return True
    async def collective_rpc(self,method,**kwargs):
        assert method=='actual_worker_reload' and kwargs==dict(args=({'epoch':3},))
        self.events.append('worker_reload')
        if self.fail: raise RuntimeError('Partial slot')
        return [dict(epoch=3,slot_epoch_committed=True)]*2
    async def resume_generation(self): self.events.append('resume')
async def engine_test():
    engine=Engine();await cycle.quiescent_reload(engine,'actual_worker_reload',{'epoch':3},enabled=True)
    assert engine.events==['pause_drain_clear','worker_reload','resume']
    engine=Engine(True)
    try: await cycle.quiescent_reload(engine,'actual_worker_reload',{'epoch':3},enabled=True)
    except RuntimeError: pass
    else: raise AssertionError('Failure accepted')
    assert engine.events==['pause_drain_clear','worker_reload']
asyncio.run(engine_test())
transport_spec=importlib.util.spec_from_file_location('peer_transport',HERE/(PREFIX+'transport-v1.py'))
transport=importlib.util.module_from_spec(transport_spec);transport_spec.loader.exec_module(transport)
device0,device1='cuda:0','cuda:1'
source=SimpleNamespace(is_cuda=True,is_contiguous=lambda:True,requires_grad=False,
    dtype='BF16',device=device1,data_ptr=lambda:100,numel=lambda:32,element_size=lambda:2)
staging=SimpleNamespace(data_ptr=lambda:200)
fake=SimpleNamespace(bfloat16='BF16',empty_like=lambda *a,**k:staging,
    cuda=SimpleNamespace(device=lambda device:nullcontext(),Event=lambda:SimpleNamespace(record=lambda:None),
        current_stream=lambda:SimpleNamespace(wait_event=lambda event:None,cuda_stream=17)))
copied=[]
driver=SimpleNamespace(cuMemcpyPeerAsync=lambda *args:copied.append(args) or 0)
def rebuild_cuda_tensor(): pass
export=transport.PeerExport(fake,driver,lambda value:(rebuild_cuda_tensor,(None,)*8),source,
    device0,(11,12),3,'new_nonce','actual_actor_uuid',lambda *args:None,enabled=True)
assert copied==[(200,11,100,12,64,17)]
assert transport.LIVE_EXPORTS[(3,'new_nonce')].source is source
try: export.retire(dict(retired_epoch=2,token='new_nonce'))
except ValueError: pass
else: raise AssertionError('Stale retirement accepted')
assert export.source is source
export.retire(dict(retired_epoch=3,token='new_nonce'))
assert not transport.LIVE_EXPORTS and export.source is None and export.staging is None
root=HERE.parents[2]; metadata={}
for label,base,count in [('small','gemma-4-E2B-it',100),('large','gemma-4-31b-it-qat-w4a16-ct',220)]:
    path=root/'models'/base/'config.json';config=json.loads(path.read_text())['text_config']
    shapes=cycle.expected_shapes(config);assert len(shapes)==count
    metadata[label]=dict(config_path=str(path),config_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        tensor_count=count,full_BF16_bytes=2*sum(a*b for a,b in shapes.values()),canonical_shapes=shapes)
installed=Path('/home/kd/anaconda3/envs/vllm/lib/python3.12/site-packages/vllm/v1/engine')
pins={str(installed/n):hashlib.sha256((installed/n).read_bytes()).hexdigest() for n in ('core.py','async_llm.py')}
report=dict(passed=True,framework_imports=0,GPU_calls=0,model_payload_reads=0,
    K6_order_preserved=True,partial_reload_stays_paused=True,old_fresh_process_identity_rejected=True,
    actual_current_private_group_and_protocol_preserved=True,
    peer_copy_signature_and_retained_donor=True,stale_epoch_ACK_rejected=True,
    actor_source_sha256=pins,full_adapter_metadata=metadata,runtime_qualified=False)
(HERE/(PREFIX+'integration-proof-v1.json')).write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='full_adapter_metadata'}))
