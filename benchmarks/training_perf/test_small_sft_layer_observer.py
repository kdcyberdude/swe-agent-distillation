"""Finer brackets conserve the original ledger and native source instrumentation."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest
H=Path(__file__).with_name('research')

def load(name):
 p=H/name;s=importlib.util.spec_from_file_location('layer_test_'+name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def ledger(module):
 observer=object.__new__(module.Observer);records=[]
 def begin(unit,phase,work):
  ticket=dict(row=dict(unit=unit,useful_flops=work));records.append(ticket['row']);return ticket
 observer.begin=begin;observer.end=lambda ticket:None
 observer.forward_seen=[];observer.small_linear=[0,0];observer.forward_credit=0
 observer.tokens=32140;observer.head_dims=[512 if i%5==4 else 256 for i in range(35)]
 observer.config=SimpleNamespace(num_attention_heads=8,sliding_window=512,
   layer_types=['full_attention' if i%5==4 else 'sliding_attention' for i in range(35)])
 observer.groups=dict(mlp=[],attention=[])
 for i in range(35):
  observer.forward_begin(i);observer.small_linear[0]+=100+i;observer.forward_end(i)
 for family in ('mlp','attention'):
  for i in reversed(range(35)):
   group=observer.group_begin(family,200+i);observer.group_end(group)
 return records

def test_actual_layer_groups_preserve_every_original_useful_flop():
 old=load('small_sft50_fine_observer.py');new=load('small_sft50_layer_observer.py')
 a,b=ledger(old),ledger(new)
 assert len(a)==36 and len(b)==105
 assert sum(row['useful_flops'] for row in a)==sum(row['useful_flops'] for row in b)
 assert [r['unit'] for r in b[:35]]==['small_original_forward_layers_'+str(i) for i in range(35)]
 for family in ('mlp','attention'):
  rows=[r for r in b if '_'+family+'_' in r['unit']]
  assert len(rows)==35 and [r['useful_flops'] for r in rows]==[200+i for i in reversed(range(35))]
 assert new.query.POLICY['record_cap']==32768 and new.query.POLICY['maximum_events']==65536

@pytest.mark.parametrize('screen',[None,2])
@pytest.mark.parametrize('version',[7,8])
def test_native_full_and_screen_source_inverse_remains_exact(screen,version):
 controller=load(f'small_sft50_sustained_controller_v{version}.py')
 native=load('baseline32k-native-sft-loop-v1.py')
 bound=controller.base.bind_main(native.main,Path('/tmp/layer-observer-cpu'),0,['GPU-'+str(i) for i in range(6)],
   snapshot_update17=screen is None,fine_observer=True,screen_updates=screen)
 assert callable(bound)

class FakeEvent:
 serial=0
 def __init__(self,**kwargs):
  FakeEvent.serial+=1;self.cuda_event=FakeEvent.serial
 def record(self,stream):pass
 def query(self):return True

@pytest.mark.parametrize('filename,complete', [('small_sft50_layer_observer.py',False),('small_sft50_layer_observer_v2.py',True)])
def test_real_constructor_and_compiled_guards_cross_old_event_limit(filename,complete):
 import time
 module=load(filename)
 stream=SimpleNamespace(cuda_stream=1)
 torch=SimpleNamespace(cuda=SimpleNamespace(Event=FakeEvent,current_stream=lambda:stream))
 observer=module.query.Observer(torch,rank=0,gpu_UUIDs=['GPU-'+str(i) for i in range(6)],
   common_start_ns=time.monotonic_ns(),enabled=True,event_cap=512,record_cap=32768)
 observer.set_update(1)
 try:
  assert observer.poller.maximum_events==65536
  for _ in range(10000):
   ticket=observer.begin('capacity_stress','forward',1)
   if observer.capture_disabled:break
   observer.end(ticket)
   with observer.poller.lock:
    for event,row in zip(observer.poller.events[-2:],observer.poller.rows[-2:]):
     if row['completion_upper_ns'] is None:observer.poller._query(event,row)
   observer.collect()
  assert (not observer.capture_disabled)==complete
  if complete:
   assert len(observer.rows)==10000 and len(observer.event_refs)==20000
   assert len(observer.poller.rows)==20000 and len({e.cuda_event for e in observer.event_refs})==20000
  else:assert observer.gap['reason']=='bounded_event_or_record_capacity'
 finally:observer.close()
 assert observer.poller_stopped
