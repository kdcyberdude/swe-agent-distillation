"""Actual CUDA-event capacity stress beyond the complete600-run event requirement."""
import argparse,hashlib,importlib.util,json,os,signal,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
signal.alarm(105)
import torch
torch.set_num_threads(2);torch.set_num_interop_threads(1)
rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank)
torch.cuda.set_per_process_memory_fraction(2**30/torch.cuda.get_device_properties(rank).total_memory)
path=HERE/'small_sft50_layer_observer_v2.py';s=importlib.util.spec_from_file_location('capacity_actual',path);module=importlib.util.module_from_spec(s);s.loader.exec_module(module)
uuids=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(uuids)==6
observer=module.query.Observer(torch,rank=rank,gpu_UUIDs=uuids,common_start_ns=time.monotonic_ns(),
    enabled=True,event_cap=512,record_cap=32768)
observer.set_update(1);start=time.monotonic()
try:
 assert observer.poller.maximum_events==65536
 for _ in range(20000):
  ticket=observer.begin('actual_event_capacity_stress','forward',1)
  assert ticket is not None and not observer.capture_disabled
  observer.end(ticket);assert not observer.capture_disabled
  # Explicit event fences are solely for this no-model stress. They are not
  # injected into training and supply no performance or useful-model evidence.
  ticket['last'].synchronize()
  with observer.poller.lock:
   for event,row in zip(observer.poller.events[-2:],observer.poller.rows[-2:]):
    if row['completion_upper_ns'] is None:observer.poller._query(event,row)
  observer.collect();assert not observer.capture_disabled
 assert len(observer.rows)==20000 and len(observer.event_refs)==40000 and len(observer.poller.rows)==40000
 assert len({int(event.cuda_event) for event in observer.event_refs})==40000
finally:observer.close()
assert not observer.capture_disabled and observer.poller_stopped and not observer.pending
receipt=observer.receipt();a.output.mkdir(parents=True,exist_ok=True)
(a.output/f'rank{rank}.observer.json').write_text(json.dumps(receipt,indent=2)+'\n')
(a.output/f'rank{rank}.json').write_text(json.dumps(dict(rank=rank,GPU_UUID=uuids[rank],passed=True,
 records=20000,retained_events=40000,poller_maximum_events=observer.poller.maximum_events,
 record_cap=observer.record_cap,seconds=time.monotonic()-start,
 scope='Actual40000uniqueunreusedCUDAevents perGPU, fullretention/query/closeintegrity. Event-fenced stressonly; noSFT/modelwork/MFU/600proof. Compiledbegin+publish policybindings equalactualconstructor65536.'),indent=2)+'\n')
