"""Default-off graph screen; exact frozen operation contract, GPU reset per add."""
import hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
OLD='e2b-grpo-inference-megakernel-resume-20261011-'
P='e2b-grpo-inference-graph-screen-resume-20261011-'
BASE_SHA='1db517ea1018bdc37c64e9506aae0ccb9ba36db369626f10f61cf494e74c0aab'
REPLAYS=100
OLD_TIMING='''   # add_inputs remains True for every replay: reset before each sample, outside events.
   for arm in methods:
    for _ in range(8):outputs[arm].copy_(initial);methods[arm](x,weights,outputs[arm],*args,offset_start=0,add_inputs=True)
   torch.cuda.synchronize();trials=[]
   orders=[('native','candidate'),('candidate','native')]*6;rng.shuffle(orders)
   for order in orders:
    require(time.monotonic()-began<BUDGET['wall_seconds'],'Operation wall cap exceeded')
    trial={'order':list(order)}
    for arm in order:
     # Each invocation must represent the original one-shot add, rather than accumulating updates.
     outputs[arm].copy_(initial);torch.cuda.synchronize();start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
     start.record();methods[arm](x,weights,outputs[arm],*args,offset_start=0,add_inputs=True);end.record();end.synchronize()
     trial[arm+'_milliseconds']=start.elapsed_time(end)
    trials.append(trial)
'''
NEW_TIMING='''   graphs,pointers=capture_batches(torch,methods,x,weights,outputs,initial,args)
   for arm in methods:
    for _ in range(8):graphs[arm].replay()
   torch.cuda.synchronize();check_replays(torch,outputs,reference,pointers,x,weights,initial,args)
   trials=[];orders=[('native','candidate'),('candidate','native')]*6;rng.shuffle(orders)
   for order in orders:
    require(time.monotonic()-began<BUDGET['wall_seconds'],'Operation wall cap exceeded')
    trial={'order':list(order),'original_adds_per_graph_replay':REPLAYS}
    for arm in order:
     torch.cuda.synchronize();start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
     start.record();graphs[arm].replay();end.record();end.synchronize()
     milliseconds=start.elapsed_time(end)
     trial[arm+'_batch_milliseconds']=milliseconds;trial[arm+'_milliseconds_per_original_add_including_reset']=milliseconds/REPLAYS
     check_replays(torch,outputs,reference,pointers,x,weights,initial,args)
    trials.append(trial)
'''
def pointer_witness(x,weights,outputs,initial,args):
 return tuple(t.data_ptr() for t in (x,*weights,initial,*outputs.values(),*(t for t in args if hasattr(t,'data_ptr'))))
def capture_batches(torch,methods,x,weights,outputs,initial,args):
 # Compile both native routes outside capture; neither input nor weight is changed.
 stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
 with torch.cuda.stream(stream):
  for arm,method in methods.items():
   for _ in range(8):outputs[arm].copy_(initial);method(x,weights,outputs[arm],*args,offset_start=0,add_inputs=True)
 torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
 pointers=pointer_witness(x,weights,outputs,initial,args);graphs={}
 for arm,method in methods.items():
  graph=torch.cuda.CUDAGraph()
  with torch.cuda.graph(graph,stream=stream):
   for _ in range(REPLAYS):
    outputs[arm].copy_(initial);method(x,weights,outputs[arm],*args,offset_start=0,add_inputs=True)
  graphs[arm]=graph
  graph.replay()
 torch.cuda.synchronize()
 require(pointer_witness(x,weights,outputs,initial,args)==pointers,'Captured input/output/metadata pointers changed')
 return graphs,pointers
def check_replays(torch,outputs,reference,pointers,x,weights,initial,args):
 require(pointer_witness(x,weights,outputs,initial,args)==pointers,'Replay input/output/metadata pointers changed')
 for arm,value in outputs.items():
  difference=(value.float()-reference.float()).abs();bound=1/512+reference.float().abs()/128
  require(torch.isfinite(value).all().item() and torch.all(difference<=bound).item(),'Complete graph output reference gate failed: '+arm)
 difference=(outputs['native'].float()-outputs['candidate'].float()).abs()
 require(torch.all(difference<=1/512+outputs['native'].float().abs()/128).item(),'Complete graph native/candidate gate failed')
def source():
 raw=(HERE/(OLD+'operation-worker-v1.py')).read_bytes()
 if hashlib.sha256(raw).hexdigest()!=BASE_SHA:raise ValueError('Frozen operation source changed')
 text=raw.decode()
 if text.count(OLD_TIMING)!=1:raise ValueError('Exact timing seam changed')
 text=text.replace(OLD_TIMING,NEW_TIMING)
 text=text.replace("P='"+OLD+"'","P='"+P+"'")
 text=text.replace("HERE/(P+'candidate-v1.py')","HERE/(OLD+'candidate-v1.py')")
 text=text.replace('root_admitted_e2b_lora_expand_SM120_operation_v1','root_admitted_e2b_lora_expand_SM120_graph_operation_v1')
 text=text.replace('e2b_lora_expand_SM120_operation_screen_v1','e2b_lora_expand_SM120_graph_operation_screen_v1')
 text=text.replace("energy_scope='Single short CUDA event intervals; no trustworthy isolated energy comparison claimed'","energy_scope='One graph replay of 100 reset+expand pairs per CUDA event window; energy unmeasured',timing_scope='GPU reset+native add per captured pair; one host graph submission per 100 operations; not actor latency',graph_original_adds_per_replay=REPLAYS,complete_graph_output_checks=True,stable_pointer_checks=True")
 return text
exec(compile(source(),str(Path(__file__).resolve()),'exec'),globals())
