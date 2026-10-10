"""Focused CPU descriptors for graph reset/pointers; frozen arithmetic reused."""
import argparse,ast,contextlib,copy,hashlib,importlib.util,json,os,pkgutil,random,resource,runpy,sys,time,types
from pathlib import Path
HERE=Path(__file__).resolve().parent
P='e2b-grpo-inference-graph-screen-resume-20261011-'
OLD='e2b-grpo-inference-megakernel-resume-20261011-'
def require(value,message):
 if not value:raise ValueError(message)
def main():
 began=time.monotonic();require(os.sched_getaffinity(0)=={43} and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),'Exact CPU-only proof allocation')
 argparse.ArgumentParser()
 allowed_write={HERE/(P+n) for n in ('source-proof-v1.json','preparation-v1.json','guide-v1.md')}
 physical_bytes=0;source_reads={}
 def audit(event,args):
  nonlocal physical_bytes
  if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
  path=Path(args[0]).resolve();mode=str(args[1]);flags=args[2]
  writing=any(c in mode for c in 'wax+') or bool(flags&(os.O_WRONLY|os.O_RDWR))
  if writing:require(path in allowed_write,'Unexpected proof write: '+str(path));return
  require(path.parent==HERE or '/site-packages/vllm/lora/' in str(path),'Unexpected payload/framework read: '+str(path))
  size=path.stat().st_size;require(size<=2<<20,'Single source cap');physical_bytes+=size;require(physical_bytes<=32<<20,'Source aggregate cap')
  source_reads[str(path)]=dict(bytes=size)
 sys.addaudithook(audit)
 oldprep=json.loads((HERE/(OLD+'preparation-v1.json')).read_bytes())
 prior=json.loads((HERE/(OLD+'source-proof-v1.json')).read_bytes())
 worker=HERE/(P+'worker-v1.py');namespace={'__name__':'_graph_screen_proof','__file__':str(worker)}
 exec(compile(worker.read_bytes(),str(worker),'exec'),namespace)
 expanded=namespace['source']();old=(HERE/(OLD+'operation-worker-v1.py')).read_text()
 restored=expanded.replace(namespace['NEW_TIMING'],namespace['OLD_TIMING'])
 restored=restored.replace("P='"+P+"'","P='"+OLD+"'").replace("HERE/(OLD+'candidate-v1.py')","HERE/(P+'candidate-v1.py')")
 restored=restored.replace('root_admitted_e2b_lora_expand_SM120_graph_operation_v1','root_admitted_e2b_lora_expand_SM120_operation_v1').replace('e2b_lora_expand_SM120_graph_operation_screen_v1','e2b_lora_expand_SM120_operation_screen_v1')
 restored=restored.replace("energy_scope='One graph replay of 100 reset+expand pairs per CUDA event window; energy unmeasured',timing_scope='GPU reset+native add per captured pair; one host graph submission per 100 operations; not actor latency',graph_original_adds_per_replay=REPLAYS,complete_graph_output_checks=True,stable_pointer_checks=True","energy_scope='Single short CUDA event intervals; no trustworthy isolated energy comparison claimed'")
 require(restored==old,'Whole original operation/arithmetic/reference/admission inverse')
 ast.parse(expanded);compile(expanded,str(worker),'exec')
 # Capture actual helper calls into CPU descriptors; no Torch or GPU imported.
 pending=None;operations=[]
 class Tensor:
  def __init__(self,value):self.value=value;self.pointer=id(self)
  def data_ptr(self):return self.pointer
  def copy_(self,other):
   def operation():self.value=other.value
   if pending is not None:pending.append(('reset',operation))
   else:operation()
   return self
  def float(self):return self
  def abs(self):return Tensor(abs(self.value))
  def __sub__(self,other):return Tensor(self.value-other.value)
  def __truediv__(self,n):return Tensor(self.value/n)
  def __radd__(self,n):return Tensor(n+self.value)
  def __le__(self,other):return Tensor(self.value<=other.value)
  def all(self):return self
  def item(self):return self.value
 class Stream:
  def wait_stream(self,other):operations.append('fence')
 class Graph:
  def __init__(self):self.calls=[];self.replays=0
  def replay(self):
   self.replays+=1
   for label,call in self.calls:call()
 @contextlib.contextmanager
 def graph_context(graph,stream):
  nonlocal pending
  require(pending is None,'Nested descriptor capture');pending=graph.calls
  try:yield
  finally:pending=None
 @contextlib.contextmanager
 def stream_context(stream):yield
 cuda=types.SimpleNamespace(Stream=Stream,current_stream=Stream,synchronize=lambda:operations.append('sync'),CUDAGraph=Graph,graph=graph_context,stream=stream_context)
 torch=types.SimpleNamespace(cuda=cuda,isfinite=lambda t:Tensor(abs(t.value)<float('inf')),all=lambda t:t)
 outputs={arm:Tensor(7) for arm in ('native','candidate')};initial=Tensor(7);x=Tensor(1);weights=[Tensor(3)];args=(Tensor(0),False)
 def expand(x,weights,output,*args,offset_start,add_inputs):
  require(offset_start==0 and add_inputs is True,'Original add invocation')
  def operation():output.value+=3
  if pending is not None:pending.append(('expand',operation))
  else:operation()
 methods=dict.fromkeys(outputs,expand)
 graphs,pointers=namespace['capture_batches'](torch,methods,x,weights,outputs,initial,args)
 require(all(len(g.calls)==200 and [label for label,_ in g.calls]==['reset','expand']*100 for g in graphs.values()),'Exactly 100 reset+expand pairs per graph')
 for _ in range(100):
  for graph in graphs.values():graph.replay()
 require(all(t.value==10 for t in outputs.values()),'Replay must not accumulate add_inputs')
 namespace['check_replays'](torch,outputs,Tensor(10),pointers,x,weights,initial,args)
 negatives=[]
 def reject(name,fn):
  try:fn()
  except (ValueError,TypeError,KeyError):negatives.append(name);return
  raise ValueError('Negative accepted: '+name)
 outputs['candidate'].value=13;reject('Accumulated candidate output',lambda:namespace['check_replays'](torch,outputs,Tensor(10),pointers,x,weights,initial,args));outputs['candidate'].value=10
 outputs['candidate'].pointer+=1;reject('Changed output pointer',lambda:namespace['check_replays'](torch,outputs,Tensor(10),pointers,x,weights,initial,args));outputs['candidate'].pointer-=1
 x.pointer+=1;reject('Changed input pointer',lambda:namespace['check_replays'](torch,outputs,Tensor(10),pointers,x,weights,initial,args));x.pointer-=1
 args[0].pointer+=1;reject('Changed metadata pointer',lambda:namespace['check_replays'](torch,outputs,Tensor(10),pointers,x,weights,initial,args));args[0].pointer-=1
 require('start.record();graphs[arm].replay();end.record();end.synchronize()' in expanded and "[('native','candidate'),('candidate','native')]*6" in expanded,'One host graph replay per event window; balanced 12 pairs')
 oldargv=sys.argv;sys.argv=[str(worker)]
 try:runpy.run_path(str(worker),run_name='__main__')
 finally:sys.argv=oldargv
 require(not any(n=='torch' or n.startswith('vllm') for n in sys.modules),'Proof imported framework')
 source_map=dict(oldprep['source_sha256'])
 source_map[str(worker)]=hashlib.sha256(worker.read_bytes()).hexdigest()
 for path,digest in source_map.items():require(hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,'Frozen inherited source changed: '+path)
 pins={str(HERE/(OLD+n)):dict(bytes=(HERE/(OLD+n)).stat().st_size,sha256=hashlib.sha256((HERE/(OLD+n)).read_bytes()).hexdigest()) for n in ('source-proof-v1.json','preparation-v1.json','evidence-map-v1.json')}
 gates={'whole_frozen_operation_contract_inverse':True,'original_candidate_kernel_reference_sampler_unchanged':True,'actual_source_parse_compile':True,'descriptor_captured_100_reset_expand_pairs':True,'repeated_replays_do_not_accumulate_add':True,'complete_output_reference_and_pair_gate':True,'stable_input_output_metadata_pointer_guards':True,'one_host_replay_per_100_original_adds_timed':True,'balanced_randomized_paired_windows':True,'physical_default_entry_framework_free':True,'complete_inherited_source_pins':True}
 receipt=dict(schema='e2b_LoRA_expand_SM120_graph_source_proof_v1',passed=True,source_review_passed=True,gates=gates,negative_controls=negatives,source_sha256=source_map,inherited_proof=pins,prior_source_only_proof_passed=prior.get('passed'),GPU_capture_or_numerical_test_performed=False,actual_actor_test_performed=False,performance_qualified=False,quality_qualified=False,resource=dict(CPU=43,CUDA_VISIBLE_DEVICES='',math_threads=1,physical_source_bytes=physical_bytes,wall_seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
 preparation=copy.deepcopy(oldprep);preparation.update(schema='held_e2b_LoRA_expand_SM120_graph_preparation_v1',source_sha256=source_map,operation_worker=str(worker),inherited_prerequisites=pins,graph_original_adds_per_replay=100,graph_stable_pointers=True,graph_reset_before_every_original_add=True,root_admission_schema='root_admitted_e2b_lora_expand_SM120_graph_operation_v1')
 preparation['timing']=dict(compile_warm_calls_per_arm=8,graph_warm_replays_per_arm=8,original_adds_per_graph_replay=100,balanced_randomized_pairs=12,event_window='One host graph replay containing 100 GPU reset+expand pairs; batch and per-original-add time include GPU reset',energy='unmeasured',complete_output_checks='Reference/native-candidate gates after warm replay and every trial',stable_pointers='Input/weights/output/initial/metadata checked across capture/replay')
 preparation['future_command'][1]=str(worker)
 preparation['remaining_holds'].insert(0,'Graph source independent review, actual CUDA capture/pointer/numerical/paired screen; primitive timing does not qualify actor/fullcycle')
 for name,value in (('source-proof-v1.json',receipt),('preparation-v1.json',preparation)):
  path=HERE/(P+name);require(not path.exists(),'Append-only source proof output')
  path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
 guide=HERE/(P+'guide-v1.md');require(not guide.exists(),'Append-only guide')
 guide.write_text('# Held E2B LoRA expand CUDA graph screen\n\nThe frozen B1/rank32 SM120 candidate and numerical contract are unchanged. Each native/candidate graph captures 100 GPU-resident output resets followed by the original add_inputs=True expand, using stable input, weight, output, base and metadata pointers. One graph replay per CUDA event window removes per-operation host submission; timings include the identical GPU reset cost. Both arms compile outside capture, warm eight graph replays, then run twelve balanced seeded randomized AB/BA pairs. Complete outputs and pointers are checked after warmup and every trial. No repeated add accumulation is admitted.\n\nThe three retained shape cases, both scratch dtypes, pointwise tolerances and represented BF16 FP32 reference are inherited exactly. This is a primitive graph diagnostic, not the actor graph, a fused megakernel, a genuine learner cycle or a gain/quality claim. Synthetic operands have retained production shapes, rather than exported production values. Energy is unmeasured.\n\nDefault invocation imports no framework. Explicit root admission uses the preparation future_command, exact UUID/source closure and the original CPU3/RSS4GiB/reservedCUDA1GiB/wall180s/output2MiB limits. Interpreter binary/backend/resource/lease closure, independent review and GPU correctness/latency remain held. Root alone dispatches; GPU6 and actor/service edits are excluded.\n')
 print(json.dumps(dict(passed=True,gates=len(gates),negatives=len(negatives),resources=receipt['resource'])))
if __name__=='__main__':main()
