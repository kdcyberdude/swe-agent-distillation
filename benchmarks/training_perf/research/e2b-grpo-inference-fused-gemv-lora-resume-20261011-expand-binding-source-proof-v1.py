"""Focused installed caller/registration descriptors; no framework or GPU."""
import ast,hashlib,json,math,os,resource,sys,time
from pathlib import Path
from types import ModuleType,SimpleNamespace
ROOT=Path('/home/kd/Desktop/proj/gemma_swe');HERE=Path(__file__).resolve().parent
P='e2b-grpo-inference-fused-gemv-lora-resume-20261011-';V=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm'
def require(value,message):
 if not value:raise ValueError(message)
def main():
 began=time.monotonic();require(os.sched_getaffinity(0)=={43} and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),'Exact CPU-only allocation')
 reads=0
 def audit(event,args):
  nonlocal reads
  if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
  path=Path(args[0]).resolve();writing=any(c in str(args[1]) for c in 'wax+') or bool(args[2]&(os.O_WRONLY|os.O_RDWR))
  if writing:require(path.parent==HERE and path.name.startswith(P+'expand-binding-') and path.suffix in ('.json','.md'),'Owned proof outputs only');return
  require(path.parent==HERE or str(path).startswith(str(V)+'/'),'No artifact/framework read')
  size=path.stat().st_size;require(size<=2<<20,'Single source cap');reads+=size;require(reads<=32<<20,'Source cap')
 sys.addaudithook(audit)
 binding_path=HERE/(P+'expand-binding-v1.py');binding_raw=binding_path.read_bytes()
 expand_path=V/'lora/ops/triton_ops/lora_expand_op.py';expand_source=expand_path.read_text()
 punica_path=V/'lora/punica_wrapper/punica_gpu.py';punica_source=punica_path.read_text()
 utils_path=V/'lora/ops/triton_ops/utils.py';utils_source=utils_path.read_text()
 register_path=V/'utils/torch_utils.py';register_source=register_path.read_text()
 gpuworker_path=V/'v1/worker/gpu_worker.py';gpuworker_source=gpuworker_path.read_text()
 def fresh_binding():
  module=ModuleType('_CPU_expand_binding');module.__file__=str(binding_path)
  exec(compile(binding_raw,str(binding_path),'exec'),vars(module));return module
 binding=fresh_binding();before=reads
 require(binding.install() is None and binding.arm_before_capture() is None and reads==before,'Disabled no-read/no-framework path')
 require(binding.install(enabled=True,capability=(8,9)) is None and reads==before,'Other device keeps native binding')
 negatives=[]
 def rejects(name,fn):
  try:fn()
  except (ValueError,AssertionError):negatives.append(name);return
  raise ValueError('Negative accepted: '+name)
 rejects('Nonboolean opt-in',lambda:binding.install(enabled=1))
 CUDA=SimpleNamespace(type='cuda',index=0);CPU=SimpleNamespace(type='cpu',index=None)
 class Tensor:
  def __init__(self,shape,dtype='BF16',device=CUDA,value=None):self.shape=tuple(shape);self.dtype=dtype;self.device=device;self.value=value;self.contiguous=True
  @property
  def ndim(self):return len(self.shape)
  def size(self,i):return self.shape[i]
  def stride(self,i):return math.prod(self.shape[i+1:])
  def is_contiguous(self):return self.contiguous
  def numel(self):return math.prod(self.shape)
  def item(self):require(self.device.type=='cpu','No descriptor GPU scalar read');return self.value
  def view(self,*args):return self
  def view_as(self,other):return self
 class Schema:
  def __init__(self,text):self.text=text;self.name=text.split('(')[0];self.returns=();self.arguments=[SimpleNamespace(name='output_tensor',alias_info=SimpleNamespace(is_write=True))]
  def __str__(self):return self.text
 class Operator:
  def __init__(self,schema,function=None):self.default=SimpleNamespace(_schema=Schema(schema));self.function=function;self.calls=0
  def __call__(self,*args,**kwargs):self.calls+=1;return self.function(*args,**kwargs)
 schema='vllm::lora_expand(Tensor inputs, Tensor[] lora_b_weights, Tensor(a!) output_tensor, Tensor token_lora_mapping, Tensor token_indices_sorted_by_lora_ids, Tensor num_tokens_per_lora, Tensor lora_token_start_loc, Tensor lora_ids, Tensor no_lora_flag_cpu, Tensor num_active_loras, int offset_start=0, bool add_inputs=False) -> ()'
 def inference_mode():
  def decorate(function):
   def wrapped(*args,**kwargs):return function(*args,**kwargs)
   wrapped.__wrapped__=function;return wrapped
  return decorate
 class Launch:
  def __init__(self):self.calls=[]
  def __getitem__(self,grid):return lambda *args,**kwargs:self.calls.append((grid,args,kwargs))
 def backend():
  ops=SimpleNamespace(vllm=SimpleNamespace());libraries=[]
  class Library:
   def __init__(self,namespace,kind):require(kind=='DEF','Private definition Library');self.namespace=namespace;libraries.append(self);setattr(ops,namespace,SimpleNamespace())
   def define(self,text):self.opname=text.split('(')[0];setattr(getattr(ops,self.namespace),self.opname,Operator(self.namespace+'::'+text))
   def impl(self,name,function,dispatch_key):require(dispatch_key=='CUDA','Exact native backend');getattr(getattr(ops,self.namespace),name).function=function
  torch=SimpleNamespace(Tensor=Tensor,float16='FP16',bfloat16='BF16',float32='FP32',int32='I32',bool='BOOL',inference_mode=inference_mode,ops=ops,library=SimpleNamespace(Library=Library))
  native=ModuleType('_installed_expand_descriptor');native.__file__=str(expand_path);native.torch=torch;native.envs=SimpleNamespace(VLLM_LORA_ENABLE_DUAL_STREAM=False);native.supports_pdl=lambda _:False;native.triton=SimpleNamespace(cdiv=lambda a,b:(a+b-1)//b)
  node=next(n for n in ast.parse(utils_source).body if isinstance(n,ast.FunctionDef) and n.name=='get_lora_op_configs');node.decorator_list=[]
  ns=dict(is_batch_invariant=False,load_lora_op_config=lambda *a:None,logger=SimpleNamespace(warning_once=lambda *a:None),next_power_of_2=lambda n:1<<(n-1).bit_length(),Any=object)
  exec(compile(ast.Module(body=[node],type_ignores=[]),str(utils_path),'exec'),ns);native.get_lora_op_configs=ns['get_lora_op_configs']
  kernel=Launch();native._lora_expand_kernel=kernel;native._get_lora_b_ptr=lambda weights,offset,device:(offset,'original_native_ptr',32,32,1,weights[0].shape[-2],True,max(w.shape[-2] for w in weights))
  fn=next(n for n in ast.parse(expand_source).body if isinstance(n,ast.FunctionDef) and n.name=='_lora_expand');fn.decorator_list=[]
  exec(compile(ast.Module(body=[fn],type_ignores=[]),str(expand_path),'exec'),vars(native));native._lora_expand=inference_mode()(native._lora_expand)
  original=Operator(schema,native._lora_expand);ops.vllm.lora_expand=original;native.lora_expand=original
  punica=ModuleType('_installed_punica_descriptor');punica.__file__=str(punica_path);punica.torch=torch;punica.lora_expand=original
  cls=next(n for n in ast.parse(punica_source).body if isinstance(n,ast.ClassDef) and n.name=='PunicaWrapperGPU');method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='add_expand')
  wrapper=ast.ClassDef(name='PunicaWrapperGPU',bases=[],keywords=[],body=[method],decorator_list=[])
  exec(compile(ast.fix_missing_locations(ast.Module(body=[wrapper],type_ignores=[])),str(punica_path),'exec'),vars(punica))
  return native,punica,kernel,libraries
 def operands(widths=(1536,),dtype='FP32'):
  x=Tensor((len(widths),1,32),dtype);weights=[Tensor((1,1,n,32)) for n in widths];output=Tensor((1,sum(widths)))
  meta=[Tensor(shape,'I32') for shape in ((1,),(1,),(2,),(3,),(2,))]+[Tensor((1,),'BOOL',CPU,False),Tensor((1,),'I32',CPU,2)]
  return x,weights,output,meta
 native,punica,kernel,libraries=backend();original=native.lora_expand;original_getter=native.get_lora_op_configs;original_function=native._lora_expand
 active=binding.install(native,punica,enabled=True,capability=(12,0));require(len(libraries)==1 and active['status']=='installed','Private registration installed')
 require(native.lora_expand is original and native._lora_expand is original_function and native.get_lora_op_configs is original_getter and active['schema']==schema,'Original op/function/getter unchanged')
 require(str(punica.lora_expand.default._schema).replace(binding.NAMESPACE+'::'+binding.OP,'vllm::lora_expand',1)==schema,'Exact original schema/output mutation copied')
 kernel_call=next(n for n in ast.walk(ast.parse(expand_source)) if isinstance(n,ast.Call) and isinstance(n.func,ast.Subscript) and isinstance(n.func.value,ast.Name) and n.func.value.id=='_lora_expand_kernel')
 bm_index=next(i for i,a in enumerate(kernel_call.args) if isinstance(a,ast.Name) and a.id=='BLOCK_M')
 caller=punica.PunicaWrapperGPU();caller.lora_config=SimpleNamespace(specialize_active_lora=False)
 records=[]
 for widths in binding.CASES:
  for dtype in ('FP32','BF16'):
   x,weights,output,meta=operands(widths,dtype);caller.token_mapping_meta=SimpleNamespace(meta_args=lambda *a:tuple(meta))
   original(x,weights,output,*meta,offset_start=0,add_inputs=True);before=kernel.calls[-1]
   caller.add_expand(output,x,tuple(weights),widths);after=kernel.calls[-1]
   changed=[i for i,(a,b) in enumerate(zip(before[1],after[1])) if a!=b]
   require(before[0]==after[0] and before[2]==after[2] and changed==[bm_index] and before[1][bm_index]==64 and after[1][bm_index]==16,'Actual Punica→registered private op changes BM only')
   records.append(dict(widths=list(widths),dtype=dtype,registered_dispatch=True,changed_argument=bm_index))
 fallbacks=[]
 def fallback(name,mutate,*,expected_error=False):
  x,w,o,m=operands();settings={'offset_start':0,'add_inputs':True};mutate(x,w,o,m,settings)
  count=original.calls;eligible_count=active['counts']['eligible_calls']
  try:punica.lora_expand(x,w,o,*m,**settings)
  except AssertionError:require(expected_error,'Unexpected original error')
  require(original.calls==count+1 and active['counts']['eligible_calls']==eligible_count,'Exactly one native fallback: '+name);fallbacks.append(name)
 fallback('Prefill batch2',lambda x,w,o,m,s:(setattr(x,'shape',(1,2,32)),setattr(o,'shape',(2,1536)),setattr(m[0],'shape',(2,)),setattr(m[1],'shape',(2,))))
 fallback('Rank16',lambda x,w,o,m,s:(setattr(x,'shape',(1,1,16)),setattr(w[0],'shape',(1,1,1536,16))))
 fallback('Other width256',lambda x,w,o,m,s:(setattr(w[0],'shape',(1,1,256,32)),setattr(o,'shape',(1,256))))
 fallback('FP16 input',lambda x,w,o,m,s:setattr(x,'dtype','FP16'))
 fallback('FP16 weight/output',lambda x,w,o,m,s:(setattr(w[0],'dtype','FP16'),setattr(o,'dtype','FP16')))
 fallback('Different CUDA index',lambda x,w,o,m,s:setattr(x,'device',SimpleNamespace(type='cuda',index=1)))
 fallback('Offset64',lambda x,w,o,m,s:s.update(offset_start=64))
 fallback('Dual-stream addFalse',lambda x,w,o,m,s:s.update(add_inputs=False))
 fallback('Metadata slots3',lambda x,w,o,m,s:(setattr(m[2],'shape',(3,)),setattr(m[3],'shape',(4,)),setattr(m[4],'shape',(3,))))
 fallback('No-LoRA CPU flag',lambda x,w,o,m,s:setattr(m[5],'value',True))
 fallback('Noncontiguous output native assertion',lambda x,w,o,m,s:setattr(o,'contiguous',False),expected_error=True)
 native.get_lora_op_configs=lambda *a,**k:{**original_getter(*a,**k),'block_m':32}
 fallback('Tuned config',lambda *a:None);require(kernel.calls[-1][1][bm_index]==32,'Native tuned backend preserved');native.get_lora_op_configs=original_getter
 x,w,o,m=operands((2048,2048,2048));count=original.calls;punica.lora_expand(x,w,o,*m,offset_start=0,add_inputs=True);require(original.calls==count+1,'Same maxwidth/nslices but untested tuple falls back');fallbacks.append('Untested full width tuple')
 rejects('Repeated mutable installation',lambda:binding.install(native,punica,enabled=True,capability=(12,0)))
 for failure in (False,True):
  module=fresh_binding();n,p,k,libs=backend();events=[]
  class Runner:
   def __init__(self):
    require(p.lora_expand is module._ACTIVE['replacement'],'Install must precede original constructor/capture');events.append('original_constructor_once')
    if failure:raise ValueError('Injected constructor failure')
    self.captured_operator=p.lora_expand
  saved=Runner.__init__;module.arm_before_capture(Runner,n,p,enabled=True,capability_read=lambda:(12,0))
  if failure:rejects('Constructor failure preserved/restored',lambda:Runner())
  else:
   runner=Runner();require(runner.captured_operator is module._ACTIVE['replacement'],'Captured binding stable')
   require(module.install() is None and runner.captured_operator is p.lora_expand,'Disabled call cannot reconfigure existing graph binding')
  require(Runner.__init__ is saved and events==['original_constructor_once'] and module._ACTIVE['library'] is libs[0],'Finally restores hook; failed/success Library retained')
 tree=ast.parse(gpuworker_source);set_device=next(n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='set_device_index')
 constructor=next(n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='GPUModelRunnerV1');require(set_device.lineno<constructor.lineno,'Classic runner created after actual device selection')
 register_fn=next(n for n in ast.parse(register_source).body if isinstance(n,ast.FunctionDef) and n.name=='direct_register_custom_op');require(any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='impl' for n in ast.walk(register_fn)),'Installed real direct registration dispatch seam')
 physical={'__name__':'__main__','__file__':str(binding_path)};exec(compile(binding_raw,str(binding_path),'exec'),physical)
 require(not any(n=='torch' or n.startswith('vllm') for n in sys.modules),'Framework imported')
 pins=json.loads((HERE/(P+'design-v1.json')).read_bytes())['source_pins'];pins[str(binding_path)]=dict(bytes=len(binding_raw),sha256=hashlib.sha256(binding_raw).hexdigest())
 for path,pin in pins.items():raw=Path(path).read_bytes();require(len(raw)==pin['bytes'] and hashlib.sha256(raw).hexdigest()==pin['sha256'],'Source pin changed: '+path)
 gates=dict(default_off_no_reads_or_framework=True,exact_original_schema_and_mutation=True,actual_installed_Punica_caller_registered_dispatch=True,all_six_eligible_descriptor_BM64_to16_only=True,original_native_op_function_getter_kernel_helpers_unchanged=True,full_argument_native_fallbacks=True,no_GPU_metadata_scalar_read=True,one_shot_classic_runner_hook_before_capture=True,normal_and_failed_constructor_finally_restored=True,immutable_library_and_captured_binding_until_process_exit=True,physical_default_entry_and_complete_source_pins=True)
 result=dict(schema='e2b_registered_expand_binding_source_proof_v1',passed=True,source_only=True,gates=gates,blockers=[],eligible_descriptors=records,native_fallback_controls=fallbacks,rejection_controls=negatives,source_pins=pins,framework_imports=0,GPU_calls=0,actual_artifact_reads=0,not_earned=['Actual Torch private registration/backend/capture','Actual actor installation/current recipe/graph/sampling/q/RNG','Actor gain, genuine learner/fullcycle and quality','Fused GEMV implementation'],resources=dict(CPU=43,CUDA_VISIBLE_DEVICES='',math_threads=1,physical_source_bytes=reads,wall_seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
 preparation=dict(schema='held_e2b_registered_expand_integration_preparation_v1',default_off=True,dispatch_allowed=False,root_admitted=False,binding=str(binding_path),source_pins=pins,capability=[12,0],GPU_proposal=dict(physical_index=0,UUID='GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4',card='RTX5090'),eligible_widths=[list(c) for c in binding.CASES],native_fallback_for_all_noneligible_calls=True,registered_operator=binding.NAMESPACE+'::'+binding.OP,mutation=['output_tensor'],installation_api='arm_before_capture(classic_GPUModelRunner,native_expand_module,punica_module,enabled=True,capability_read=post_initialized_actual_capability)',root_actor_entry_and_manifest_prepared=False,future_screen=dict(first='Root-admitted actual registered/Punica operation+CUDA graph screen, then paired fresh graph actor request',primitive_budget=dict(CPU_threads=3,RSS_bytes=4<<30,CUDA_reserved_bytes=1<<30,wall_seconds=180,artifact_bytes=2<<20),actor_pair_proposal=dict(CPU_threads=3,RSS_GiB=50,GPU_increment_MiB=30000,arm_seconds=240,pair_seconds=480,prompt='Same retained original request',seed=731731,generation_cap=512,graph='FULL_DECODE_ONLY/[1]/max_loras1/specialize_active_lora=False',sampling='Original sampler/q/normalizer/RNG/commits unchanged'),future_command=None),remaining_holds=result['not_earned']+['Independent source review/root source+device+interpreter/backend+cost+lease admission','Bounded actual operation/actor worker entries and request witnesses'],performance_qualified=False,whole_cycle_qualified=False,quality_qualified=False)
 for suffix,obj in [('expand-binding-source-proof-v1.json',result),('expand-binding-preparation-v1.json',preparation)]:
  path=HERE/(P+suffix);require(not path.exists(),'Append-only owned receipt');path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
 guide=HERE/(P+'expand-binding-guide-v1.md');require(not guide.exists(),'Append-only guide')
 guide.write_text('Default-off registered expand binding; no GEMV fusion\n\nThe new private op copies the actual original schema/output mutation and binds only the real Punica.add_expand global. The registered original, native wrapper/getter/kernel/helpers and installed files stay unchanged. Full argument guards select only the three GPU-tested width tuples, both represented scratch dtypes and exact native default config; every other call uses the saved original registered op. CPU descriptors execute actual installed Punica/native AST and verify dispatch plus BM-only changes; they do not perform Torch registration or GPU capture.\n\narm_before_capture temporarily wraps the classic runner constructor, after actual device selection and before constructor/profile/capture, and restores the constructor in finally. The selected binding, callable and Library stay immutable until the fresh worker process exits, including startup failures. There is no in-process uninstall. Counters describe Python eager/warm/capture calls, not GPU replay kernel counts.\n\nRoot actor entry/source manifest, actual dispatcher/capture and sampling/q/normalizer/RNG/commit witnesses remain HELD. No actual GPU worker command is admitted by this preparation. Proposed primitive3CPU/4GiBRSS/1GiBreservedCUDA/180s/2MiB precedes the inherited fresh graph actor pair3CPU/50GiBRSS/30000MiBincrement/480s. Root alone authors/admit/dispatches the bounded entry and checks device/backend/interpreter/cost/leases. No current recipe, sampler, actor/service or running source is altered. Actor/fullcycle/learner/quality gain and fused GEMV remain unknown.\n')
 print(json.dumps(dict(passed=True,gates=len(gates),fallbacks=len(fallbacks),rejections=len(negatives),resources=result['resources'])))
if __name__=='__main__':main()
