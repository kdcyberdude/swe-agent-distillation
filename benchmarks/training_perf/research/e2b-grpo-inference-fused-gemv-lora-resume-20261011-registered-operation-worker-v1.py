"""Default-off registered Punica expand graph screen; no actor or GEMV fusion."""
import hashlib
from pathlib import Path
from types import FunctionType,ModuleType,SimpleNamespace
HERE=Path(__file__).resolve().parent
P='e2b-grpo-inference-fused-gemv-lora-resume-20261011-'
GRAPH='e2b-grpo-inference-graph-screen-resume-20261011-'
GRAPH_SHA='e9ce6a32e792ed1486c50aa3e3dcd12327fd88b7538137110fdd35a1cf815f34'
BINDING_SHA='4c623eb61005377688eeacf90df2ab4714abac2d57eb14918ca208e590e6b26c'
REPLAYS=100
OLD_BINDING=""" spec=importlib.util.spec_from_file_location('_e2b_expand_launch',HERE/(OLD+'candidate-v1.py'));candidate=importlib.util.module_from_spec(spec);spec.loader.exec_module(candidate)
 modified=candidate.make_expand(native,enabled=True,capability=(12,0));baseline=native._lora_expand
 require(candidate.make_expand(native) is baseline,'Default-off identity differs')
"""
NEW_BINDING=""" from vllm.lora.punica_wrapper import punica_gpu as punica
 binding=pinned_module(HERE/(P+'expand-binding-v1.py'),BINDING_SHA)
 original=native.lora_expand
 require(binding.install() is None and punica.lora_expand is original,'Default-off registered caller identity differs')
 active=binding.install(native,punica,enabled=True,capability=(12,0))
 require(active['status']=='installed' and native.lora_expand is original,'Registered caller installation failed')
"""
def require(value,message):
 if not value:raise ValueError(message)
def pinned_module(path,digest):
 raw=path.read_bytes();require(hashlib.sha256(raw).hexdigest()==digest,'Frozen source changed: '+str(path))
 module=ModuleType('_e2b_registered_operation_'+path.stem);module.__file__=str(path)
 exec(compile(raw,str(path),'exec'),vars(module));return module
def registered_methods(punica,active,meta,args):
 # Exercise the installed add_expand body with real LoRAKernelMeta. Only these
 # two caller attributes are needed; this is not the full Punica constructor.
 function=punica.PunicaWrapperGPU.add_expand
 require(function.__globals__ is vars(punica) and punica.lora_expand is active['replacement'],'Actual installed caller globals required')
 native_globals=dict(function.__globals__);native_globals['lora_expand']=active['original']
 baseline=FunctionType(function.__code__,native_globals,function.__name__,function.__defaults__,function.__closure__)
 baseline.__kwdefaults__=function.__kwdefaults__
 caller=object.__new__(punica.PunicaWrapperGPU)
 caller.token_mapping_meta=meta;caller.lora_config=SimpleNamespace(specialize_active_lora=False)
 expected=tuple(id(t) for t in args)
 def call(method,inputs,weights,output,*metadata,offset_start=0,add_inputs=False):
  require(tuple(id(t) for t in metadata)==expected,'Original graph metadata objects changed')
  return method(caller,output,inputs,tuple(weights),tuple(w.shape[2] for w in weights),offset_start=offset_start,add_inputs=add_inputs)
 def native(inputs,weights,output,*metadata,**kwargs):return call(baseline,inputs,weights,output,*metadata,**kwargs)
 def candidate(inputs,weights,output,*metadata,**kwargs):return call(function,inputs,weights,output,*metadata,**kwargs)
 require(baseline.__code__ is function.__code__ and baseline.__globals__['lora_expand'] is active['original'],'Original caller source/schema changed')
 return dict(native=native,candidate=candidate)
def source():
 graph=pinned_module(HERE/(GRAPH+'worker-v1.py'),GRAPH_SHA)
 for name in ('capture_batches','check_replays','pointer_witness'):globals()[name]=getattr(graph,name)
 text=graph.source();require(text.count(OLD_BINDING)==1,'Exact frozen direct-call seam changed')
 text=text.replace(OLD_BINDING,NEW_BINDING)
 old="   methods={'native':baseline,'candidate':modified}"
 require(text.count(old)==1,'Exact frozen caller seam changed')
 text=text.replace(old,'   methods=registered_methods(punica,active,meta,args)')
 text=text.replace("P='"+GRAPH+"'","P='"+P+"'")
 text=text.replace("P+'preparation-v1.json'","P+'registered-operation-preparation-v1.json'")
 text=text.replace('root_admitted_e2b_lora_expand_SM120_graph_operation_v1','root_admitted_e2b_lora_expand_SM120_registered_Punica_graph_operation_v1')
 text=text.replace('e2b_lora_expand_SM120_graph_operation_screen_v1','e2b_lora_expand_SM120_registered_Punica_graph_operation_screen_v1')
 text=text.replace("timing_scope='GPU reset+native add per captured pair; one host graph submission per 100 operations; not actor latency'","timing_scope='GPU reset+registered-op add via actual Punica body per captured pair; one host graph submission per 100 operations; not actor latency'")
 old=" result=dict(schema="
 require(text.count(old)==1,'Exact frozen result seam changed')
 text=text.replace(old," require(active['counts']['eligible_calls']>0 and active['counts']['native_fallback_calls']==0 and punica.lora_expand is active['replacement'] and active['library'] is binding._ACTIVE['library'],'Eligible actual caller path and retained Library required')\n"+old)
 text=text.replace("cases=records,wall_seconds=","cases=records,registered_operator=binding.NAMESPACE+'::'+binding.OP,registered_schema=active['schema'],registered_dispatch_counts=dict(active['counts']),registered_counter_scope=active['counter_scope'],Library_retained_until_process_exit=True,actual_installed_Punica_add_expand_body=True,full_Punica_constructor_exercised=False,actor_loaded=False,wall_seconds=")
 return text
exec(compile(source(),str(Path(__file__).resolve()),'exec'),globals())
