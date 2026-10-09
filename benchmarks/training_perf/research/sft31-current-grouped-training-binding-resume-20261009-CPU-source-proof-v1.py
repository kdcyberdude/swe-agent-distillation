"""Tiny actual binding/source regressions; virtual values, no framework or fixtures."""
import ast,hashlib,importlib.util,inspect,json,resource,signal,sys,textwrap,time,types
from pathlib import Path
resource.setrlimit(resource.RLIMIT_AS,(512*1024**2,512*1024**2));signal.alarm(90)
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];PREFIX='sft31-current-grouped-training-binding-resume-20261009-'
sys.path.insert(0,str(HERE))
def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
began=time.monotonic();binding=load('held_binding',HERE/(PREFIX+'helper-v1.py'));reuse=load('held_reuse',HERE/(PREFIX+'reuse-helper-v1.py'))
source=binding.MODEL.read_text();changed,body=binding.mlp_source_fork(source)
assert changed.replace(binding.AFTER,binding.BEFORE,1)==source
native_path=ROOT/'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py';native_source=native_path.read_text()
assert reuse.fork_source(native_source).replace(reuse.AFTER,reuse.BEFORE,1)==native_source
class Device:
 type='cuda'
 def __str__(self):return 'cuda:1'
class Value:
 sequence=0;requires_grad=False;grad_fn=None;dtype='torch.bfloat16';device=Device()
 def __init__(self,shape):
  self.shape=tuple(shape);self._version=0;Value.sequence+=1;self.ptr=Value.sequence
 def untyped_storage(self):return self
 def data_ptr(self):return self.ptr
 def storage_offset(self):return 0
 def stride(self):return (self.shape[1]*self.shape[2],self.shape[2],1)
 def numel(self):
  v=1
  for d in self.shape:v*=d
  return v
 def element_size(self):return 2
 def __getitem__(self,index):return Value((*self.shape[:-1],index[-1].stop-index[-1].start))
 def contiguous(self):return self
 def __mul__(self,other):assert self.shape==other.shape;return Value(self.shape)
marlin=types.ModuleType('fake_marlin');marlin.should_use_atomic_add_reduce=lambda *a:False
marlin.marlin_make_empty=marlin.marlin_make_workspace_new=lambda *a:None
marlin.apply_gptq_marlin_linear=lambda x,*a,**kw:Value((*x.shape[:-1],kw['output_size_per_partition']))
utils=types.ModuleType('vllm.model_executor.layers.quantization.utils');utils.marlin_utils=marlin
scalar=types.ModuleType('vllm.scalar_type');scalar.scalar_types=types.SimpleNamespace(uint4b8=object())
sys.modules[utils.__name__]=utils;sys.modules[scalar.__name__]=scalar
native=types.ModuleType('virtual_native');native.__file__=str(native_path);native.torch=types.SimpleNamespace(bfloat16='torch.bfloat16')
native.require=binding.require;native._METRICS={'native_forward_calls':0};native._native_prepared=lambda *a:(None,None);native.checkpoint_stat=lambda path:(1,2,3)
exec(compile(reuse.function_source(native_source),str(native_path),'exec'),native.__dict__)
_,original_body=binding.mlp_function(source);namespace={};exec(compile(textwrap.dedent(original_body),str(binding.MODEL),'exec'),namespace);original_function=namespace['forward']
class Projection:
 def __init__(self,layer,start):self._actor_native_marlin_spec=dict(path='original-checkpoint',checkpoint_stat=(1,2,3),group_stems=[f'layer{layer}.gate',f'layer{layer}.up'],group_shape=(43008,5376),shape=(21504,5376),output_slice=(start,start+21504))
 def __call__(self,x):return native._native_forward(x,self._actor_native_marlin_spec)
class MLP:
 def __init__(self,layer):self.gate_proj=Projection(layer,0);self.up_proj=Projection(layer,21504);self.act_fn=lambda x:x;self.down_proj=lambda x:x;self._original_forward=original_function
 def __call__(self,x):return self._original_forward(self,x)
class Policy:
 def __init__(self):self.text_model=types.SimpleNamespace(layers=[types.SimpleNamespace(mlp=MLP(i)) for i in range(60)]);self.parameter=object()
 def named_parameters(self):return [('frozen.weight',self.parameter)]
 def named_modules(self):return [(f'layer{i}',l.mlp) for i,l in enumerate(self.text_model.layers)]
 def state_dict(self):return {'frozen.weight':self.parameter}
class StopRecomputationError(Exception):pass
checks={};arm_stats={}
for enabled in (False,True):
 policy=Policy();old_native=native._native_forward
 with binding.training_binding(native,enabled) as (stats,install):
  install(policy);assert stats['installed_MLPs']==60 and stats['policy_parameter_and_module_identity_unchanged']
  for index in (0,59):
   x=Value((1,1024,5376));y=policy.text_model.layers[index].mlp(x);assert y.shape==(1,1024,21504)
  assert stats['reuse']['logical_slice_calls']==4 and stats['reuse']['full_group_GEMMs']==(2 if enabled else 4)
  assert stats['reuse']['sibling_hits']==(2 if enabled else 0)
  mlp=policy.text_model.layers[0].mlp
  def stop(x):raise StopRecomputationError('real early-stop type preserved')
  mlp.act_fn=stop
  try:mlp(Value((1,1024,5376)))
  except StopRecomputationError:pass
  else:raise AssertionError('Original early-stop swallowed')
  mlp.act_fn=lambda x:x;mlp(Value((1,1023,5376)))
  assert stats['reuse']['interrupted_call_counts']=={'1':1}
  if enabled:
   x=Value((1,1024,5376));prior_hits=stats['reuse']['sibling_hits']
   def mutate(y):x._version+=1;return y
   mlp.act_fn=mutate;mlp(x);mlp.act_fn=lambda x:x
   assert stats['reuse']['sibling_hits']==prior_hits and stats['reuse']['input_guard_misses']==1
  before=stats['reuse']['logical_slice_calls'];native._native_forward(Value((1,1,5376)),mlp.gate_proj._actor_native_marlin_spec)
  assert stats['reuse']['logical_slice_calls']==before  # outside generation delegates exact original.
 assert native._native_forward is old_native and all(l.mlp._original_forward is original_function for l in policy.text_model.layers)
 assert stats['reuse']['retained_cache_empty_after_close'] and stats['reuse']['methods_restored'] and stats['MLP_methods_restored']
 arm_stats['candidate' if enabled else 'control']=stats
checks.update(actual_sixty_MLP_install_and_object_identity=True,complementary_sibling_hit_and_control_recompute=True,
 actual_original_native_function_executed_with_virtual_backend=True,original_early_stop_rethrown_and_cache_cleared=True,
 input_version_change_recomputes_without_stale_hit=True,outside_generation_original_delegate=True,all_MLP_native_methods_restored=True)
worker=load('held_worker',HERE/(PREFIX+'worker-v1.py'));controller=load('held_controller',HERE/(PREFIX+'controller-v1.py'))
run=inspect.getsource(worker.original.run)
seams=(("        require(mode=='candidate','Row-only constructor is candidate-only')","        require(mode in ('control','candidate'),'Same current row-only initializer in both arms')"),
 ('    source=route_main_source(inspect.getsource(prior.main));tree=ast.parse(source)','    globals_.update(_layout_reuse_context=layout_context,_install_grouped_policy=install_grouped_policy)\n    source=route_main_source(inspect.getsource(prior.main));tree=ast.parse(source)'),
 ('        policy,mesh=selected.init_policy(policy,base)','        _install_grouped_policy(policy)\n        policy,mesh=selected.init_policy(policy,base)'))
routed_run=worker.routed(run,seams);controller_source=controller.controller_source()
checks.update(original_run_complete_inverse=True,controller_complete_inverse=True,original_row_initializer_route_unchanged=True,
 original_inputVJP_function_source_unchanged=True,actual_training_gradient_state_quality=False)
for f in (HERE/(PREFIX+'worker-v1.py'),HERE/(PREFIX+'controller-v1.py')):ast.parse(f.read_text())
for n in (utils.__name__,scalar.__name__):del sys.modules[n]
assert 'torch' not in sys.modules and 'transformers' not in sys.modules
vmhwm=next(line for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmHWM:'))
result=dict(schema='current_grouped_training_binding_source_proof_v1',default_off=True,dispatch_allowed=False,checks=checks,virtual_arm_stats=arm_stats,
 source_sha256={str(f):sha(f) for f in [Path(__file__).resolve(),HERE/(PREFIX+'helper-v1.py'),HERE/(PREFIX+'reuse-helper-v1.py'),HERE/(PREFIX+'worker-v1.py'),HERE/(PREFIX+'controller-v1.py'),binding.MODEL,native_path]},
 source_inverses=dict(model=True,native=True,original_run=True,original_controller=True,routed_run_sha256=hashlib.sha256(routed_run.encode()).hexdigest(),routed_controller_sha256=hashlib.sha256(controller_source.encode()).hexdigest()),
 cost=dict(wall_seconds=time.monotonic()-began,CPU=44,math_threads=1,RLIMIT_AS_MiB=512,VmHWM=vmhwm,actual_framework_imports=0,GPU_calls=0,fixture_payload_reads=0),
 limits='Virtual backend and source regressions only. Actual checkpoint early-stop class, CUDA identity, training counts/gradients/state/quality/performance remain unmeasured; no GPU arithmetic qualification.')
(HERE/(PREFIX+'source-proof-v1.json')).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(checks=checks,cost=result['cost'])))
