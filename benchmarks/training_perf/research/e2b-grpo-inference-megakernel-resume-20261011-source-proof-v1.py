"""Bounded source/metadata audit and descriptor-only launch contract proof."""
import ast,hashlib,importlib.util,json,math,os,resource,sys,time
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
from types import ModuleType,SimpleNamespace
ROOT=Path('/home/kd/Desktop/proj/gemma_swe');H=ROOT/'benchmarks/training_perf/research';P='e2b-grpo-inference-megakernel-resume-20261011-'
V=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm'
REPORTS=['e2b-small-grpo-current-tenfold-roadmap-resume-20261009-v1.json','e2b-small-grpo-current-learner-capacity-source-rank-resume-20261009-v1.json','e2b-grpo-reboot-committed-readout-resume-20261008-result-v1.json','e2b-grpo-eight-step-readout-resume-20261008-result-v1.json','e2b-decode-graph-cycle-readout-resume-20261008-result-v1.json','e2b-observer-actor-screen-readout-resume-20261008-result-v3.json','e2b-decode-profile-exploratory-readout-resume-20261008-result-v1.json','e2b-decode-graph-actor-readout-resume-20261008-result-v2.json','e2b_TRAIN29_prompt_tail_combined_reader_result_resume_20261009_v2.json','e2b_TRAIN29_attempt0_independent_readout_result_resume_20261009_v1.json']
SOURCES=['lora/ops/triton_ops/lora_expand_op.py','lora/ops/triton_ops/kernel_utils.py','lora/ops/triton_ops/utils.py','lora/ops/triton_ops/lora_shrink_op.py','lora/ops/triton_ops/lora_kernel_metadata.py','lora/ops/triton_ops/__init__.py','lora/punica_wrapper/punica_gpu.py']
OWN=[H/(P+n) for n in ('candidate-v1.py','operation-worker-v1.py','source-proof-v1.py','source-proof-v1.json','evidence-map-v1.json','evidence-map-v1.md','preparation-v1.json')]
def main():
 began=time.monotonic();assert os.sched_getaffinity(0)=={43} and os.environ['CUDA_VISIBLE_DEVICES']==''
 assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
 resource.setrlimit(resource.RLIMIT_AS,(1<<30,)*2);resource.setrlimit(resource.RLIMIT_CPU,(119,119));reads={}
 allowed=set(OWN+[H/n for n in REPORTS]+[V/n for n in SOURCES]+[ROOT/'models/gemma-4-E2B-it/config.json',H/'e2b_actor_resident_witness_v1.py',H/'e2b_grpo_native_v5.py',H/'e2b_decode_profile_exploratory_readout_resume_20261008.py'])
 def audit(event,args):
  if event=='import':assert str(args[0]).split('.')[0] not in ('torch','triton','numpy','safetensors','transformers','pynvml','vllm')
  if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
  path=Path(os.fsdecode(args[0])).resolve();mode,flags=args[1:3];write=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
  if write:assert path in OWN;return
  if not path.is_relative_to(ROOT) or not path.exists():return
  assert path in allowed and path.stat().st_size<=2<<20,'No actual payload/trace/state/archive reads'
  reads[str(path)]=reads.get(str(path),0)+path.stat().st_size;assert sum(reads.values())<=32<<20
 sys.addaudithook(audit)
 pins={};texts={}
 for path in allowed-set(OWN[3:]):
  raw=path.read_bytes();pins[str(path)]=dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest());texts[str(path)]=raw.decode()
 reports={n:json.loads(texts[str(H/n)]) for n in REPORTS};profile=reports['e2b-decode-profile-exploratory-readout-resume-20261008-result-v1.json'];summary=profile['summary']
 assert profile['original64MiB_gate_pass'] is False and not profile['whole_cycle_qualified'] and summary['recorded_worker_execution_count']==16
 shape_rows=[r for r in summary['CPU_Input_Dims_groups'] if r['name']=='vllm::lora_expand'];assert sum(r['count'] for r in shape_rows)==3376
 largest=max(shape_rows,key=lambda r:r['Input_Dims'][2][-1]);assert largest['Input_Dims'][0]==[2,1,32] and largest['Input_Dims'][2]==[1,24576]
 expand=next(r for r in summary['kernel_groups'] if r['name']=='_lora_expand_kernel');shrink=next(r for r in summary['kernel_groups'] if r['name']=='_lora_shrink_kernel')
 current=reports['e2b_TRAIN29_prompt_tail_combined_reader_result_resume_20261009_v2.json'];assert current['actual_rewards']==[0.]*6 and current['original_zero_variance_skip_required'] and current['optimizer_updates'] is None
 complete=reports['e2b-grpo-reboot-committed-readout-resume-20261008-result-v1.json'];assert complete['optimizer_updates']==0 and not complete['whole_model_backward_observed'] and complete['complete_cycle_mechanics_supported']
 spec=importlib.util.spec_from_file_location('_private_e2b_launch_candidate',OWN[0]);candidate=importlib.util.module_from_spec(spec);spec.loader.exec_module(candidate)
 assert pins[str(candidate.EXPAND)]['sha256']==candidate.EXPAND_SHA
 # Execute installed config-selector AST with declared untuned metadata; no backend import.
 utils_tree=ast.parse(texts[str(V/SOURCES[2])]);node=next(n for n in utils_tree.body if isinstance(n,ast.FunctionDef) and n.name=='get_lora_op_configs');node.decorator_list=[]
 config_ns=dict(is_batch_invariant=False,load_lora_op_config=lambda *a:None,logger=SimpleNamespace(warning_once=lambda *a:None),next_power_of_2=lambda n:1<<(n-1).bit_length(),Any=object)
 exec(compile(ast.Module(body=[node],type_ignores=[]),'<installed_untuned_config_AST>','exec'),config_ns);native_getter=config_ns['get_lora_op_configs']
 kwargs=dict(max_loras=2,batch=1,hidden_size=1536,rank=32,num_slices=1,add_inputs=True)
 default=native_getter('expand',**kwargs);changed=candidate.specialize_config(native_getter,'expand',**kwargs);assert changed=={**default,'block_m':16}
 negatives=[]
 def rejects(name,call):
  try:call()
  except (ValueError,AssertionError):negatives.append(name);return
  raise AssertionError(name+' unexpectedly accepted')
 for k,v in [('batch',2),('rank',16),('max_loras',3),('num_slices',4),('hidden_size',262144),('add_inputs',False)]:rejects(k,lambda k=k,v=v:candidate.specialize_config(native_getter,'expand',**{**kwargs,k:v}))
 rejects('shrink_not_admitted',lambda:candidate.specialize_config(native_getter,'shrink',**kwargs));rejects('tuned_backend',lambda:candidate.specialize_config(lambda *a,**k:{**default,'block_n':64},'expand',**kwargs))
 module=ModuleType('_descriptor_installed_expand');module.__file__=str(candidate.EXPAND);module.get_lora_op_configs=native_getter
 module.torch=SimpleNamespace(Tensor=object,float16='FP16',bfloat16='BF16',float32='FP32',inference_mode=lambda:lambda f:f)
 module.envs=SimpleNamespace(VLLM_LORA_ENABLE_DUAL_STREAM=False);module.supports_pdl=lambda _:False
 module.triton=SimpleNamespace(cdiv=lambda a,b:(a+b-1)//b)
 class Tensor:
  def __init__(self,shape,dtype='BF16',value=None):self.shape=shape;self.dtype=dtype;self.device='descriptor';self.value=value
  def size(self,i):return self.shape[i]
  def stride(self,i):return math.prod(self.shape[i+1:])
  def is_contiguous(self):return True
  def numel(self):return math.prod(self.shape)
  def item(self):return self.value
 class Launch:
  def __init__(self):self.calls=[]
  def __getitem__(self,grid):
   def run(*a,**kw):self.calls.append((grid,a,kw))
   return run
 kernel=Launch();module._lora_expand_kernel=kernel
 module._get_lora_b_ptr=lambda weights,offset,device:(0,'same_native_ptr',32,32,1,weights[0].shape[-2],True,max(w.shape[-2] for w in weights))
 tree=ast.parse(texts[str(candidate.EXPAND)]);function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_lora_expand');function.decorator_list=[]
 exec(compile(ast.Module(body=[function],type_ignores=[]),str(candidate.EXPAND),'exec'),vars(module));fn=module._lora_expand
 def original(*a,**kw):return fn(*a,**kw)
 original.__wrapped__=fn;module._lora_expand=original
 assert candidate.make_expand(module) is original;modified=candidate.make_expand(module,enabled=True,capability=(12,0))
 assert modified.__code__ is fn.__code__ and modified.__defaults__==fn.__defaults__ and modified.__globals__['_lora_expand_kernel'] is kernel and modified.__globals__['_get_lora_b_ptr'] is module._get_lora_b_ptr
 assert module.get_lora_op_configs is native_getter and modified.__globals__ is not vars(module)
 rejects('wrong_architecture',lambda:candidate.make_expand(module,enabled=True,capability=(8,9)));rejects('non_boolean_optin',lambda:candidate.make_expand(module,enabled=1,capability=(12,0)))
 launch_records=[]
 for row in shape_rows:
  dims=row['Input_Dims'];widths=tuple(w[-2] for w in dims[1]);x=Tensor(tuple(dims[0]),'FP32');weights=[Tensor(tuple(w)) for w in dims[1]];out=Tensor(tuple(dims[2]));metadata=[Tensor((1,)),Tensor((1,)),Tensor((2,)),Tensor((3,)),Tensor((2,)),Tensor((1,),value=False),Tensor((1,),value=1)]
  original(x,weights,out,*metadata,offset_start=0,add_inputs=True);modified(x,weights,out,*metadata,offset_start=0,add_inputs=True)
  before,after=kernel.calls[-2:];assert before[0]==after[0] and before[2]==after[2]
  changed_positions=[i for i,(a,b) in enumerate(zip(before[1],after[1])) if a!=b];assert len(changed_positions)==1 and before[1][changed_positions[0]]==64 and after[1][changed_positions[0]]==16
  launch_records.append(dict(widths=list(widths),recorded_count=row['count'],grid=list(before[0]),changed_kernel_argument=changed_positions[0],block_m_before=64,block_m_after=16))
 # Physical CLI defaults off before any framework/model/GPU path.
 worker=texts[str(OWN[1])];saved=sys.argv;sys.argv=[str(OWN[1])]
 try:exec(compile(worker,str(OWN[1]),'exec'),{'__name__':'__main__','__file__':str(OWN[1])})
 finally:sys.argv=saved
 assert not any(n in sys.modules for n in ('torch','vllm','triton','numpy'))
 phases=[{k:r.get(k) for k in ('phase','wall_seconds','completed','timing_scope')} for r in complete['phase_board_energy']['exclusive_phases']]
 evidence=dict(schema='e2b_GRPO_inference_megakernel_evidence_map_v1',source_only=True,created_utc=datetime.now(timezone.utc).isoformat(),existing_reports={n:pins[str(H/n)] for n in REPORTS},current_contract=dict(protocol=current['common_initial_policy']['optimization_protocol'],arithmetic=current['common_initial_policy']['arithmetic_mode'],TRAIN29_rewards=current['actual_rewards'],K=6,seeds='731731..731736 unchanged',original_zero_variance_skip_required=True,genuine_learner_update_measured=False,complete_cycle_qualified=False,learner_8192_guard_unchanged=True,largest_observed_full_tokens=15988,graph_replay_and_prefix_cache_already_enabled=True),measured_scopes=dict(zero_variance_completed_mechanics=dict(parent_seconds=complete['parent_wall_seconds'],queue_seconds=complete['queue_wall_seconds'],optimizer_updates=0,whole_model_backward=False,exclusive_parent_phases=phases,scope='Completed unchanged zero-variance skip; learner_update_export phase includes loading/scoring/skip/export, not a genuine loss/backward/Adam update. Collector phases include model, HTTP, tools and real grader; do not relabel them inference.'),current_TRAIN29=dict(attempt0_collector_seconds=reports['e2b_TRAIN29_attempt0_independent_readout_result_resume_20261009_v1.json']['collector_wall_seconds'],attempt0_parent_seconds=86.17480283298937,suffix1_5_queue_seconds=current['queue_receipt']['wall_seconds'],scope='Separate actor epochs; never add these into one qualified complete cycle'),decode_profile=dict(report=pins[str(H/'e2b-decode-profile-exploratory-readout-resume-20261008-result-v1.json')],SM=[12,0],card=summary['trace_header']['deviceProperties'][0]['name'],vllm_version=summary['trace_header']['vllm_version'],executions=16,kernel_union_us=summary['kernel_interval_union_us'],expand_kernel=expand,shrink_kernel=shrink,largest_actual_expand_input_dims=largest['Input_Dims'],expand_shape_rows=shape_rows,scope='Exploratory metadata from failed original64MiB trace guard; 16 eager actor executions, incomplete full sampler/actor qualification. Durations are kernel-name sums; source-family overlap unions unavailable.'),observer_screen=reports['e2b-observer-actor-screen-readout-resume-20261008-result-v3.json']['arms']),stage_times=dict(prefill_seconds=None,decode_seconds=None,native_sampling_seconds=None,inter_GPU_communication_seconds=None,reward_and_tools_seconds=None,genuine_learner_loss_backward_optimizer_seconds=None,scope='No disjoint complete-cycle stage measurements retained. 1MiB D2H copy-name sum2386.474us and batched observer callback0.666681457951s are measured diagnostic components, not communication/sampling/fullcycle wall fractions.'),inference_over_70_percent=dict(verified=False,value=None,denominator='Genuine complete learner/reward/export/reload/restore cycle',reason='No genuine learner cycle or disjoint inference/tool/reward phase attribution; collector time is not pure inference'),strongest_next=dict(candidate='B1/rank32 SM120 native LoRA-expand block_m64->16 operation screen',measured_component_duration_us=expand['duration_us'],launches_avoided=0,padded_row_tile_ratio=4,occupancy='Smaller dot tile may reduce masked-row work/register pressure; fixed four warps, block_n/block_k/stages and grid remain. Actual registers/occupancy/latency unknown; no fourfold speed prediction.',megakernel_status='Hardware launch specialization precursor; no layer-spanning megakernel is implemented. Native GEMV plus LoRA shrink/expand fusion remains a later source-bound hypothesis after operation and request q/RNG screens.',largest_production_shape='Two [1,1,12288,32] BF16 weight slices; FP32 [2,1,32] shrink result; BF16 [1,24576] output.'),qualification=dict(operation_numerical=False,operation_performance=False,request_sampling=False,genuine_fullcycle=False,pilot=False,broader=False,training_quality=False),actual_trace_state_archive_model_payload_bytes=0,source_pins=pins)
 (H/(P+'evidence-map-v1.json')).write_text(json.dumps(evidence,indent=2,allow_nan=False)+'\n')
 (H/(P+'evidence-map-v1.md')).write_text('Small GRPO inference evidence and next bounded screen\n\nNo retained genuine learner update or quality-qualified complete cycle exists. TRAIN29 preserves K6/seeds and six genuine zero rewards, so its original zero-variance skip is mandatory. A prior complete mechanics run took368.6294s including startup/cleanup, with optimizer_updates0 and no whole-model backward. Its six collector callback intervals include model, HTTP, tools and grader; the12.7448s learner/export phase is a skip path. Separate TRAIN29 actor epochs are not one measured cycle. Prefill, decode, native sampling, communication, reward/tool and genuine learner wall shares are unknown; inference>70% is unverified.\n\nThe retained exploratory RTX5090 decode report covers16 eager executions after a failed64MiB guard: kernel union108.651491ms, LoRA expand name-sum22.738495ms/3376 launches, shrink7.830353ms. Native GEMV remains the largest listed kernel group30.494599ms. These scopes do not earn whole-cycle causality or controlled speed. Graph decode/prefix caching are already enabled.\n\nThe new default-off candidate reuses the installed expand function, kernel and helpers. Only block_m64→16 changes on SM120/B1/rank32/one-adapter; fixed grid means no launches are eliminated. Fourfold smaller padded row tile is a work/occupancy hypothesis, not a speed prediction. The largest observed expand has two12288-wide slices and a24576-wide output. Native BF16 input conversion, FP32 accumulate, BF16 product cast/add/store and sampler remain unchanged. A later native frozen GEMV/LoRA fused megakernel must first earn dependency/cast/adapter-version/lifetime and request q/RNG checks.\n\nFirst root-owned GPU decision: does this exact installed-kernel specialization pass represented-input/FP32-boundary reference checks and improve randomized paired warm operation timings on the retained shapes? Prepared synthetic operation operands establish only primitive behavior, not actual GRPO density/quality. Proposed GPU0 RTX5090 UUIDGPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4,3CPU/math1,4GiB process-tree RSS,1GiB reserved CUDA,180s/2MiB artifact. Root must independently review/admit, check leases and isolate allocation. No GPU job, service or queue was changed.\n')
 prepared_sources={p:pins[p]['sha256'] for p in pins if p.endswith('.py') and p not in (str(OWN[2]),str(H/'e2b_grpo_native_v5.py'),str(H/'e2b_actor_resident_witness_v1.py'),str(H/'e2b_decode_profile_exploratory_readout_resume_20261008.py'))}
 preparation=dict(schema='held_e2b_LoRA_expand_SM120_operation_preparation_v1',default_off=True,dispatch_allowed=False,root_admitted=False,source_sha256=prepared_sources,operation_worker=str(OWN[1]),candidate=str(OWN[0]),GPU_UUID='GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4',physical_GPU_proposal=0,card_proposal='RTX5090/SM120',cases=[[1536],[2048,256,256],[12288,12288]],input_dtypes=['torch.float32','torch.bfloat16'],rank=32,max_loras=1,metadata_slots=2,active_adapter_slot=0,add_inputs=True,offset_start=0,seed=731731,numerical_gates=dict(pointwise_atol=1/512,pointwise_rtol=1/128,finite=True,reference='FP32 product of the exact BF16-cast input/BF16 weights, retaining BF16 product and base-add boundaries; no new FP64',exact_native_candidate_bits='diagnostic, not sole correctness proof'),timing=dict(warm_per_arm=8,balanced_randomized_pairs=12,orders=['native/candidate','candidate/native'],timing='One original add invocation per CUDA event interval, reset outside events; retain every trial. No host/GPU sum or wholecycle gain.',energy='unmeasured; isolated short event duration cannot qualify energy'),budget=dict(CPU_threads=3,RAM_bytes=4<<30,GPU_reserved_bytes=1<<30,wall_seconds=180,artifact_bytes=2<<20),future_command=[str(ROOT/'benchmarks/.venv/bin/python'),str(OWN[1]),'--run','--plan','ROOT_OWNED_ABSOLUTE_ADMISSION','--output','ROOT_OWNED_NEW_OPERATION_JSON'],remaining_holds=['Independent source review and root exact plan/source/backend closure and process-tree resource enforcement','Fresh lease/owner/device identity; no GPU6 or competing same-card work','Operation GPU correctness/timing/fit','Actual current request q/normalizer/RNG/commit/terminal checks before actor integration','Genuine nonzero-variance learner/fullcycle, long context capacity and numerical/pilot/broader quality'],model_or_actual_fixture_payload_reads_required=False,represented_inputs='Deterministic synthetic primitive operands shaped from retained actual custom-op Input_Dims; no claim these are exported production arrays',quality_qualified=False,performance_qualified=False)
 (H/(P+'preparation-v1.json')).write_text(json.dumps(preparation,indent=2,allow_nan=False)+'\n')
 gates=dict(retained_metadata_scopes_and_no_genuine_learner_claim=True,actual_largest_production_expand_shape_bound=True,installed_config_AST_exact_one_launch_parameter_change=True,default_off_identity_no_backend_import=True,private_function_code_and_native_kernel_helper_identity_preserved=True,all_actual_shape_descriptor_launch_arguments_except_blockM_exact=True,unsupported_shape_architecture_tuned_or_nonboolean_optin_rejected=True,physical_defaultoff_before_framework_or_GPU=True,root_only_future_operation_no_sampler_or_cycle_promotion=True)
 result=dict(schema='e2b_GRPO_inference_launch_specialization_source_proof_v1',passed=True,source_only=True,blockers=[],gates=gates,negative_controls=negatives,source_pins=pins,launch_descriptors=launch_records,not_earned=['GPU compile/numerical/timing/fit','sampled request q/RNG','whole-cycle>70% attribution','genuine learner/fullcycle/quality','layer-spanning megakernel gain'],actual_trace_state_archive_model_payload_reads=0,framework_imports=0,GPU_calls=0,resources=dict(CPU=43,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_cap_bytes=1<<30,wall_cap_seconds=120,source_compact_metadata_bytes=sum(reads.values()),source_compact_metadata_cap=32<<20,wall_seconds=time.monotonic()-began,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
 (H/(P+'source-proof-v1.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
 for path in OWN:path.chmod(0o444)
 print(json.dumps(dict(passed=True,gates=len(gates),negatives=len(negatives),pins=[dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in OWN],resources=result['resources'])))
if __name__=='__main__':main()
