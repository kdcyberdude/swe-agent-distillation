"""Source-only original ACTING M1 plan. No runtime/model/framework integration."""
import ast, hashlib, json, os, resource, signal, sys, time
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path('/home/kd/Desktop/proj/gemma_swe')
H=ROOT/'benchmarks/training_perf/research'
P='grpo31-original-M1-calibration-prep-resume-20261011-'
EXPECTED={
 'grpo_workstation_lab/adapters/vllm30_v2_capture_staged_v5/vllm/v1/worker/gpu/model_runner.py':'84d58f2755efd8d81a76a3b60482541661a6facb75ce73e278173136e05b41dc',
 'grpo_workstation_lab/adapters/vllm30_v2_resident_hook_v5.py':'f598b761290543a55625e6b0cd176fc44ad9d1d73c1a15bb6b63265ed1e9d888',
 'grpo_workstation_lab/orchestration/single5090_native_policy_actor_parent_v1.py':'38e2bbad84bfd26d48f53169ac58b6c3e32f3f2247b2d8b51eb04b1f1fcabf80',
 'benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/models/gemma4.py':'16ac0a67dcf5dd695a59edb177f20e1e69d9c3ec45c5883744470c7c06c516a3',
 'benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/kernels/linear/mixed_precision/marlin.py':'fef6ff0c4a945809bdc09c2bf684c0dceb7080d40f309fbc0535a94b992dc700',
 'benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/quantization/utils/marlin_utils.py':'c51456a32fd1455e10a4b7bb83cdaae535a466720d4517230a54c2659ecb8636',
 'benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_wNa16.py':'2a96b958000f6340756f9003d9fa5a7f743c71b76558f7e153dcbad4ab077240',
 'grpo_workstation_lab/adapters/fresh_grounded_K6_capture_runner_v1.py':'2c768996f01d89b348b9970f898e6c2407b5c26fbb35a91d9e1e6cc408486e74',
 'benchmarks/training_perf/research/grpo31-resident-decode-calibration-resume-20261011-startup-route-v1.py':'4653314bdb09af1062f6c70b964ffca5b37e9b8cefc857d3bd63a686cd36d77a',
 'benchmarks/training_perf/research/grpo31-resident-decode-calibration-resume-20261011-startup-preparation-v1.json':'c04d13d59c557d7a07782ba7402eafde5dbd3a043279456eaf5fc6f2e70cc1a0',
 'benchmarks/training_perf/research/grpo31-resident-decode-calibration-resume-20261011-geometry-fixture-review-v1.json':'83fa1ec0534757efaa9db7eb87347ecf0186ab3464904c24985bee1f4be6c1cd',
 'benchmarks/training_perf/research/grpo31-inference-megakernel-resume-20261011-phase-candidate-v1.py':'1be1f6e03a7b35bfda7ea4bd0057bb37bf71a9502455cdd6e0fab2a0a46ee950',
 'benchmarks/training_perf/research/grpo31-inference-megakernel-resume-20261011-phase-preparation-v1.json':'9cc73504e178e9d85cb21d6b67492a80f76c368706cebd6dd4be08a36022c4f1',
 'benchmarks/training_perf/research/grpo31_v5_native_trace_runtime_admission_selection_resume_20261009_v1.py':'10cc231518bdebebde191b33b3c95923fcd52da485282892e9fbade3a07b3827',
 'benchmarks/training_perf/research/grpo31_v5_native_trace_controller_resume_20261009_v2.py':'05d9bfa7549c2a4a1e959065f166db8cc1c52de4e2eda422772b1144ea46c867',
 'benchmarks/training_perf/research/grpo31-private-actor-megakernel-startup-resume-20261011-assembly-v1.py':'3d84f18e09a4f18caa42690e17a20e82e9383fe65782ebed9c2343a3ae85f513',
 'benchmarks/training_perf/research/grpo31-current-boot-startup-authority-resume-20261011-helper-v2.py':'5adaf9cb2ea648cbd522aa3adda847f95f354acd5527775d4fc97c9139eb6573',
 'benchmarks/training_perf/research/grpo31-private-startup-parent-resume-20261011-parent-v1.py':'e3376105e889515fc91da94d9d8a65cea434eded9d33289ac961ea94f23d9c4e',
 'benchmarks/training_perf/research/grpo31-root-bounded-startup-resume-20261011-queue-wrapper-v1.py':'8c22395821dda80399e936f505f245974b7784ee27a23c8e8cb0f20bac383472',
 'benchmarks/training_perf/research/grpo31-root-bounded-startup-resume-20261011-assemble-v2.py':'5b9cd1e988eb858346343435ac97c60695eaaba7de9bb79f94506edba4441538',
}
def function(source,name,cls=None):
 tree=ast.parse(source)
 if cls:tree=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==cls)
 return next(n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==name)
def main():
 assert os.sched_getaffinity(0)=={44} and os.environ['CUDA_VISIBLE_DEVICES']==''
 assert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
 resource.setrlimit(resource.RLIMIT_AS,(2**30,)*2);signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('120s')));signal.alarm(120)
 begin=time.monotonic();sources={};pins=[];read_bytes=0
 for name,digest in EXPECTED.items():
  path=ROOT/name;size=path.stat().st_size;assert 0<size<=2**24
  raw=path.read_bytes();read_bytes+=len(raw);assert read_bytes<=32*2**20 and hashlib.sha256(raw).hexdigest()==digest
  sources[name]=raw.decode();pins.append(dict(path=str(path),bytes=len(raw),sha256=digest))
 runner=sources[next(k for k in sources if k.endswith('/model_runner.py'))]
 execute=function(runner,'execute_model','GPUModelRunner')
 assert any(isinstance(n,ast.If) and ast.unparse(n.test)=='not dummy_run' for n in ast.walk(execute))
 full=next(n for n in ast.walk(execute) if isinstance(n,ast.If) and ast.unparse(n.test)=='batch_desc.cg_mode == CUDAGraphMode.FULL' and any(isinstance(c,ast.Call) and ast.unparse(c.func)=='self.cudagraph_manager.run_fullgraph' for c in ast.walk(n)))
 assert not any(isinstance(c,ast.Call) and ast.unparse(c.func)=='self.model' for s in full.body for c in ast.walk(s))
 mlp=function(sources[next(k for k in sources if k.endswith('/gemma4.py'))],'forward','Gemma4MLP')
 assert [ast.unparse(n) for n in mlp.body]==['gate_up, _ = self.gate_up_proj(x)','x = self.act_fn(gate_up)','x, _ = self.down_proj(x)','return x']
 abi=sources[next(k for k in sources if k.endswith('/marlin_utils.py'))];native=function(abi,'apply_gptq_marlin_linear')
 call=next(n for n in ast.walk(native) if isinstance(n,ast.Call) and ast.unparse(n.func)=='ops.marlin_gemm')
 args={k.arg:ast.unparse(k.value) for k in call.keywords}
 assert args['size_m']=='reshaped_x.shape[0]' and args['use_atomic_add']=='use_atomic_add' and args['use_fp32_reduce']=='use_fp32_reduce'
 assert 'USE_FP32_REDUCE_DEFAULT = True' in abi
 atomic=function(abi,'should_use_atomic_add_reduce');assert ast.unparse(atomic.body[0].test)=='n >= 2048 or k < 2048 or device.type != \'cuda\''
 assert ast.unparse(atomic.body[0].body[0])=='return False'
 phase=json.loads(sources[next(k for k in sources if k.endswith('phase-preparation-v1.json'))])
 assert phase['default_off'] and not phase['dispatch_ready'] and '--cuda-graph-trace=graph:host-only' in phase['installed_CLI']['critical_argv']
 assert phase['limits']['max_collection_seconds']==30 and phase['limits']['aggregate_trace_temporary_export_bytes']==256*2**20
 fixture_bytes=2*(5376+43008+21504+5376);assert fixture_bytes==150528 and fixture_bytes<2**20
 plan=dict(schema='grpo31_original_ACTING_M1_calibration_held_plan_v1',created_utc=datetime.now(timezone.utc).isoformat(),
  default_off=True,source_preparation_passed=True,dispatch_ready=False,root_authorized_once=False,executable_runtime_integration_prepared=False,
  decision='Observe the original native ACTING prefill/decode and obtain its first actual M1 gate-up/activation/down represented fixture before designing a serving kernel candidate.',
  sources=pins,source_closure_scope='Pinned source/preparation dependencies only; future actor manifest requires complete imported original closure and fresh root lifecycle/resource authority.',
  earliest_seams=dict(identity='startup-route after original after_model_load: prepared resident weights, scales, workspace and mapped library identity only',
   request='resident.before_request plus existing phase-selection original HTTP/body/rendered IDs/native registration; exclude internal warmup',
   scheduled_input='GPUModelRunner.execute_model after real prepare_inputs, dummy_run=False: native request IDs, actual scheduled counts, input_batch, batch_desc and graph mode',
   represented_operand='MarlinLinearKernel.apply_weights(layer,x) before native ABI; native flattened/padded size_m must equal1 for BOTH selected projections',
   native_results='Selected layer5 original Gemma4MLP gate_up return, configured activation multiply return, down return; return original values unchanged'),
  eligibility=dict(layer=5,policy='base',loaded_adapter_ids=[],TP=1,PP=1,max_model_len=32768,max_num_seqs=1,max_num_batched_tokens=1024,
   actual_native_M=1,not_inferred_from_scheduled_tokens=True,internal_warmup_eligible=False,dummy_or_graph_capture_inputs_eligible=False,
   graph_padding_M_greater_than1='Retain actual shape as non-M1; do not slice, force eager or change scheduler to manufacture M1'),
  primitive=dict(weight_format='symmetric W4 group32, original prepared INT32 q/BF16 scales',activation='BF16; original gelu_pytorch_tanh multiply',
   input_quantization='Original c.act_type preserved; expected BF16 path without INT8/FP8 recast',FP32_reduce=True,atomic_add=False,
   gate_up=dict(N=43008,K=5376),down=dict(N=5376,K=21504),same_resident_q_scale_workspace=True,
   graph_eager_and_instrumented_graph_scopes_separate=True),
  represented_capture=dict(max_complete_pairs=1,max_payload_bytes=2**20,logical_BF16_payload_bytes=fixture_bytes,
   tensors=[dict(name='actual_gate_up_input',shape=[1,5376],bytes=10752),dict(name='original_gate_up_output',shape=[1,43008],bytes=86016),
    dict(name='actual_down_input_after_original_activation',shape=[1,21504],bytes=43008),dict(name='original_down_output',shape=[1,5376],bytes=10752)],
   no_weights_scales_or_workspace_copy=True,immutable_clone_isolation_required=True,
   metadata='Original body/phase/rendered-ID digest, native request/step ordinal, PID/start/boot/invocation/cgroup/UUID, layer, graph descriptor/padding, shape/dtype/stride/device, prepared object and workspace lifetime, native source/library refs, raw fixture digests',
   output_identity='Native original result on those exact represented operands, retained before any scratch/calibration call; not a learner reference or higher-precision qualification'),
  graph_capture_dependency='FULL replay bypasses Python MLP/apply hooks. No existing reviewed source captures intermediate replay operands. A new private graph-compatible fixed-buffer capture, joined to actual replay and proved to leave original outputs/graph choice intact, is required. PIECEWISE capture-time fixtures likewise do not prove later actual replay inputs.',
  calibration=dict(root_held=True,after_request_completed_and_scheduler_quiescent=True,warm_calls_per_operation=5,timed_calls_per_operation=20,
   operations=['native gate_up','original activation multiply','native down','original sequential gate_up+activation+down'],
   reference='Unchanged native calls on retained represented operands and resident q/scales/workspace; predeclare repeatability tolerance and inspect finite/error distributions before GPU execution. Exact differences are diagnostic.',
   timing='CUDA event and synchronized wall separately; compilation/allocation/fixture clone+D2H/hash/checks/model load/H2D/repacking/workspace construction outside isolated primitive timing. Capture/profiled actor timing is diagnostic; copies/instrumentation are explicit overhead.',
   no_concurrent_use_of_shared_workspace=True,proposed_CPU_threads=2,proposed_RSS_GiB=8,proposed_incremental_GPU_MiB=1024,
   proposed_max_seconds=120,max_metadata_bytes=2**20,proposal_only=True),
  phase_profile=dict(reuse_preparation=next(r for r in pins if r['path'].endswith('phase-preparation-v1.json')),
   attach_only_next_independently_required_original_ACTING_request=True,max_seconds=30,max_committed_actions=64,max_trace_temp_export_bytes=256*2**20,
   graph_level_host_only=True,individual_in_graph_kernel_exposure=False,no_competing_CUPTI=True,hard_quota_not_earned=True,
   attribution='Actual CUDA device activity union and source/request/correlation joins; CPU annotation duration is not device duration. Graph replay/launch and in-graph coverage remain separately reported. No invented DRAM/PCIe rates or MFU.'),
  preservation=['Original q/K6 episodes, seeds/reset, rendered IDs/body/temp1/top_p1/RNG/native sampler and output2048 cap',
   'Original model/quantization/base or separately admitted LoRA version; this first BASE witness has no loaded adapter',
   'Original no-async scheduling, maxseq1, prefix/KV/block caps, graph mode and native arithmetic',
   'Original validation/action payload order, idempotency, one fsync before ACK, rewards, surrogate/clip/Adam/checkpoint and complete-cycle objective',
   'No additional request solely to manufacture M1 or a chart; no use of diagnostic_actor.request actor128-token shortcut'],
  missing_dependencies=[
   'Fresh actual startup/owner/native object and mapped-library witness; HTTP readiness remains a separate actual gate',
   'Reviewed owned lifecycle which retains the real actor for an independently required original ACTING request; current startup parent stops at identity-only witness',
   'Fresh original episode/phase/body/rendered-ID/native request permit and complete private compiler/import source map',
   'Reviewed eager and graph-compatible operand capture with fixed buffer, actual replay identity and unmodified original outputs; no existing direct executable integration',
   'Root live allocation/resource/time/lease/port/admission and terminal cleanup; phase/primitive bounds do not extend the current300-second startup permit',
   'Actual hard256MiB trace/temp/export quota and collection-only failure survival if the phase profiler is enabled',
   'After real capture: native fixture finite/repeatability gate and predeclared tolerance; separately admitted isolated primitive calls/actual graph calibration'],
  qualification=dict(M1_observed=False,represented_fixture_captured=False,native_reference_earned=False,graph_coverage_earned=False,
   startup_fit=False,numerical=False,pilot_quality=False,broader_quality=False,whole_GRPO_cycle=False,performance_gain=False),
  source_checks=dict(exact_source_pins=True,original_three_stage_MLP_order=True,real_batch_and_FULL_replay_branch=True,
   native_M_from_actual_reshaped_x=True,FP32_default_and_no_atomic_for_these_N=True,prior_profile_limits_preserved=True),
  resource=dict(CPU=44,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_bytes=2**30,wall_limit_seconds=120,
   source_read_cap_bytes=32*2**20,single_read_cap_bytes=2**24,actual_source_metadata_read_bytes=read_bytes,
   wall_seconds=time.monotonic()-begin,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
  actual_actions=dict(GPU=0,framework_imports=0,services=0,queue=0,model_header_library_tensor_trace_archive_payload_bytes=0))
 assert not any(n in sys.modules for n in ('torch','vllm','numpy','triton','transformers'))
 path=H/(P+'plan-v1.json')
 with path.open('x') as f:json.dump(plan,f,indent=2);f.write('\n')
 raw=path.read_bytes();proof=dict(schema='grpo31_original_M1_source_plan_proof_v1',passed=True,source_only=True,
  plan=dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()),gates=plan['source_checks'],resource=plan['resource'],actual_actions=plan['actual_actions'])
 with (H/(P+'source-proof-v1.json')).open('x') as f:json.dump(proof,f,indent=2);f.write('\n')
 print(json.dumps(proof));signal.alarm(0)
if __name__=='__main__':main()
