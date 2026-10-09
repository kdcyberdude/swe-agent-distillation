"""CPU-only bounded metadata/source preparation; never dispatches experiments."""
import ast
import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STEM = 'low-precision-fp8-fp4-resume-20261009-'
sys.path.insert(0, str(HERE))


def read(path):
    path = Path(path)
    assert path.stat().st_size <= 8 * 2**20
    return json.loads(path.read_text())


def sha(path):
    path = Path(path)
    assert path.stat().st_size <= 8 * 2**20
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pin(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def write(name, value):
    path = HERE / (STEM + name)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return path


def main():
    began = time.monotonic()
    assert os.sched_getaffinity(0) == {46} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    worker_path = HERE / (STEM + 'native-capture-v2.py')
    spec = importlib.util.spec_from_file_location('_lowprecision_native_capture', worker_path)
    worker = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = worker
    spec.loader.exec_module(worker)
    base_path = HERE / 'e2b-attention-bmm-alignment-resume-20261008-capture-allheads-preparation-v3.json'
    base = read(base_path)
    profile_paths = [HERE / f'e2b-sft-av-cache-profile-readout-resume-20261008-rank{rank}-result-v1.json'
                     for rank in (1, 4)]
    profiles = [read(path) for path in profile_paths]
    fixture_path = ROOT / 'benchmarks/results/training_perf/inputs/sft_e2b_8k_varying_v1.json'
    batch = read(fixture_path)['batches'][0]
    assert len(batch['examples'][1]['input_ids']) == 7437 and batch['global_target_tokens'] == 672
    native_rows = profiles[0]['all12_loss_full_gradient_rows_exact']
    local_loss = next(row['loss'] for row in native_rows if row['rank'] == 1 and row['repetition'] == 0)
    source = worker.fork_run_source()
    assert worker.inverse_run_source(source) == worker.original_run_source()
    compile(source, str(worker_path) + ':prepared-native-capture', 'exec')
    selected = read(base['selected_plan_reference']['path'])
    original_sft = Path(selected['sft_worker']).read_text()
    assert worker.envelope.inverse_sft(worker.envelope.fork_sft(original_sft)) == original_sft
    compile(worker_path.read_text(), str(worker_path), 'exec')
    mlp_path = ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py'
    mlp_source = mlp_path.read_text()
    mlp_node = next(node for node in ast.parse(mlp_source).body if isinstance(node, ast.ClassDef) and node.name == 'Gemma4TextMLP')
    mlp_forward = next(node for node in mlp_node.body if isinstance(node, ast.FunctionDef) and node.name == 'forward')
    mlp_forward_source = ast.get_source_segment(mlp_source, mlp_forward)
    assert 'self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))' in mlp_forward_source
    version_path = ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/torch/version.py'
    version = version_path.read_text()
    assert "__version__ = '2.13.0+cu130'" in version and "git_version = 'cf30153c4c131c8164ee7798e5022d810682e2cb'" in version
    cublas_path = ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/nvidia_cublas-13.1.1.3.dist-info/METADATA'
    assert 'Version: 13.1.1.3' in cublas_path.read_text()
    low_precision_api_path = ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/torch/_C/_VariableFunctions.pyi'
    api = low_precision_api_path.read_text()
    assert 'def _scaled_mm(' in api and 'use_fast_accum: _bool = False' in api
    te_paths = list((ROOT / 'benchmarks/.venv/lib/python3.12/site-packages').glob('*transformer*engine*dist-info/METADATA'))
    assert not te_paths
    source_pins = dict(base['source_sha256'])
    # Historical large fixture digests are retained, never read or rehashed here.
    verified_small, deferred_large = {}, {}
    for path, digest in source_pins.items():
        size = Path(path).stat().st_size
        if size <= 8 * 2**20:
            actual = sha(path)
            assert actual == digest, 'Inherited compact source changed: ' + path
            verified_small[path] = actual
        else:
            deferred_large[path] = dict(bytes=size, retained_sha256=digest,
                                        hash_revalidated=False, reason='No large I/O during exclusive comparison')
    for path in (worker_path, Path(__file__).resolve(), base_path, fixture_path, mlp_path, version_path,
                 cublas_path, low_precision_api_path, *profile_paths):
        source_pins[str(path)] = sha(path)
    budget_bytes = 2 * (2 * 7437 * 12288 + 2 * 7437 * 1536 + 1536 * 12288)
    assert budget_bytes < 2**30 - 2**20
    prep = copy.deepcopy(base)
    prep.update(schema='low_precision_native_wide_down_capture_preparation_v1',
        decision='Capture actual current BF16 layer15 wide frozen down GEMM X/W/Y/gY/gX on original rank1 batch0 local masked SFT backward. No synthetic operands, optimizer update, new FP64, new FP32 reference, FP8 kernel, quality or timing promotion.',
        worker=str(worker_path), worker_sha256=sha(worker_path), source_sha256=source_pins,
        expected_local_loss=local_loss, expected_payload_bytes=budget_bytes, archive_max_bytes=2**30,
        created_utc=datetime.now(timezone.utc).isoformat(),
        source_envelope=pin(worker.envelope.__file__),
        reversible_envelope_fork_sha256=hashlib.sha256(source.encode()).hexdigest(),
        capture_scope=dict(module='text_model.layers.15.mlp.down_proj', represented_inputs='Native BF16 X/W and incoming gY',
            arrays=['X','W','Y','gY','gX'], shapes=dict(X=[1,7437,12288],W=[1536,12288],Y=[1,7437,1536],gY=[1,7437,1536],gX=[1,7437,12288]),
            forward_hooks=2, tensor_gradient_hooks=2, original_native_weight_alias_required=True,
            original_module_forward_replacements=0, original_gradient_replacements=0,
            original_local_loss_multiplier_world=6, original_global_target_tokens=672,
            full_six_gradient_or_optimizer_claim=False),
        prospective_operation_policy=dict(original_strict_policy={key:value for key,value in base['prospective_operation_policy'].items() if key not in ('reference','timing')},
            original_strict_policy_unchanged=True, new_FP64_operations=0, new_FP32_reference_operations=0,
            reference='Native BF16 actual Y/gX control. No compatible higher-precision down-linear reference is evidenced; no numerical qualification claimed from BF16-to-FP8 comparison alone.',
            numerical_qualification=False, mathematical_objective_changed=False, approximation_policy_requires_prespec_review=True),
        prospective_reader=None, CPU_source_contract_proof=None,
        dispatch_dependency='Root source/resource/admission review and one GPU1/1CPU/16GiB/210s isolated capture slot after the exclusive six-GPU comparison. No automatic dispatch.',
        hold_reason='Root review, deferred large source-pin validation and actual lease admission required')
    for field in ('retained_operations', 'retained_incoming', 'incoming_QK_representation', 'source_gap_fixed_prospectively', 'geometry_provenance', 'prospective_reader', 'CPU_source_contract_proof', 'source_evidence'):
        prep.pop(field, None)
    prep['original_envelope_lineage_preparation'] = pin(base_path)
    prep['effective_contract'] = 'Only declared wide down GEMM passive hooks, one complete native local BF16 masked loss backward, pre-optimizer stop, no QK/AV capture or numerical reference.'
    prep['scope'].update(actual_fixture_rank=1, input_tokens=7437, optimizer_updates=0, numerical_qualification=False)
    prep['scope'].pop('represented_heads', None)
    admitted = copy.deepcopy(prep)
    admitted.update(default_off=False, dispatch_allowed=True, hold_reason=None,
                    root_source_admission=dict(path='/source-proof/root-review.json', sha256='0'*64))
    admitted['source_sha256']['/source-proof/root-review.json'] = '0'*64
    worker.envelope.plan_contract(prep, admitted)
    negative_passes = []
    for field, wrong in [('default_off',True),('dispatch_allowed',False),('hold_reason','held'),('expected_local_loss',local_loss+1),('expected_payload_bytes',budget_bytes+1)]:
        altered=copy.deepcopy(admitted);altered[field]=wrong
        try: worker.envelope.plan_contract(prep,altered)
        except ValueError: negative_passes.append(field)
        else: raise AssertionError('Protected root-admission field accepted: '+field)
    altered=copy.deepcopy(admitted);altered['source_sha256'].pop(str(worker_path))
    try: worker.envelope.plan_contract(prep,altered)
    except ValueError: negative_passes.append('worker_source_pin')
    else: raise AssertionError('Missing pinned worker accepted')
    inert=subprocess.run([sys.executable,str(worker_path)],capture_output=True,text=True,timeout=15)
    assert inert.returncode==0 and not inert.stderr and json.loads(inert.stdout)==dict(status='DEFAULT_OFF',framework_imports=0,GPU_calls=0,new_FP64_operations=0)
    assert all(name not in sys.modules for name in ('torch','numpy','triton','transformer_engine'))
    prep_path=write('capture-preparation-v2.json',prep)
    manifest=dict(label='low_precision_native_wide_down_capture_resume_20261009_gpu1_v2',kind='diagnostic',gpus=[1],
        cpu_threads=1,worker_threads=1,max_ram_gib=16,max_gpu_memory_mib={'1':30720},timeout_seconds=210,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(worker_path),'--run','--plan',str(HERE/(STEM+'capture-admitted-plan-v2.json')),'--output','{output}'],
        environment={},default_off=True,dispatch_allowed=False,hold_reason=prep['hold_reason'],
        decision=prep['decision'],source_sha256={**source_pins,str(prep_path):sha(prep_path)},
        diagnostic_timing=True,automatic_promotion=False,disk_output_quota_gib=2)
    sys.path.insert(0,str(HERE.parent));import gpu_queue
    gpu_queue.validate(manifest,verify_sources=False)
    mf_path=write('capture-manifest-preparation-v2.json',manifest)
    held_mp=read(HERE/'e2b-mlp-mul-capture-readout-resume-20261008-result-v1.json')
    operation=dict(status='HELD_CAPTURE_DEPENDENCY_NO_FP8_MEASUREMENT',
        selected_operation='Current E2B frozen wide down projection forward and input VJP',
        actual_shapes=dict(M=7437,K=12288,N=1536),
        fixture_dependency=dict(existing_narrow_fixture=pin(HERE/'e2b-mlp-mul-capture-readout-resume-20261008-result-v1.json'),
            existing_arrays=list(held_mp['fixture']['tensors']),missing_native_arrays=['W','Y','gY'],
            existing_narrow_shape=[1,7892,6144],incompatible_with_current_wide=True,
            compatible_higher_precision_linear_reference=False,synthetic_training_evidence=False),
        native_control=dict(forward='torch.nn.functional.linear(X,W)',input_VJP='gY.reshape(M,N) @ W',dtype='BF16',
            represented_X_W_gY_identical_across_arms=True,original_precision_flags_preserved=True),
        candidate=dict(format='per-tensor scaled FP8',forward_inputs=['X:E4M3FN','W:E4M3FN'],
            input_VJP_inputs=['gY:E5M2','W:E4M3FN'],outputs='BF16',API='torch._scaled_mm',
            use_fast_accum=False,quantization='Current scalar amax, FP32 scalar scale; BF16 represented operands remain immutable.',
            frozen_weight_layouts='Prequantize/cache both row- and column-major needed layouts; report one-time costs and byte footprint separately.',
            measured_complete_path=['dynamic amax/scale','cast/clamp','padding if required by actual backend','layout transformations','output allocation','GEMM','output slice'],
            shape_notes='Actual source checks K/N divisibility by16; M7437 is not assumed supported from stale comment. Probe actual retained geometry; unsupported runtime remains failure. Any proposed padding must be separately fixed in advance.',
            automatic_unsupported_kernel_or_dtype_fallback=False),
        screen_budget=dict(proposed_physical_GPUs=[1,4],dispatch='Sequential disjoint family screens only after root lease admission',
            each_gpu_seconds=120,each_queue_seconds=150,CPU_threads=1,host_RAM_GiB=4,added_VRAM_MiB=2048,
            warmup_calls=3,paired_ABBA_blocks=5,operations_per_arm_per_block=10,maximum_FWD_plus_input_VJP_pairs=206,
            early_stop='After first completed block, stop if allocation-inclusive candidate median exceeds native by15%.',
            file_output_max_MiB=128,frozen_sources_required=True),
        accuracy=dict(new_FP64_reference_operations=0,new_FP32_reference_operations=0,
            same_actual_BF16_native_forward_and_input_gradient_control=True,
            BF16_byte_equality='Diagnostic only for the arithmetic-changing FP8 candidate.',
            record=['finite/saturation/zero rates','relative L2 and coordinate error distributions','separate forward/input-VJP row outliers','original strict-policy outcomes if compatible retained reference exists'],
            original_1_5_BF16_ULP_plus_1e_6_RMS_and_0_0045_row_policy_unchanged=True,
            higher_precision_reference='Unknown for this linear; previous attention references are incompatible.',
            numerical_qualification_from_native_BF16_comparison=False,
            numerical_tolerances_relaxed_from_observed_failure=False,
            admission='Performance screen is provisional. Root must review a prospective approximation contract and full original pilot-quality evaluation before promotion.'),
        training_quality=dict(LoRA_dtypes_unchanged=True,norm_loss_and_optimizer_reductions_unchanged=True,
            original_masked_objective_and_global_token_normalizer_unchanged=True,
            reuse_original_quality_requirements=True,quality_gate='Existing comparable held-out NLL upper confidence allowance0.01; original workload-specific significance/bootstrap protocol preserved.',
            true_time_and_energy_to_equivalent_quality_required=True,
            whole_SFT_speedup_or_GRPO_complete_cycle_gain=False),
        limitations=['FP8 Tensor Core support is kernel availability, not observed tokens/s or an end-to-end speedup.',
                     'Lower GEMM precision does not remove CPU admission, PCIe riser/root-complex transfer or exposed collective waits.',
                     '4-bit QAT weight storage is not native FP4 arithmetic.',
                     'Measured components do not justify whole-job speed or hardware-limit claims.'])
    prespec_path=write('operation-prespec-v2.json',operation)
    groups=[]
    for p,d in zip(profile_paths,profiles):
        current=[row for row in d['profile']['groups'] if row['module_class']=='Gemma4TextMLP' and row['host_operator']=='aten::mm']
        groups.append(dict(rank=d['rank'],physical_GPU=d['physical_GPU'],evidence=pin(p),
            measured_MLP_mm_CUDA_duration_us=sum(row['CUDA_duration_us'] for row in current),
            scope='Sum of causal grouped kernel duration across native MLP forward/replay/backward; overlap and critical-path exposure not removed.',
            selected_layer15=[row for row in current if row['module_name'].endswith('.15.mlp')]))
    matrix='https://nvidia.github.io/TransformerEngine/support_matrix.html'
    commit='cf30153c4c131c8164ee7798e5022d810682e2cb'
    report=dict(status='LOW_PRECISION_SOURCE_RESEARCH_AND_HELD_NATIVE_CAPTURE_PREPARED',created_utc=datetime.now(timezone.utc).isoformat(),
        precision_steering='No new FP64 computations; optimize production BF16 then compatible FP8; hold FP4 pending native-compatible kernels and quality evidence.',
        hardware=dict(SM120=dict(physical_GPUs=[0,1,5],cards='RTX5090',BF16=True,per_tensor_FP8=True,NVFP4='Partial TE training: RHT and stochastic rounding disabled',MXFP8_TE=False),
            SM89=dict(physical_GPUs=[2,3,4],cards='RTX4090',BF16=True,per_tensor_FP8=True,NVFP4=False,MXFP8_TE=False),
            support_source=matrix,scope='Current upstream TE2.21.0.dev0 matrix; capability support is not proof of installed kernel availability/performance.',
            native_FP4_for_SM89=False,BFP4_NVFP4_int4_weight_formats_interchangeable=False),
        installed=dict(torch_version='2.13.0+cu130',Torch_git=commit,CUDA_build='13.0',cuBLAS_package='13.1.1.3',Transformer_Engine_installed=False,
            evidence=[pin(version_path),pin(cublas_path),pin(low_precision_api_path)],
            note='No framework or CUDA import performed; wheel metadata does not prove the actual loaded cuBLAS runtime path.'),
        primary_sources=[dict(url=matrix,claims='Per-tensor FP8 on8.9/12.0; Ada cuBLASLt>=12.1.3; no Ada NVFP4; partial workstation NVFP4.'),
            dict(url=f'https://raw.githubusercontent.com/pytorch/pytorch/{commit}/aten/src/ATen/native/native_functions.yaml',claims='Installed-version private _scaled_mm schema.'),
            dict(url=f'https://raw.githubusercontent.com/pytorch/pytorch/{commit}/aten/src/ATen/native/cuda/ScaledBlas.cpp',claims='CUDA SM89+ gate; singleton FP32 per-tensor scales; inverse scales; K/N divisibility16 checks; E5M2xE5M2 forbidden; runtime layout/shape handling.'),
            dict(url=f'https://raw.githubusercontent.com/pytorch/pytorch/{commit}/tools/autograd/derivatives.yaml',claims='No _scaled_mm derivative declaration evidenced; explicit input VJP needed for screened frozen linear.')],
        measured_bottleneck_evidence=groups,capture_preparation=pin(prep_path),capture_manifest=pin(mf_path),operation_prespec=pin(prespec_path),
        missing_actual_inputs='Current wide down X/W/Y/gY/gX jointly captured at one original local loss; existing narrow MulBackward fixtures omit native weight/output incoming.',
        framework_imports=0,GPU_calls=0,new_FP64_operations=0,new_FP32_reference_operations=0,training_runs=0,large_payload_reads=0,queue_mutations=0,
        no_new_precision_candidate_result=True,automatic_promotion=False)
    report_path=write('hardware-and-operation-report-v2.json',report)
    hwm=max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)*1024
    assert hwm<=768*2**20 and time.monotonic()-began<=120
    proof=dict(status='HELD_CAPTURE_SOURCE_AND_ADMISSION_PASS_GPU_PENDING',created_utc=datetime.now(timezone.utc).isoformat(),
        source_only=True,worker=pin(worker_path),preparation=pin(prep_path),manifest=pin(mf_path),report=pin(report_path),operation_prespec=pin(prespec_path),
        envelope_fork_sha256=hashlib.sha256(source.encode()).hexdigest(),envelope_fork_inverse_exact=True,SFT_fork_inverse_exact=True,
        actual_model_MLP_source=pin(mlp_path),native_product_sole_down_consumer_source=mlp_forward_source,
        actual_native_hooks_GPU_tested=False,original_grad_fn_alias_guards_GPU_pending=True,
        default_off_CLI_pass=True,negative_admission_guards=negative_passes,queue_validate_verify_sources_false_pass=True,
        inherited_small_source_hashes_verified=verified_small,inherited_large_source_hash_validation_deferred=deferred_large,
        no_large_data_reads=True,CPU_affinity=[46],CUDA_VISIBLE_DEVICES='',math_threads=1,
        peak_RSS_bytes=hwm,wall_seconds=time.monotonic()-began,framework_imports=0,GPU_calls=0,new_FP64_operations=0,new_FP32_reference_operations=0,
        GPU_capture_completed=False,FP8_qualification=False,training_quality_qualification=False)
    proof_path=write('source-proof-v2.json',proof)
    print(json.dumps(dict(status=proof['status'],worker=pin(worker_path),preparation=pin(prep_path),manifest=pin(mf_path),proof=pin(proof_path),report=pin(report_path),prespec=pin(prespec_path),expected_payload_bytes=budget_bytes,peak_RSS_bytes=hwm,wall_seconds=time.monotonic()-began)))


if __name__=='__main__':
    main()
