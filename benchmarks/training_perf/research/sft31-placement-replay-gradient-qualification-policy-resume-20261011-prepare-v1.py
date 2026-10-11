"""Source/JSON preparation only; no array read or runtime admission."""
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import time

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
HERE = ROOT/'benchmarks/training_perf/research'
PREFIX = 'sft31-placement-replay-gradient-qualification-policy-resume-20261011-'
PAIR = 'sft31-placement-replay-numerical-pair-readout-prep-resume-20261011-'
DIAGNOSTIC = HERE/'sft31-placement-replay-gradient-array-root-resume-20261011-readout-v1.json'
DIAGNOSTIC_SHA = 'b18a0dbd4ed5b118fc863e3e433f096248163d0512b5ad03cf3a7a25ed4f5a1e'

def require(value, message):
    if not value:
        raise ValueError(message)

def main():
    require(os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')=='', 'CPU44/empty CUDA')
    require(all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')), 'Math1')
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30))
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('120s source cap')))
    signal.alarm(120)
    started=time.monotonic();total=0;pins=[]
    def read(path, digest=None):
        nonlocal total
        path=Path(path);before=path.stat()
        require(path.resolve()==path and not path.is_symlink() and before.st_size<=4*2**20 and total+before.st_size<=32*2**20,'Bounded allowed source/JSON before read')
        raw=path.read_bytes();after=path.stat()
        require((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns),'Stable source/metadata')
        sha=hashlib.sha256(raw).hexdigest();require(digest is None or digest==sha,'Pinned source/JSON')
        total+=len(raw);pins.append(dict(path=str(path),bytes=len(raw),sha256=sha))
        return json.loads(raw) if path.suffix=='.json' else raw.decode()
    prep=read(HERE/(PAIR+'preparation-v1.json'),'c9e29cb5bdb171d581118da9ea2ae316e7e12ab626fda8a0014784bdc8886c66')
    alignment=read(HERE/(PAIR+'actual-metadata-alignment-v1.json'),'1789f11af1787a2facb9a987374968e552d4b4ae64bdbad3a5a3fb9ed75fd6d4')
    layout=read(HERE/(PAIR+'actual-native-layout-witness-v1.json'),'bb00170eb512ae33a7e9b6c3584f718aeded96bbe99e766beb65c66371b82ff2')
    diagnostic=read(DIAGNOSTIC,DIAGNOSTIC_SHA)
    require(diagnostic['passed'] and diagnostic['finite_captured_local_gradients'] and diagnostic['physical_headers_verified'] and diagnostic['independent_payload_SHA'] and diagnostic['metadata_alignment']['sha256']==pins[1]['sha256'],'Root actual diagnostic joins admitted metadata')
    require(all(diagnostic[k] is False for k in ('numerical_qualified','pilot_quality_qualified','training_quality_qualified','performance_qualified')) and diagnostic['local_gradient_agreement_gate'] is None and diagnostic['reduction_agreement_gate'] is None,'No existing numerical promotion')
    source_specs=[
        ('grpo_workstation_lab/adapters/qat_bf16_recomputed_policy_v1.py','5c7375ef106dbd268d09f46b4dbf19abcb0d7e0fb480af831a63abfd28316a92'),
        ('grpo_workstation_lab/adapters/qat_bf16_recomputed_policy_v25.py','a5603beb2902164f07e4fee017b5c2d280a2d0977ce919b54c7dd734ccd294f0'),
        ('grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py','0c8dd417974f434467fdd6ef72d4b881bc07c7757a3fe17b2854aa47d05506e8'),
        ('grpo_workstation_lab/adapters/qat_recomputed_qv_norm_policy_v1.py',None),
        ('benchmarks/training_perf/research/sft31-current-gate-up-base-cache-resume-20261010-candidate-v1.py','32c2176d19168e5c1499fd9925a0fb16704265a436af7141653eadf7b7d77409'),
        ('benchmarks/training_perf/research/sft31-current-gate-up-base-cache-resume-20261010-binding-v2.py','090740647121081ea42918d317423d9bc335a8a4f5227fbdc43af6457b526bcb'),
        ('benchmarks/training_perf/research/sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py','4bea4ce793859ec4dc2722a0f60acbd6d40b52ca2f64fbf5e72d5a68050d4d98')]
    sources={path:read(ROOT/path,sha) for path,sha in source_specs}
    require('delta = self.lora_B(self.lora_A(inputs.to(self.lora_A.weight.dtype))) * self.scaling' in sources[source_specs[0][0]] and 'return self.base_layer(inputs) + delta.to(inputs.dtype)' in sources[source_specs[0][0]],'Original nested BF16 LoRA formula')
    require('value = torch.zeros(target.shape, dtype=torch.float32)' in sources[source_specs[0][0]],'Original zero-B initializer source; values separately diagnosed')
    require('use_fp32_reduce=True, input_dtype=torch.bfloat16' in sources[source_specs[2][0]],'Native Marlin source precision flags')
    require('self.owner.torch.equal(inputs.detach(), value)' in sources[source_specs[4][0]] and 'grad_input = grad_output.reshape(-1, weight.shape[0]).matmul(weight)' in sources[source_specs[6][0]],'Cache represented input equality and original dense input VJP source')
    cards={g['rank']:g for g in prep['contract']['policy']['GPUs']}
    examples=[]
    for join in alignment['example_joins']:
        rows=[r for r in diagnostic['rows'] if r['original_example_index']==join['original_example_index']]
        a=[r for r in rows if '.lora_A.' in r['name']];b=[r for r in rows if '.lora_B.' in r['name']]
        require(len(a)==len(b)==110 and all(r[arm]['finite_min']==r[arm]['finite_max']==0 for r in a for arm in ('control','candidate')),'Actual JSON all110 A matrices zero')
        same=cards[join['control_rank']]['model']==cards[join['candidate_rank']]['model']
        examples.append(dict(**join,control_GPU=cards[join['control_rank']],candidate_GPU=cards[join['candidate_rank']],same_architecture=same,A_all_zero_both=True,B_exact_components=sum(r['exact_equal_coordinates']==r['control']['count'] for r in b),max_B_relative_L2=max(r['relative_L2_difference'] or 0 for r in b),max_absolute_difference=max(r['max_abs_difference'] for r in rows)))
    require([e['original_example_index'] for e in examples if e['same_architecture']]==[1,3] and all(e['B_exact_components']==(110 if e['same_architecture'] else 0) for e in examples),'Observed architecture stratification, not a causal verdict')
    target_example=4;layers=[0,1];names=layout['named_native_layout_by_arm_rank']['control:0'];shape={r['name']:r['shape'] for r in names}
    modules=[];maximum_T=1952
    for layer in layers:
        for role in ('q_proj','v_proj'):
            stem=f'text_model.layers.{layer}.self_attn.{role}'
            a,b=shape[stem+'.lora_A.weight'],shape[stem+'.lora_B.weight']
            require(a[0]==b[1]==32 and a[1]==5376,'Actual native rank32/hidden5376 target dimensions')
            N,K=b[0],a[1]
            estimate=2*(maximum_T*K+maximum_T*32+2*maximum_T*N+32*K+N*32)
            modules.append(dict(stem=stem,A_shape=a,B_shape=b,operands=['original_BF16_X','native_BF16_shrink_Z','native_base_projection_output','exact_incoming_gradient_to_native_expand_output','original_A','original_B'],clone_bytes_at_T1952=estimate))
    clone_bytes=sum(m['clone_bytes_at_T1952'] for m in modules)
    require(clone_bytes<=384*2**20,'Predeclared no-sharing clone envelope')
    qualification={k:False for k in ('numerical','pilot_quality','training_quality','fit','gain','performance','complete_cycle')}
    policy=dict(schema='sft31_predeclared_gradient_diagnosis_and_localization_policy_v1',default_off=True,dispatch_allowed=False,qualification=qualification,source_and_metadata_pins=pins,actual_tensor_bytes_read_by_preparer=0,actual_gradient_summary=examples,causal_claim=False,whole_gradient_acceptance_threshold=None,significant_outlier_agreement_gate=None,
        diagnosis=dict(pre_reduction_scope='Local gradients precede this productive step\'s AVG/reduce-scatter; differences cannot be attributed to that downstream collective',zero_A='All110 A arrays/rank are zero in both arms, as expected for source zero-initialized B at reset Adam1. This does not qualify the B path.',hardware_hypothesis='Four cross-architecture examples differ in all110 B components; two same-architecture examples are exact. Supports hardware/backend investigation but examples and hardware co-vary, so it is not a causal isolation.',first_divergence='Follow original example forward order, then corresponding immediate incoming VJP operands. A large gradient at a module is not proof that its own contraction is faulty.',ranking='Magnitude and relative-L2 ranks select diagnostic targets only. Zero-control relative errors remain undefined. No threshold is selected from the observed differences.'),
        next_experiment=dict(kind='Diagnostic original common-checkpoint warm/reset/Adam1 pair',original_example_index=target_example,control_rank=4,candidate_rank=5,full_original_global_batch_and_loss_preserved=True,original_global_batch_SHA=prep['contract']['original_corpus']['batches'][0]['sha256'],original_global_targets=417,layers=layers,target_modules=modules,
            capture_order='During the original first forward only, retain X/Z/native base output/active A/B; register exact-output incoming-gradient witness without changing that gradient. Disambiguate checkpoint replay/cycle/chunk; capture once by source-bound ordinal, not hook call count alone.',
            lifetime='Retain detached GPU clones through original Adam1 and successful quiescent export; no new productive CPU staging; failures retain buffers until safe joined cleanup',
            chronology='Compare layer0 X first; then layer0 native base output and shrink Z; then layer1 X/base/Z. Compare G_B and dB only after forward operand joins. Matching X with differing base output localizes native base forward; matching Z with differing G_B indicates upstream/backward conditioning.',
            artifact_bytes_per_arm=384*2**20,paired_artifact_bytes=768*2**20,maximum_source_shape_clone_bytes=clone_bytes,weight_W_exported=False,full_existing_card_caps_unchanged=True,extra_GPU_clone_fit='UNKNOWN',
            diagnostic_arm_seconds_max=300,queue_seconds_max=330,timing_comparable=False,
            runtime_dependencies=['New exact source observer/marker/ordinal inverse and callback restoration proof','Independent source review and explicit diagnostic earned plan field','Fresh root exclusive GPUs0–5 UUID owner/lease/source/resource authority for each arm','Native/candidate original checkpoint/corpus/initializer/common workspace joins','Separate bounded export and one-read operand authority; no reuse of absent operation inputs']),
        targeted_reference=dict(first='dB = G_B.reshape(T,N).T @ Z.reshape(T,32)',second='Z = X.reshape(T,5376) @ A.T',inputs='Use one arm\'s identical represented operands for native on both GPU architectures and the independent FP32 reference; repeat separately for the other arm\'s operands. Never compare operations with different inputs to a shared reference.',native_boundary='G_B is captured at the immediate native expand output, before its gradient is further transformed; original scaling/cast is already represented in this incoming gradient.',FP32_reference='TF32/reduced-precision disabled; FP32 represented-input contraction, source-bound masking/scaling/order; no new FP64 GPU/reference workload',conditional_rounding='BF16 final RN bound is conditional on the same ideal contraction; BF16 dtype alone supplies no whole-model envelope',conditional_dot_envelope='Under confirmed normal FP32 products/accumulation with at most n rounded additions, gamma_n=n*2^-24/(1-n*2^-24), absolute contraction error <=gamma_n*sum(abs(products)), plus final BF16 RN rounding. Applicability/backend and reference error must be proved; this is not an active acceptance gate.',localization_followup='If native base output is first different with exact X, capture/reconstruct its exact effective BF16 W under a new cost and compare native Marlin to FP32 dense contraction. If X first differs, capture the preceding norm/embedding operands; if G_B first differs, follow native input VJP/attention/head backward source. Current220 arrays contain none of those operands.',approved_operation_threshold=None),
        reduction=dict(actual='BF16 AVG NCCL rank order0–5, no explicit division factors or forced SUM',global_objective='Each local loss uses world/global_target_tokens; native collective mean recovers original globally normalized derivative',changed_rank_order_cohort=True,native_tree_and_accumulator_unknown=True,reference='Original-example ordered sum/mean is diagnostic only until native reduction precision/order is specified',post_reduction_clip_Adam_arrays_captured=False),
        fixed_policy=prep['contract']['numerical_policy'])
    output=HERE/(PREFIX+'policy-v1.json')
    with output.open('x') as handle:json.dump(policy,handle,indent=2,allow_nan=False);handle.write('\n')
    proof=dict(schema='sft31_gradient_policy_source_preparation_proof_v1',passed=True,gates=['Exact admitted metadata/root diagnostic JSON SHA','All110 A zero and six hardware/example joins','No numerical promotion or outcome-derived threshold','Original BF16 LoRA/Marlin/cache/input-VJP source predicates','Actual target shapes and conservative clone byte envelope'],source_metadata_bytes_read=total,elapsed_seconds=time.monotonic()-started,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,payload_bytes_read=0,framework_imports=0,dispatch_allowed=False)
    with (HERE/(PREFIX+'proof-v1.json')).open('x') as handle:json.dump(proof,handle,indent=2);handle.write('\n')
    signal.alarm(0)
    print(json.dumps(dict(passed=True,source_metadata_bytes_read=total,clone_bytes=clone_bytes,payload_bytes_read=0)))

if __name__=='__main__':main()
