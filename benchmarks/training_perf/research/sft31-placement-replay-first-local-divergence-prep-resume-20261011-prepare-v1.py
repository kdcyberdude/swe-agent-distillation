"""Small source/metadata constructor; preserves full frozen endpoint source closure."""
from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-placement-replay-first-local-divergence-prep-resume-20261011-'
OLD = 'sft31-placement-replay-numerical-endpoint-recovery-resume-20261011-'

def ref(path):
    raw = Path(path).read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module

def build(proof=None):
    old_path = HERE/(OLD+'preparation-v1.json')
    old_ref = ref(old_path)
    if old_ref['sha256'] != '557b8bce9db08c8cf4cf32363af3e8efa3a09833f98d3b491505e4e15052c335':
        raise ValueError('Exact actually successful predecessor PREP')
    prep = deepcopy(json.loads(old_path.read_bytes()))
    worker = load(HERE/(PREFIX+'worker-v1.py'), 'first_local_source_constructor')
    policy_path = HERE/'sft31-placement-replay-gradient-qualification-policy-resume-20261011-policy-v1.json'
    policy_ref = ref(policy_path)
    if policy_ref['sha256'] != '50ccce18129e651fe84e921c9558d444b9fe2d0cf9ca13871bab25af59e55643':
        raise ValueError('Exact predeclared same-input diagnosis policy')
    own = [HERE/(PREFIX+s) for s in ('worker-v1.py', 'observer-v1.py', 'controller-v1.py',
        'assemble-v1.py', 'prepare-v1.py', 'source-proof-v1.py', 'guide-v1.md', 'cost-v1.json')]
    owned = {str(p): ref(p)['sha256'] for p in own}
    owned[old_ref['path']] = old_ref['sha256']
    owned[policy_ref['path']] = policy_ref['sha256']
    prep['owned_source_sha256'].update(owned)
    prep['source_sha256'].update(owned)
    prep['schema'] = 'sft31_first_local_divergence_source_preparation_v1'
    prep['cost'] = worker.COST
    prep['capture_contract'] = dict(
        stage='first_local_forward_and_VJP_capture_only', warmup=0, warmup_discarded=True,
        productive_updates=1, original_batch_index=0, Adam_reset_preserved=True,
        trainable_parameter_count=220, target_original_example_index=4,
        target_instance_id='pyccel__pyccel-1727', target_input_tokens=1627,
        selected_rank_by_arm={'control': 4, 'candidate': 5},
        target_modules=['text_model.layers.'+str(layer)+'.self_attn.'+role
                        for layer in (0, 1) for role in ('q_proj', 'v_proj')],
        per_module_components=['X', 'Z', 'native_base_output', 'immediate_G_B', 'A', 'B'],
        chunk_lengths=[1024, 603], components_per_selected_arm=40,
        qv_source_sha256='74cfe09824994a5cdf8f4266eaf50e11f930da44cef39b538d77911233462e7d',
        native_BF16_LoRA_source_sha256='5c7375ef106dbd268d09f46b4dbf19abcb0d7e0fb480af831a63abfd28316a92',
        original_phase_order=['forward', 'backward', 'forward', 'backward'],
        clone_bytes_per_arm_max=279289856, artifact_bytes_per_arm=384*2**20,
        paired_artifact_bytes_max=768*2**20, selected_GPU_clone_fit='UNKNOWN',
        GPU_clone_retirement='Only after original Adam1, all clone events and final barrier/device synchronization, successful create-only diagnostic export',
        terminal_state_export_replaced=True, all_gradient_capture=False,
        new_productive_CPU_tensor_staging=False, new_FP64=False, timing_excluded_from_performance=True,
        operation_acceptance_threshold=None, whole_gradient_threshold=None,
        same_input_FP32_policy=policy_ref, qualification=worker.QUALIFICATION)
    for arm in ('control', 'candidate'):
        prep['arms'][arm]['job_label'] = 'sft31_first_local_divergence_capture_'+arm+'_resume_20261011_v1'
        prep['arms'][arm].pop('capture_tensor_sha256', None)
        if proof is not None:
            prep['arms'][arm]['capture_tensor_sha256'] = proof['arms'][arm]['tensor_sha256']
    prep['future_root_APs'] = {k: str(v) for k, v in worker.APS.items()}
    prep['future_commands'] = {arm: [str(HERE.parents[2]/'benchmarks/.venv/bin/python'),
        str(worker.ENTRY), '--run', '--plan', str(worker.APS[arm]), '--mode', 'candidate',
        '--output', '{absolute_root_output}'] for arm in ('control', 'candidate')}
    prep['future_assembly_commands'] = {arm: [str(HERE.parents[2]/'benchmarks/.venv/bin/python'),
        str(HERE/(PREFIX+'assemble-v1.py')), '--run', '--arm', arm,
        '--inputs', str(HERE/(PREFIX+'root-inputs-'+arm+'-v1.json'))] for arm in ('control', 'candidate')}
    prep['artifact_proposal'] = dict(GPU_clone_bytes_max=279289856, selected_payload_and_arm_bytes_max=384*2**20,
        paired_artifact_bytes_max=768*2**20, observed_GPU_fit=False, independent_payload_SHA=False)
    prep['expected_counts'] = dict(actual_productive_updates=1, native_trainable_parameters=220,
        selected_observer_ranks_per_arm=1, selected_modules=4, source_chunks_per_module=2,
        components_per_selected_rank=40, other_rank_components=0)
    prep['root_input_schema'] = 'sft31_root_numerical_dispatch_inputs_v1'
    prep['root_input_refs'] = ['root_source_review', 'root_cost', 'current_authority']
    prep['holds'] = ['Independent source review and root create-only admission',
        'Fresh exclusive GPUs0–5 UUID owner/lease authority with exact current checkpoint',
        'Original CPU24/math4/RAM180GiB/card caps/queue300s; extra clone fit UNKNOWN',
        'Actual native forward/gradient hooks, shape/storage/event witnesses and quiescent export',
        'Separate operand one-read authority and same-input operation reference contract',
        'Numerical/pilot/training quality/fit/performance/gain/complete cycle qualification']
    prep['resource_limits_are_envelopes_not_fit'] = True
    prep['predecessor_endpoint'] = old_ref
    prep['predeclared_diagnosis_policy'] = policy_ref
    prep['source_preparation_passed'] = proof is not None and proof['source_review_passed'] is True
    prep['author_proof'] = proof
    return prep

def main():
    if os.sched_getaffinity(0) != {44} or os.environ.get('CUDA_VISIBLE_DEVICES') != '' or any(
        os.environ.get(k) != '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')):
        raise ValueError('CPU44/empty CUDA/math1 source preparation')
    resource.setrlimit(resource.RLIMIT_AS, (2**30, 2**30)); signal.alarm(120)
    proof_path = HERE/(PREFIX+'source-proof-v1.json')
    proof = json.loads(proof_path.read_bytes()) if proof_path.exists() else None
    value = build(proof)
    with (HERE/(PREFIX+'preparation-v1.json')).open('x') as handle:
        json.dump(value, handle, indent=2, allow_nan=False); handle.write('\n')
    signal.alarm(0)
    print(json.dumps(dict(default_off=True, source_files=len(value['source_sha256']), dispatch_allowed=False)))

if __name__ == '__main__':
    main()
