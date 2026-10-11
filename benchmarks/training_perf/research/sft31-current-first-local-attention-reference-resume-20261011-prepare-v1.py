"""Source-only preparation; no root authority or capture/operation dispatch."""
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'sft31-current-first-local-attention-reference-resume-20261011-'
OLD = 'sft31-first-local-envelope-recovery-resume-20261011-'


def ref(path):
    path = Path(path); data = path.read_bytes()
    if len(data) > 2*2**20: raise ValueError('Bounded source/preparation')
    return dict(path=str(path), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec); spec.loader.exec_module(result); return result


def build(proof=None):
    predecessor = HERE / (OLD+'preparation-v1.json')
    raw = predecessor.read_bytes()
    if hashlib.sha256(raw).hexdigest() != 'f6ec93b1f4d3ca936651ea517f61b741b15802894002194cbd165eb6f520d883':
        raise ValueError('Exact frozen preparation predecessor')
    prior = json.loads(raw)
    prep = deepcopy(prior)
    worker = load(HERE/(PREFIX+'worker-v1.py'), 'held_attention_capture_entry')
    own = [HERE/(PREFIX+s) for s in ('observer-v1.py','worker-v1.py','controller-v1.py','assemble-v1.py','reference-v1.py',
        'operation-v1.py','prepare-v1.py','source-proof-v1.py','guide-v1.md')]
    refs = {str(p):ref(p) for p in own}
    # Explicit demonstrated predecessors, never a directory glob.
    predecessors = [predecessor, HERE/(OLD+'worker-v1.py'), HERE/(OLD+'controller-v1.py'),
        HERE/(OLD+'assemble-v1.py'),
        HERE/'sft31-current-GPU-resident-backward-resume-20261010-candidate-v1.py',
        HERE/'sft31-current-raw-q59-localization-resume-20261010-strict-backward-helper-v1.py',
        HERE/'sft31-current-attention-fused-pack-training-resume-20261010-candidate-v1.py',
        HERE/'sft31-current-attention-reference-accuracy-resume-20261010-centered-full-gQ-worker-v3.py']
    predecessors += [ROOT/'grpo_workstation_lab/adapters'/f'gemma_tiled_efficient_training_v{i}.py' for i in range(1,9)]
    refs.update({str(p):ref(p) for p in predecessors})
    prep['owned_source_sha256'].update({p:r['sha256'] for p,r in refs.items()})
    prep['source_sha256'].update({p:r['sha256'] for p,r in refs.items()})
    prep.update(schema='sft31_current_first_local_attention_reference_preparation_v1',
        default_off=True, dispatch_allowed=False, cost=worker.COST,
        preparation_predecessor=ref(predecessor), explicit_new_source_refs=refs,
        source_preparation_passed=proof is not None and proof['source_review_passed'] is True)
    prep['capture_contract'] = dict(schema='sft31_current_same_forward_attention_capture_contract_v1',
        target_original_example_index=4, input_tokens=1627, layers=[0,1], window=1024, scale=1.0, dropout=0.0,
        Q_heads=32, KV_heads=16, head_dim=256, components=['Q','K','V','Y','gO','gQ','gK','gV'],
        common_forward_scope='Adam1 outer checkpoint replay and VJP of exactly its saved QKV storage',
        GPU_clone_bytes_per_selected_rank=319881216, snapshot_bytes_cap=384*2**20,
        other_ranks_clone_bytes=0, diagnostic_only=True, qualification=worker.QUALIFICATION,
        control_rank=4, candidate_rank=5, native_tensor_statement_inverse=True,
        selected_current_forward='centered_BF16_fused_pack', native_comparison='resident32 original SDPA forward/strict nested VJP')
    for arm in ('control','candidate'):
        prep['arms'][arm]['job_label'] = 'sft31_current_first_local_attention_capture_'+arm+'_resume_20261011_v1'
    prep['operation_contract'] = dict(physical_GPUs_allowed=[4,5], excluded_GPU6=True, diagnostic=True,
        CPU_threads=1, RAM_bytes=4*2**30, GPU_allocator_bytes_max=4*2**30, seconds_max=240,
        payload_bytes_max=384*2**20, payload_read_passes=1, source_bytes_max=128*2**20,
        source_single_bytes_max=16*2**20, metadata_single_bytes_max=2**20, report_bytes_max=2**20,
        layers=[0,1], full_component_comparisons=['Y','gQ','gK','gV'], FP64_calls=0,
        same_represented_inputs_and_incoming_required=True, TF32=False, reduced_precision_reduction=False,
        old1924_fixture_inputs_reused=False, FP32_oracle_error_certified=False,
        all_qualification_held=True, performance_measurement=False)
    prep['future_root_APs'] = {a:str(p) for a,p in worker.APS.items()}
    prep['capture_execution_policy'] = dict(first_arm='candidate', control_arm_conditional=True,
        paired_capture_required=False, first_operation_GPU=5, second_same_snapshot_GPU=4,
        decision='Capture control only if candidate same-input GF/native/FP32 leaves causal ambiguity.')
    prep['future_commands'] = {a:[str(ROOT/'benchmarks/.venv/bin/python'),str(worker.ENTRY), '--run','--plan',str(worker.APS[a]),
        '--mode','candidate','--output','{canonical_root_owned_output}'] for a in ('control','candidate')}
    prep['future_assembly_commands'] = {a:[str(ROOT/'benchmarks/.venv/bin/python'),str(HERE/(PREFIX+'assemble-v1.py')),
        '--run','--arm',a,'--inputs',str(HERE/(PREFIX+'root-inputs-'+a+'-v1.json'))] for a in ('control','candidate')}
    prep['future_operation_command'] = [str(ROOT/'benchmarks/.venv/bin/python'),str(HERE/(PREFIX+'operation-v1.py')),
        '--run','--plan','{absolute_separately_root_admitted_operation_plan}','--plan-sha','{root_plan_SHA256}',
        '--output','{canonical_queue_job_worker_output}']
    prep['remaining_holds'] = ['independent source review and actual physical full admission/lease/Ready proof',
        'new root capture assembly/AP/MF/authority/cost and actual candidate Adam1 capture; control conditional',
        'actual16-component metadata/source/runtime/cleanup closure and root current operation lease/cost authority',
        'source GPU GF repeat against capture then other-architecture same-input comparison',
        'independent FP32 oracle uncertainty/conditioning and targeted significant-outlier refinement',
        'numerical, training quality, fit and performance qualification']
    prep['scope'] = 'No old466MB operands, tensor payload or framework read during source preparation. Old reference algorithm evidence reused; historical represented values/results do not qualify new operands.'
    prep['author_proof'] = proof
    return prep


if __name__ == '__main__':
    print(json.dumps(dict(default_off=True, dispatch_allowed=False, preparation_written=False)))
