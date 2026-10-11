"""Held pilot source/retained metadata builder; no tensor/model payload reads."""
import copy
from pathlib import Path

worker = __import__('baseline32k-large-SFT-fusedKV-pilot-worker-v1')
controller = __import__('baseline32k-large-SFT-fusedKV-pilot-controller-v1')
HERE=worker.HERE
CONTROL=worker.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-SFT600-observer-capacity-v1'


def build():
    prep=copy.deepcopy(worker.read(worker.old.PREP))
    prep.update(schema='baseline32k_large_SFT_fusedKV_pilot_PREP_v1',job_label='baseline32k-large-SFT-fusedKV-pilot-v1',
        pilot=worker.PILOT,comparison_policy=controller.POLICY)
    receipt=worker.read(CONTROL/'receipt.json');summary=worker.read(CONTROL/'worker/summary.json')
    native=worker.read(CONTROL/'worker/rank0.result.json')
    worker.require(receipt['exit_code'] == 0 and receipt['finished_utc'] and summary['passed']
        and native['optimizer_steps'] == 1 and native['all220_LoRA_gradients'] and native['cleanup_complete'],
        'Actual earned native capacity control, not a synthetic fixture')
    path=CONTROL/'worker/rank0.training-state.safetensors'
    prep['baseline']=dict(directory=str(CONTROL/'worker'),state_path=str(path),state_stat=controller.stat(path),
        metadata_sha256=worker.sha(CONTROL/'worker/rank0.training-state.json'),
        initial_adapter_sha256=native['original_adapter_sha256'],postupdate_adapter_sha256=native['postupdate_adapter_sha256'],
        payload_not_read_in_CPU_preparation=True,Adam_full_payload_SHA_unknown=True,
        first_step_exp_avg_is_rounded_clipped_gradient_evidence=True)
    prep['cost']['diagnostic_output_reserve_bytes']=2*2**30
    prep['budget_basis'].update(decision='Resolve full32K native global-KV BW benefit plus same-input first-step state/loss/finite/counter correctness; no quality milestone.',
        actual_native_capacity_wall_seconds=receipt['wall_seconds'],
        actual_full600_native_measured_seconds=676.317581684998,
        actual_full600_native_backward_seconds=[181.23333648400148,181.277543436001,180.68387591899955],
        CPU_compare_seconds_max=controller.POLICY['compare_CPU_seconds_max'],
        projected_warmup_and_one_update_under_600_seconds=True,matched_control_rerun=False)
    names=[worker.HERE/(worker.PREFIX+name+'-v1.py') for name in ('worker','controller','PREP-build','CPUproof')]
    names += [worker.HERE/'baseline32k-large-attention-fused-op-candidate-v1.py',CONTROL/'receipt.json',
        CONTROL/'job.json',CONTROL/'worker/summary.json',CONTROL/'worker/rank0.training-state.json']
    names += [CONTROL/'worker'/f'rank{rank}{suffix}' for rank in range(6) for suffix in ('.json','.result.json')]
    for path in names:prep['source_sha256'][str(path)]=worker.sha(path)
    prep['artifact_ledger']=dict(per_rank_expected=[worker.expected(tokens) for tokens in prep['operation']['actual_tokens']],
        useful_arithmetic='Original native report unchanged; contraction launch/MM counts are execution diagnostics only',
        all6_global_fusion_launches=sum(worker.expected(tokens)['launches'] for tokens in prep['operation']['actual_tokens']),
        all6_replaced_mm_calls=sum(worker.expected(tokens)['replaced_mm_calls'] for tokens in prep['operation']['actual_tokens']),
        per_rank_native_VJPs={'warmup':{'local':50,'global':10},'measured':{'local':50,'global':10}},
        per_rank_gathers=240,trainable_tensors=220,Adam_steps=1,native_cleanup_required=True)
    return prep
