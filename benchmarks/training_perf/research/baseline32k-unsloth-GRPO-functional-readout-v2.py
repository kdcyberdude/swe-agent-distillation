"""Read only the closed official-notebook functional receipt; no framework imports."""
import hashlib
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
BENCHMARKS=HERE.parents[1]
RECEIPT=BENCHMARKS/'results/training_perf/gpu_queue/jobs/baseline32k-unsloth-GRPO-functional-v2/worker/functional-controller.json'
OUTPUT=HERE/'baseline32k-unsloth-GRPO-functional-readout-v2.json'


def reference(path):
    assert path.stat().st_size<2**20
    raw=path.read_bytes()
    return dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))


def main():
    assert not OUTPUT.exists()
    root=json.loads(RECEIPT.read_text()) if RECEIPT.stat().st_size<2**20 else None
    assert root and root['passed'] and root['exit_code']==0 and root['owned_consumer_removed']
    assert not any(root.get(k) for k in ('error','cleanup_error','process_cleanup_error'))
    inside=root['inside_receipt'];assert inside['closed'] and inside['passed'] and inside['stage']=='complete'
    captured=[row['stdout'] for row in root['calls'] if row['argv'][:3]==['docker','exec','gemma-swe-unsloth-cpu-reference-v1']
        and "Path('/env/receipts/GRPO-functional-v2.json').read_bytes()" in row['argv'][-1]]
    assert len(captured)==1 and json.loads(captured[0])==inside
    assert hashlib.sha256(captured[0].encode()).hexdigest()==root['inside_receipt_sha256']
    controller=HERE/'baseline32k-unsloth-GRPO-functional-controller-v2.py'
    assert reference(controller)['sha256']==root['source_sha256']
    steps=inside['steps'];losses=inside['loss_inputs'];groups=inside['reward_groups']
    assert len(steps)==len(groups)==2 and len(losses)==4 and inside['actual_global_step']==2
    verified=0
    for index,step in enumerate(steps):
        batch=losses[2*index:2*index+2]
        assert all(row['coverage_known'] and row['finite_advantages'] and row['nonzero_advantages']
            and row['active_completion_tokens']>0 and row['model_training']
            and all(math.isfinite(v) for v in row['advantage_values']) and any(v!=0 for v in row['advantage_values']) for row in batch)
        assert all(row['current_reward_group_index']==index for row in batch)
        actual=(step['finite_gradients'] and step['finite_parameters'] and step['gradient_norm']>0
            and math.isfinite(step['gradient_norm']) and step['parameter_delta_L2']>0
            and math.isfinite(step['parameter_delta_L2']) and step['changed_parameter_coordinates']>0)
        assert step['actual_nonzero_GRPO_signal'] is True and step['genuine_effective_update']==actual
        verified+=int(actual)
    assert steps[0]['parameter_delta_L2']==0 and all(v==0 for v in steps[0]['learning_rates'])
    assert verified==inside['genuine_GRPO_updates']==1
    for group in groups:
        assert group['coverage_known'] and set(group['components'])=={'function_works','no_cheating','correctness_check','speed_check'}
        assert all(len(values)==2 and all(math.isfinite(x) for x in values) for values in group['components'].values())
        total=[sum(v[i] for v in group['components'].values()) for i in range(2)]
        assert total==group['total_rewards'] and abs(total[0]-total[1])/2==group['population_std']>0
    result=dict(schema='baseline32k_unsloth_GRPO_functional_closed_readout_v2',passed=True,
        qualification='Functional pass for separate official default4096 matrix GRPO cohort with declared compatibility/transport/audit changes.',
        actual_receipt=reference(RECEIPT),controller=reference(controller),reader=reference(Path(__file__).resolve()),
        PREP=reference(HERE/'baseline32k-unsloth-GRPO-functional-PREP-v2.json'),
        retained_failed_v1=reference(BENCHMARKS/'results/training_perf/gpu_queue/jobs/baseline32k-unsloth-GRPO-functional-v1/worker/functional-controller.json'),
        closed_UTC=root['closed_UTC'],whole_controller_seconds=root['seconds'],whole_worker_seconds=inside['seconds'],
        actual_global_steps=2,genuine_effective_updates=verified,steps=steps,loss_inputs=losses,reward_groups=groups,
        actual_processor_compatibility=inside['text_processor_compatibility'],
        effective_args=inside['effective_GRPOConfig_after_trainer'],prompt_length=inside['maximum_prompt_length'],
        configured_combined_context=inside['default_max_context'],measured_dense32K_context=False,
        max_Torch_allocated_bytes=inside['max_Torch_allocated_bytes'],max_Torch_reserved_bytes=inside['max_Torch_reserved_bytes'],
        owned_regular_file_cache_bytes=root['observed_new_cache_bytes'],owned_consumer_removed=True,
        raw_trainer_metrics=inside['trainer_metrics'],
        metric_warning='Stock train_steps_per_second and train_samples_per_second use configured100-step totals despite the two-step callback stop. Retained raw only; unusable as measured throughput.',
        throughput=None,useful_MFU=None,bandwidth=None,energy=None,comparable_speedup=None,
        native_actor_learner_q_qualification=False,numerical_qualification=False,training_quality_qualification=False,
        broader_quality_or_convergence_qualification=False,
        limits=['Loss microbatches follow generated-trainer shuffle; reward vector index and observed-loss index are not a per-completion identity join.',
            'Genuine signal and parameter update are observed; no independent gradient oracle or learning/convergence comparison.',
            'Variance in both groups comes from the unchanged CPU speed_check reward; correctness/stdlib/function components are equal.',
            'Default4096 context cap and4031 completion cap; natural completions are short. No actual32768-context training result.',
            'Regular generation supplies no sampling-q to this trainer; aligned old_logps=None is the detached-current ratio path.',
            'KL beta.001, BNPO, G2, trainables, rewards, scheduler and optimizer differ from native SWE actual-q K6.',
            'All-six reservation was isolation; only GPU2 computes. No all-hardware utilization or hardware-limit claim.'],
        framework_GPU_Docker_model_calls_by_reader=0)
    OUTPUT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(passed=True,genuine_updates=verified,output=reference(OUTPUT))))


if __name__=='__main__':main()
