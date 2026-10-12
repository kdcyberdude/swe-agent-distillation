"""Default-off metadata readout of the reboot-interrupted stock reference."""
import argparse
import ast
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import time

HERE = Path(__file__).resolve().parent
B = HERE.parents[1] / 'results/training_perf'
LABEL = 'baseline32k-unsloth-GRPO-reference-v4'
JOB = B / 'gpu_queue/jobs' / LABEL
DURABLE = B / LABEL
OUTPUT = HERE / 'baseline32k-unsloth-GRPO-reference-interrupted-readout-v1.json'
WORKER = HERE / 'baseline32k-unsloth-GRPO-reference-worker-v3.py'
WORKER_SHA = '78e8290807589b9a52b227dfcfd3564955faed436a4b4abf7abe9b8fed393f91'


def read(path, cap=2**20, json_data=True):
    before = path.stat()
    assert path.is_file() and before.st_size <= cap
    raw = path.read_bytes()
    after = path.stat()
    assert (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) == (
        after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)
    return (json.loads(raw) if json_data else raw), dict(
        path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def summary(values):
    values = sorted(values)
    assert all(finite(value) for value in values)
    if not values:
        return dict(count=0, sum=None, min=None, median=None, mean=None, p95=None, max=None)
    return dict(count=len(values), sum=math.fsum(values), min=values[0], median=statistics.median(values),
                mean=statistics.mean(values), p95=values[math.ceil(.95*len(values))-1], max=values[-1])


def trainer_logs(raw):
    selected = ('loss', 'grad_norm', 'learning_rate', 'epoch', 'num_tokens', 'reward', 'reward_std',
                'frac_reward_zero_std', 'completions/mean_length', 'completions/clipped_ratio',
                'rewards/function_works/mean', 'rewards/no_cheating/mean',
                'rewards/correctness_check/mean', 'rewards/speed_check/mean', 'kl', 'step_time')
    rows = []
    for line in re.split(r'[\r\n]', raw.decode(errors='replace')):
        line = line.strip()
        if not line.startswith("{'loss':") or len(line) > 65536:
            continue
        try:
            value = ast.literal_eval(line)
            if not {'loss', 'grad_norm', 'learning_rate', 'epoch', 'num_tokens', 'completions/mean_length'} <= value.keys():
                continue
            row = dict(log_ordinal=len(rows)+1, original_step_identity=None)
            for key in selected:
                if key in value:
                    number = float(value[key])
                    row[key] = number if math.isfinite(number) else None
            rows.append(row)
        except (SyntaxError, ValueError, TypeError, KeyError):
            continue
    return dict(records=rows, count=len(rows), original_trainer_log_history_available=False,
                scope='Ordered rounded stdout trainer records; original trainer.state.log_history was not terminally persisted. No fabricated exact step binding from epoch or log order.')


def telemetry(raw, expected_UUIDs, first_step_UTC, last_step_UTC):
    groups = {UUID: [] for UUID in expected_UUIDs}
    malformed = 0
    for row in csv.DictReader(raw.decode().splitlines()):
        try:
            UUID = row['uuid']
            assert UUID in groups
            mono = float(row['monotonic_seconds'])
            assert math.isfinite(mono)
            datetime.fromisoformat(row['utc'])
            numbers = {}
            for key in ('board_power_watts', 'energy_millijoules'):
                value = float(row[key]) if row.get(key) else None
                assert value is None or math.isfinite(value)
                numbers[key] = value
            groups[UUID].append(dict(UTC=row['utc'], monotonic_seconds=mono, **numbers))
        except (AssertionError, ValueError, TypeError, KeyError):
            malformed += 1
    result = []
    for gpu, UUID in enumerate(expected_UUIDs):
        rows = groups[UUID]
        assert len(rows) >= 2
        assert all(b['monotonic_seconds'] > a['monotonic_seconds'] for a, b in zip(rows, rows[1:]))
        energy_rows = [row for row in rows if row['energy_millijoules'] is not None]
        monotonic_energy = all(b['energy_millijoules'] >= a['energy_millijoules'] for a, b in zip(energy_rows, energy_rows[1:]))
        def delta(selected):
            if len(selected) < 2 or not monotonic_energy:
                return None
            first, last = selected[0], selected[-1]
            seconds = last['monotonic_seconds']-first['monotonic_seconds']
            joules = (last['energy_millijoules']-first['energy_millijoules'])/1000
            return dict(first_sample_UTC=first['UTC'], last_sample_UTC=last['UTC'],
                        first_monotonic_seconds=first['monotonic_seconds'], last_monotonic_seconds=last['monotonic_seconds'],
                        sample_endpoint_seconds=seconds, joules=joules, mean_board_watts_between_sample_endpoints=joules/seconds)
        # Narrowing is by recorded host timestamps, not an exact NVML query fence.
        within = [row for row in energy_rows if first_step_UTC <= row['UTC'] <= last_step_UTC]
        result.append(dict(gpu=gpu, UUID=UUID, samples=len(rows), valid_energy_samples=len(energy_rows),
                           energy_counter_monotonic=monotonic_energy,
                           first_sample_UTC=rows[0]['UTC'], last_sample_UTC=rows[-1]['UTC'],
                           maximum_observed_sample_gap_seconds=max(b['monotonic_seconds']-a['monotonic_seconds'] for a, b in zip(rows, rows[1:])),
                           board_power_watts_sample_distribution=summary([row['board_power_watts'] for row in rows if row['board_power_watts'] is not None]),
                           retained_capture_counter_delta=delta(energy_rows),
                           completed_step_span_inner_sample_counter_delta=delta(within)))
    available = [row['retained_capture_counter_delta'] for row in result]
    return dict(valid_samples=sum(row['samples'] for row in result), malformed_trailing_or_other_rows=malformed,
                per_GPU=result, compute_GPUs=[2], reserved_GPUs=list(range(6)),
                sum_six_different_sample_endpoint_joules=math.fsum(row['joules'] for row in available) if all(available) else None,
                aggregate_exact_common_interval_joules=None, exact_interrupted_whole_job_energy=None,
                exact_training_loop_or_minute_energy=None,
                scope='Each board counter delta covers only its stated first/last valid retained sample endpoints. Sequential unbracketed NVML queries give different card boundaries; sums are explicitly different-interval sums, not exact common-window energy. Capture includes startup/probe, completed steps and some later incomplete work; final shutdown gap is unknown. Power sample mean is not time-weighted. CPU/RAM/PSU energy unknown.',
                GPU_busy_not_MFU=True, memory_busy_not_byte_bandwidth=True, NVML_PCIe_samples_not_qualified_wire_bytes=True)


def run():
    began = time.monotonic()
    assert not OUTPUT.exists()
    worker_raw, worker_ref = read(WORKER, json_data=False)
    assert worker_ref['sha256'] == WORKER_SHA
    recovery, recovery_ref = read(JOB/'worker/recovery-terminal-v1.json')
    receipt, receipt_ref = read(JOB/'receipt.json')
    queued, job_ref = read(JOB/'job.json')
    launch, launch_ref = read(JOB/'launch.json')
    inside, inside_ref = read(DURABLE/'reference.json')
    _, accounting_ref = read(HERE/'baseline32k-unsloth-measurement-accounting-audit-v1.json')
    raw_log, log_ref = read(JOB/'worker/consumer.log', json_data=False)
    raw_telemetry, telemetry_ref = read(JOB/'worker/telemetry.csv', 32*2**20, json_data=False)
    assert receipt['reason'] == 'host_reboot_orphan_reconciled'
    assert receipt['exit_code'] is None and receipt['wall_seconds'] is None
    assert receipt['recovery_sha256'] == recovery_ref['sha256']
    assert recovery['retained_worker_receipt_sha256'] == inside_ref['sha256']
    assert recovery['prior_boot_id'] != recovery['current_boot_id']
    assert recovery['old_controller_pid_missing'] and recovery['original_controller_output_missing']
    assert recovery['terminal_weights_available'] is False and inside['closed'] is False
    assert launch['source_sha256'] == queued['source_sha256']
    assert queued['source_sha256'][str(WORKER)] == WORKER_SHA
    assert receipt['gpus'] == queued['gpus'] == list(range(6)) and len(launch['uuids']) == 6
    steps, losses, groups = inside['steps'], inside['loss_inputs'], inside['reward_groups']
    count = len(steps)
    assert count == receipt['known_completed_steps'] == recovery['last_persisted_completed_steps'] == 60
    assert [row['step'] for row in steps] == list(range(1, count+1))
    assert len(losses) == 2*count and len(groups) == count
    assert len(inside['generation']) == len(inside['rollouts']) == count
    assert len(inside['training_calls']) == 2*count and len(inside['rewards']) == 4*count
    assert all(row['status'] == 'returned' for key in ('generation', 'rollouts', 'training_calls') for row in inside[key])
    assert all(row['coverage_known'] and finite(row['active_completion_tokens']) and finite(row['prompt_tokens']) for row in losses)
    assert all(finite(row['wall_seconds']) and row['wall_seconds'] > 0 and row['closed_UTC'] >= row['started_UTC'] for row in steps)
    assert all(b['started_UTC'] >= a['closed_UTC'] for a, b in zip(steps, steps[1:]))
    assert inside['effective_GRPOConfig_after_trainer']['max_steps'] == 100
    verified = 0
    for row in steps:
        if row['parameter_audit_performed']:
            actual = bool(row['actual_nonzero_GRPO_signal'] and row['finite_gradients'] and row['finite_parameters']
                          and finite(row['gradient_norm']) and row['gradient_norm'] > 0
                          and finite(row['parameter_delta_L2']) and row['parameter_delta_L2'] > 0
                          and row['changed_parameter_coordinates'] > 0)
            assert row['genuine_effective_update'] == actual
            verified += int(actual)
    assert verified == inside['verified_genuine_GRPO_updates'] == recovery['verified_genuine_updates_lower_bound']
    curve = []
    varied = {name: 0 for name in ('function_works', 'no_cheating', 'correctness_check', 'speed_check')}
    for index, row in enumerate(steps):
        group, batch, generated = groups[index], losses[index*2:index*2+2], inside['generation'][index]
        assert {item['current_reward_group_index'] for item in batch} == {index}
        components = group['components']
        assert set(components) == set(varied) and group['coverage_known']
        assert all(len(values) == 2 and all(finite(value) for value in values) for values in components.values())
        totals = [sum(values[i] for values in components.values()) for i in range(2)]
        assert totals == group['total_rewards'] and abs(totals[0]-totals[1])/2 == group['population_std']
        for name, values in components.items():
            varied[name] += int(values[0] != values[1])
        assert generated['slots_not_EOS_filtered'] is True
        curve.append(dict(step=row['step'], started_UTC=row['started_UTC'], closed_UTC=row['closed_UTC'],
                          wall_seconds=row['wall_seconds'], learning_rates=row['learning_rates'],
                          active_learner_completion_mask_tokens=sum(item['active_completion_tokens'] for item in batch),
                          learner_prompt_mask_tokens=sum(item['prompt_tokens'] for item in batch),
                          generated_output_slots=generated['output_token_slots'],
                          nonzero_policy_signal=row['actual_nonzero_GRPO_signal'],
                          actual_audit=row['parameter_audit_performed'], genuine_effective_update=row['genuine_effective_update'],
                          audit_gradient_norm=row['gradient_norm'], parameter_delta_L2=row['parameter_delta_L2'],
                          completion_group_sha256=group['completion_sha256'], reward_components=components,
                          total_rewards=totals, reward_population_std=group['population_std']))
    elapsed = math.fsum(row['wall_seconds'] for row in steps)
    active = sum(row['active_learner_completion_mask_tokens'] for row in curve)
    prompts = sum(row['learner_prompt_mask_tokens'] for row in curve)
    slots = sum(row['generated_output_slots'] for row in curve)
    phases = {key: summary([row[field] for row in inside[key]]) for key, field in (
        ('generation', 'host_call_seconds'), ('rollouts', 'host_call_seconds'),
        ('training_calls', 'host_call_seconds'), ('loss_inputs', 'host_call_seconds'), ('rewards', 'seconds'))}
    assert all(item['label'] == 'initial' for item in inside['checkpoints'])
    result = dict(schema='baseline32k_unsloth_GRPO_reference_interrupted_readout_v1',
                  passed=True, training_passed=False, qualification='PARTIAL60_COMPLETED_STEPS_EXTERNAL_REBOOT_NO_TERMINAL_MODEL',
                  created_UTC=datetime.now(timezone.utc).isoformat(), evidence=dict(worker=worker_ref, recovery=recovery_ref,
                      reconstructed_queue_receipt=receipt_ref, job=job_ref, launch=launch_ref, durable_worker=inside_ref,
                      accounting_audit=accounting_ref, consumer_log=log_ref, telemetry=telemetry_ref),
                  interruption=dict(prior_boot_id=recovery['prior_boot_id'], current_boot_id=recovery['current_boot_id'],
                      old_controller_missing=True, worker_closed=False, original_controller_completion_missing=True,
                      exact_process_exit_code=None, exact_shutdown_time=None, exact_interrupted_whole_job_seconds=None,
                      recorded_restored_container_exit_codes=[item['State']['ExitCode'] for item in recovery['owned_containers_terminal'].values()],
                      cause=recovery['shutdown_cause']),
                  baseline=dict(model='official E2B BF16', context_cap=inside['default_max_context'],
                      prompt_length=inside['maximum_prompt_length'], LoRA_rank=32, configured_steps=100,
                      compute_GPUs=[2], reserved_GPUs=list(range(6)), actual_context_saturated32K=False,
                      effective_args=inside['effective_GRPOConfig_after_trainer']),
                  completed_step_measurements=dict(completed_optimizer_callbacks=count, per_step=curve,
                      step_wall_distribution=summary([row['wall_seconds'] for row in steps]),
                      sum_completed_step_wall_seconds=elapsed, completed_steps_per_second=count/elapsed,
                      first_completed_step_started_UTC=steps[0]['started_UTC'], last_completed_step_closed_UTC=steps[-1]['closed_UTC'],
                      scope='Sum of persisted completed callback monotonic intervals. Excludes setup, gaps between callbacks and unpersisted/incomplete work afterstep60; not uninterrupted whole-job or full100 performance.'),
                  tokens=dict(active_learner_completion_mask_tokens=active, learner_prompt_mask_tokens=prompts,
                      active_learner_mask_tokens_per_completed_step_second=active/elapsed,
                      generated_unfiltered_output_slots=slots, generated_slots_per_completed_step_second=slots/elapsed,
                      true_generated_useful_tokens=None,
                      scope='Learner tokens are actual invocation mask sums and include reused rollout samples; generated shape slots include EOS/padding/early-finished rows. These are different numerators. No source-proven unique deliveredtoken/second or FLOP count.'),
                  learning=dict(verified_genuine_update_lower_bound=verified,
                      audited_steps=[row['step'] for row in steps if row['parameter_audit_performed']],
                      unknown_parameter_update_coverage=sum(row['genuine_effective_update'] is None for row in steps),
                      nonzero_policy_signal_steps=sum(row['actual_nonzero_GRPO_signal'] is True for row in steps),
                      within_group_variance_component_counts=varied,
                      zero_population_std_groups=sum(group['population_std'] == 0 for group in groups),
                      stdout_learning_curve=trainer_logs(raw_log),
                      terminal_adapter_available=False, final_post_training_verifier_available=False,
                      broader_convergence=None, initial_probe=inside['heldout'],
                      scope='Actual components/advantages and auditeddelta prove some genuinelearning. Reward variation from CPU timing/random matrix cases is not stable taskimprovement; no afterprobe/terminal trainedweights or time-to-equivalent-quality. Native loggedgradnorm and callback auditnorm have different source/clip scopes.'),
                  retained_host_phase_envelopes=phases,
                  phase_scope='Inclusive nested host-call sums; rollout contains generation/rewards/reference scores and loss can internallybackward. Do not add phases as a partition or infer CUDA-active time.',
                  board_telemetry=telemetry(raw_telemetry, launch['uuids'], steps[0]['started_UTC'], steps[-1]['closed_UTC']),
                  checkpoints=dict(initial_metadata=inside['checkpoints'], terminal_adapter_or_optimizer_state_available=False,
                      exact_resume_step60_possible=False, tensor_payloads_read=0,
                      scope='Only initial hashes/config/seed/RNG were retained; no terminal step60 adapter/optimizer/grad/sampler state. No resume60 or synthesized trainedstate.'),
                  useful_MFU=None, DRAM_byte_bandwidth=None, qualified_PCIe_byte_bandwidth=None,
                  sustained600_MFU_qualified=False, full100_rate=None, numerical_qualification=False,
                  pilot_training_quality_qualification=False, broader_convergence_qualification=False,
                  checks=dict(recovery_and_original_worker_hash_join=True, actual_pinned_worker_source_join=True,
                      completed_step_order_and_returned_host_calls=True, two_loss_rows_per_completed_step=True,
                      reward_components_totals_variance_recomputed=True, audited_genuine_update_recomputed=True),
                  reader=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      seconds=time.monotonic()-began, CPU=45, framework_GPU_Docker_tensor_payload_calls=0,
                      AP_queue_environment_Git_changes=0))
    raw = json.dumps(result, indent=2, allow_nan=False)+'\n'
    assert len(raw.encode()) <= 512*2**10
    with OUTPUT.open('x') as file:
        file.write(raw)
    print(json.dumps(dict(passed=True, completed_steps=count, completed_step_seconds=elapsed,
                          active_learner_mask_tokens=active, genuine_update_lower_bound=verified,
                          log_rows=result['learning']['stdout_learning_curve']['count'], receipt=str(OUTPUT),
                          bytes=len(raw.encode()), sha256=hashlib.sha256(raw.encode()).hexdigest())))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--read', action='store_true')
    if parser.parse_args().read:
        run()
    else:
        print('{"default_off":true,"GPU_framework_Docker_tensor_payload_calls":0}')
