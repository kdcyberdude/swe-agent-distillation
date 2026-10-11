"""CPU closure of the actual six-rank native GRPO selected-head capacity probe."""
import hashlib
import json
import os
import resource
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-selected-head-capacity-v2'
OUTPUT = HERE / 'baseline32k-large-grpo-cycle-capacity-closed-v2.json'


def record(path):
    path = Path(path).resolve()
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(path=str(path), sha256=digest)


def main():
    assert sorted(os.sched_getaffinity(0)) == [45] and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    read = lambda path: json.loads(path.read_text())
    receipt, launch, job = (read(JOB / name) for name in ('receipt.json', 'launch.json', 'job.json'))
    summary = read(JOB / 'worker/summary.json')
    assert receipt['exit_code'] == 0 and not receipt['timed_out'] and receipt['gpus'] == list(range(6))
    assert summary['passed'] and summary['completed_ranks'] == 6 and summary['learner_capacity_only']
    expanded = [part.replace('{output}', str(JOB / 'worker')) for part in job['command']]
    assert launch['source_sha256'] == job['source_sha256'] and launch['command'] == receipt['command'] == expanded
    archive = {}
    for source, expected in launch['source_sha256'].items():
        retained = JOB / 'sources' / expected
        assert record(retained)['sha256'] == expected, source
        archive[source] = expected
    ranks = []
    for rank, tokens in enumerate((32140, 32101, 32212, 32142, 32078, 32157)):
        path = JOB / 'worker' / f'rank{rank}.result.json'
        value = read(path)
        assert value['rank'] == rank and value['actual_input_tokens'] == tokens
        assert value['full60'] and value['groups'] == 15 and value['windows'] == 30
        assert value['stable_trainable_tensors'] == value['trainable_group_parameter_objects'] == 220
        assert value['all220_LoRA_gradients'] and value['complete_group_autograd'] and value['cleanup_complete']
        assert value['optimizer_steps'] == value['complete_cycles'] == 0
        assert value['original_adapter_sha256'] == value['postupdate_adapter_sha256']
        assert value['attention_calls']['backward'] == {'local': 50, 'global': 10}
        retire = value['raw_retire_receipts']
        assert len(retire) == 30 and all(len(window) == 4 for window in retire)
        assert all(item['input_ready'] and item['consumers_complete'] and item['storage_retired']
                   for window in retire for item in window)
        assert not any(value[name] for name in ('numerical_qualified', 'pilot_quality_qualified', 'broader_quality_qualified'))
        ranks.append(dict(rank=rank, result=record(path), input_tokens=tokens,
                          selected_positions=value['supervised_tokens'], all220_finite_adapter_gradients=True,
                          full60_forward_backward=True, completed_raw_retire_windows=30,
                          adapter_sha256=value['original_adapter_sha256'], optimizer_steps=0, complete_cycles=0,
                          reserved_future_moment_bytes=value['moment_reservation_bytes'],
                          unit_selected_score_VJP_seconds=value['step_seconds']))
    assert len({r['adapter_sha256'] for r in ranks}) == 1
    result = dict(schema='baseline32k_large_grpo_native_selected_head_capacity_closure_v1',
                  refreshed_utc=datetime.now(timezone.utc).isoformat(), status='ACTUAL_CAPACITY_CHECK_CLOSED',
                  readout_source=record(__file__), receipt=record(JOB / 'receipt.json'),
                  summary=record(JOB / 'worker/summary.json'), launch=record(JOB / 'launch.json'),
                  archived_source_count=len(archive), all_retained_source_hashes_match=True,
                  rank_results=ranks, combined_token_cap=32768,
                  scope='Natural long SFT documents; original GRPO BF16 head and BF16 softcap followed by FP32 logsoftmax; unit selected-score incoming gradient. Capacity only.',
                  gradient_average=dict(parameters=220, gpu_only=True, divisor=6,
                      copied_loss_world_size_scale_field_is_not_an_objective_witness=True),
                  original_rewards_q_and_clipped_GRPO_objective_exercised=False,
                  optimizer_steps=0, complete_cycles=0, MFU=None, physical_bandwidth=None,
                  numerical_qualified=False, pilot_training_quality_qualified=False,
                  broader_quality_qualified=False, complete_cycle_qualified=False,
                  CPU_resources=dict(affinity=[45], math_threads=1,
                      peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                      GPU_HTTP_Docker_framework_calls=0))
    with OUTPUT.open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print(json.dumps(record(OUTPUT)))


if __name__ == '__main__':
    main()
