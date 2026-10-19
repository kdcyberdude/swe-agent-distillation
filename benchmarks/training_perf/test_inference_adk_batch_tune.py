import pytest

from benchmarks.training_perf.inference_adk_batch_tune import per_rank, select_batches


def test_batch_allocation_uses_conservative_rates_and_respects_global_actor_budget():
    rows = []
    for repeat in range(2):
        for batch in (1, 2, 4):
            values = [dict(passed=True, tokens_per_second=(100 * batch if rank < 3 else 20 + batch))
                      for rank in range(6)]
            # The second repeat exposes an unstable high batch on GPU2.
            if repeat == 1 and batch == 4:
                values[2]['passed'] = False
                values[2]['tokens_per_second'] = 0
            rows.append(dict(batch=batch, per_gpu=values))
    # Caller marks a failed repeat invalid for both phases, as tune() does.
    for row in rows:
        if row['batch'] == 4:
            row['per_gpu'][2]['passed'] = False
    result = select_batches(rows, 12)
    assert sum(result) <= 12
    assert result[:2] == [4, 4]
    assert result[2] < 4


def test_metrics_require_actual_coverage_on_all_six_replicas():
    values = {f'vllm:num_preemptions_total{{engine="{rank}",model_name="fixture"}}': rank for rank in range(6)}
    assert per_rank(values, 'num_preemptions_total') == dict(enumerate(range(6)))
    values.pop(next(iter(values)))
    with pytest.raises(ValueError, match='Missing six-replica'):
        per_rank(values, 'num_preemptions_total')
