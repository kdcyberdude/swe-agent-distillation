import threading
import time

import pytest

from benchmarks.training_perf.inference_adk_metrics import parse_metrics, wait_for_samples


def test_metric_samples_preserve_labels_histogram_counts_and_scientific_notation():
    rows = parse_metrics('''# HELP vllm:request_prefill_time_seconds histogram
vllm:request_prefill_time_seconds_sum{model_name="original"} 1.2e+01
vllm:request_prefill_time_seconds_count{model_name="original"} 2
vllm:prompt_tokens_total{model_name="other"} 9
process_cpu_seconds_total 4
''')
    assert rows == {
        'vllm:request_prefill_time_seconds_sum{model_name="original"}': 12,
        'vllm:request_prefill_time_seconds_count{model_name="original"}': 2,
        'vllm:prompt_tokens_total{model_name="other"}': 9}


def test_clock_waits_for_all_boards_and_a_complete_successful_server_sample(tmp_path):
    (tmp_path / 'boards.csv').write_text('uuid\ngpu0\n')
    (tmp_path / 'server_metrics.jsonl').write_text('{"metrics":{}}\n')
    with pytest.raises(RuntimeError, match='every GPU'):
        wait_for_samples(tmp_path, ['gpu0', 'gpu1'], timeout=.01)
    def finish_initial_sampling():
        time.sleep(.03)
        (tmp_path / 'boards.csv').write_text('uuid\ngpu0\ngpu1\n')
    thread = threading.Thread(target=finish_initial_sampling)
    thread.start()
    wait_for_samples(tmp_path, ['gpu0', 'gpu1'], timeout=1)
    thread.join()
