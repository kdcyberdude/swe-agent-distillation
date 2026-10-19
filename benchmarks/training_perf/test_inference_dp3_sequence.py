import json

import pytest

from benchmarks.training_perf.inference_dp3_sequence import compare_global


def prepared(tmp_path):
    control = tmp_path / "control"
    replicas = [tmp_path / str(i) for i in range(3)]
    for index, directory in enumerate([control, *replicas]):
        directory.mkdir()
        (directory / "provenance.json").write_text(json.dumps({
            "weights": [], "model_config_sha256": "same", "versions": {},
            "config": {"dtype": "bfloat16", "pipeline_parallel_size": 6 if index == 0 else 1}}))
        for name, count in (("short", 3), ("batch", 6), ("long", 3)):
            ids = list(range(count)) if index == 0 else list(range(index - 1, count, 3))
            (directory / f"{name}.prompts.json").write_text(json.dumps([{"prompt_token_ids": [i]} for i in ids]))
            for repeat in range(3):
                sample = dict(preemptions=0, output_tokens=len(ids) * 128,
                              output_tokens_per_second=len(ids) * 128 / 6,
                              started_monotonic=10, finished_monotonic=16 if index == 0 else 12)
                (directory / f"{name}.{repeat}.json").write_text(json.dumps(sample))
    return control, replicas


def test_global_comparison_uses_same_work_and_actual_shared_makespan(tmp_path):
    control, replicas = prepared(tmp_path)
    result = compare_global(control, replicas)
    assert [r["global_concurrency"] for r in result] == [3, 6, 3]
    assert all(r["speedup"] == 3 for r in result)


def test_changed_prompt_cannot_masquerade_as_a_replication_speedup(tmp_path):
    control, replicas = prepared(tmp_path)
    (replicas[0] / "batch.prompts.json").write_text('[{"prompt_token_ids": [99]}]')
    with pytest.raises(ValueError, match="Global prompt"):
        compare_global(control, replicas)
