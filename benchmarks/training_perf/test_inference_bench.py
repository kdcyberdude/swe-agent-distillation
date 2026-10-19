import pytest
import json
from types import SimpleNamespace

from benchmarks.training_perf.inference_bench import MODELS, ROOT, aggregate_replicas, chat_prompt, serialize, summarize
from benchmarks.training_perf import inference_bench as bench


def reply(tokens=5, **updates):
    metrics = dict(is_corrupted=False, scheduled_ts=10, first_token_ts=12,
                   last_token_ts=14, first_token_latency=3, num_preemptions=0)
    metrics.update(updates)
    return dict(token_ids=list(range(tokens)), metrics=metrics)


def test_decode_excludes_first_token_and_prefill_excludes_queue():
    result = summarize([reply()], 5)
    assert result["median_decode_tokens_per_second"] == 2
    assert result["median_prefill_seconds"] == 2
    assert result["median_ttft_seconds"] == 3
    assert result["output_tokens_per_second"] == 1


def test_throughput_counts_all_requests():
    result = summarize([reply(), reply(tokens=9, num_preemptions=2)], 7)
    assert result["output_tokens_per_second"] == 2
    assert result["preemptions"] == 2


def test_quality_recording_accepts_absent_optional_timing_metrics():
    output = SimpleNamespace(metrics=None, outputs=[SimpleNamespace(
        token_ids=[1, 2], text="answer", finish_reason="stop", logprobs=None)])
    result = serialize(output)
    assert result["token_ids"] == [1, 2] and result["text"] == "answer"
    assert result["metrics"] is None


def test_three_large_replicas_preserve_exact_global_work_and_prompt_ids(monkeypatch):
    monkeypatch.setattr(bench, "make_prompts", lambda _, length, count:
                        [{"prompt_token_ids": [length, i]} for i in range(count)])
    control = bench.case_scenarios("large-dp3-control")
    replicas = bench.case_scenarios("large-dp3-replica")
    for (name, length, count, generated), (_, _, local_count, local_generated) in zip(control, replicas):
        shards = [bench.case_prompts(None, length, local_count, "large-dp3-replica", i) for i in range(3)]
        expected = bench.case_prompts(None, length, count, "large-dp3-control", 0)
        assert sorted(p["prompt_token_ids"] for shard in shards for p in shard) == [p["prompt_token_ids"] for p in expected]
        assert sum(map(len, shards)) == count and generated == local_generated == 128
    assert bench.case_scenarios("standard") == bench.SCENARIOS


@pytest.mark.parametrize("outputs,wall", [([], 1), ([reply()], 0),
    ([reply(is_corrupted=True)], 1), ([reply(last_token_ts=12)], 1)])
def test_invalid_samples_cannot_be_reported_as_speed(outputs, wall):
    with pytest.raises(ValueError):
        summarize(outputs, wall)


def test_cluster_throughput_uses_actual_makespan(tmp_path):
    directories = [tmp_path / str(i) for i in range(6)]
    for index, directory in enumerate(directories):
        directory.mkdir()
        (directory / "short.0.json").write_text(json.dumps({
            "started_monotonic": 10 + index * .1, "finished_monotonic": 12 + index,
            "output_tokens": 128}))
    row = aggregate_replicas(directories)[0]
    assert row["cluster_wall_seconds"] == 7
    assert row["cluster_tokens_per_second"] == pytest.approx(768 / 7)


@pytest.mark.parametrize("model", MODELS)
def test_local_chat_templates_return_vllm_token_lists(model):
    if not (ROOT / "models" / model / "tokenizer_config.json").exists():
        pytest.skip("Local checkpoint tokenizer is not downloaded")
    transformers = pytest.importorskip("transformers")
    tokenizer = transformers.AutoTokenizer.from_pretrained(ROOT / "models" / model, local_files_only=True)
    prompt = chat_prompt(tokenizer, "Compute 17 * 23.")
    assert isinstance(prompt["prompt_token_ids"], list)
    assert prompt["prompt_token_ids"] and all(type(i) is int for i in prompt["prompt_token_ids"])
