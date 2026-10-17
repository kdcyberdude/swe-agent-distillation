import json

import pytest

from benchmarks.training_perf import inference_qwen_quality as quality
from benchmarks.training_perf.inference_bench import sha
from benchmarks.training_perf.inference_qwen_fp8_tiles import tile


def test_shards_cover_original_indices_and_sampling_keeps_thinking_allowance():
    spec = {"datasets": [{"name": "gsm8k"}], "shards": 6}
    selections = [quality.selected(spec, "gsm8k", 1319, i) for i in range(6)]
    assert sorted(i for shard in selections for i in shard) == list(range(1319))
    for n in (1024, 26624, 31488):
        policy = quality.sampling(42, n)
        assert policy["max_tokens"] == min(8192, 32768 - n)
        assert policy["temperature"] == 1 and policy["top_p"] == .95 and policy["top_k"] == 20
        assert "ignore_eos" not in policy and "min_tokens" not in policy
    with pytest.raises(ValueError, match="preregistered"):
        quality.sampling(44, 1024)


def test_qwen_quality_rejects_paired_loss_despite_equal_totals_and_checks_effective_switch(tmp_path, monkeypatch):
    directory = tmp_path / "generation"
    directory.mkdir()
    spec_path = tmp_path / "spec.json"
    spec = dict(qwen={"model": "/original"}, seeds=[42, 43], shards=1,
        datasets=[{"name": "gsm8k"}, {"name": "humaneval"}], generation_outputs=[str(directory)], docker_image="pinned")
    spec_path.write_text(json.dumps(spec))
    (directory / "completion.json").write_text(json.dumps(dict(completed=True, spec_sha256=sha(spec_path))))
    (directory / "provenance.json").write_text(json.dumps(dict(config=quality.settings(spec),
        chat_template_kwargs=dict(quality.CHAT_TEMPLATE_KWARGS),
        spec_sha256=sha(spec_path), versions={"vllm": "same"})))
    rows, requests, batches = [], [], []
    for seed in (42, 43):
        for variant in ("stock", "tuned"):
            batches.append(dict(variant=variant, effective_selector=[dict(enabled=variant == "tuned",
                worker_class="QwenFp8TileWorker", actual_m1_down_tile=tile(16 if variant == "tuned" else 64, 32 if variant == "tuned" else 128)) for _ in range(6)]))
            for kind, count in (("gsm8k", 2), ("humaneval", 1)):
                for index in range(count):
                    key = dict(seed=seed, variant=variant, dataset=kind, index=index)
                    text = "def f():\n    return 1\n" if kind == "humaneval" else f"#### {1 if (variant == 'stock') == (index == 0) else 0}"
                    rows.append(dict(**key, text=text, token_ids=[index], thinking_closed=True, finish_reason="stop"))
                    requests.append(dict(**key, prompt_token_ids=[1, 2], sampling_parameters=quality.sampling(seed, 2)))
    for name, items in (("outputs", rows), ("requests", requests), ("batches", batches)):
        (directory / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in items))
    monkeypatch.setattr(quality, "datasets", lambda _: {"gsm8k": [{"answer": "#### 1"}] * 2,
        "humaneval": [{"entry_point": "f", "prompt": "def f():\n"}]})
    calls = []
    monkeypatch.setattr(quality, "sandbox", lambda *args: calls.append(args) is None)
    from types import SimpleNamespace
    args = SimpleNamespace(spec=spec_path, output=tmp_path / "grade")
    quality.grade(args, spec)
    result = json.loads((args.output / "summary.json").read_text())
    assert not result["paired_no_regression_on_this_corpus"]
    assert result["native_correct_candidate_incorrect"] == [[42, "gsm8k", 0], [43, "gsm8k", 0]]
    assert len(calls) == 1
    batches[0]["effective_selector"][0]["enabled"] = True
    (directory / "batches.jsonl").write_text("".join(json.dumps(r) + "\n" for r in batches))
    with pytest.raises(ValueError, match="effectively switch"):
        quality.grade(SimpleNamespace(spec=spec_path, output=tmp_path / "bad"), spec)
