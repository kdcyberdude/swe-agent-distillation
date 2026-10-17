from decimal import Decimal
import hashlib
import json
from types import SimpleNamespace

import pytest

from benchmarks.training_perf.inference_quality import code_answer, numeric_answer, prompt
from benchmarks.training_perf import inference_quality as quality


@pytest.mark.parametrize("text,expected", [
    ("work 12\n#### 1,234.00", Decimal("1234")),
    ("#### 17\nCorrection: #### -2.5", Decimal("-2.5")),
    ("The intermediate answer is 19", None),
    ("#### not a number", None),
])
def test_numeric_grading_requires_explicit_final_answer(text, expected):
    assert numeric_answer(text) == expected


@pytest.mark.parametrize("kind,row", [
    ("gsm8k", {"question": "QUESTION", "answer": "PRIVATE_REFERENCE"}),
    ("retrieval", {"question": "QUESTION", "answer": "PRIVATE_REFERENCE"}),
    ("humaneval", {"prompt": "def f():\n", "test": "PRIVATE_REFERENCE",
                   "canonical_solution": "PRIVATE_REFERENCE"}),
])
def test_reference_material_never_enters_model_prompt(kind, row):
    assert "PRIVATE_REFERENCE" not in prompt(kind, row)


def test_code_grading_accepts_full_function_and_completion_body():
    task = {"entry_point": "f", "prompt": "def f():\n"}
    assert code_answer("    return 1\n", task) == "def f():\n    return 1\n"
    assert code_answer("```python\ndef f():\n    return 1\n```", task).startswith("def f():")


def test_topology_candidate_must_preserve_precision_and_unrelated_settings():
    a = {"config": dict(dtype="bfloat16", kv_cache_dtype="auto", tensor_parallel_size=1,
                        pipeline_parallel_size=6, kv_sharing_fast_prefill=False)}
    b = {"config": {**a["config"], "tensor_parallel_size": 2,
                    "pipeline_parallel_size": 3, "disable_custom_all_reduce": True}}
    quality.matched_configurations(a, b, "tp2_nccl")
    b["config"]["kv_cache_dtype"] = "fp8"
    with pytest.raises(ValueError, match="configurations"):
        quality.matched_configurations(a, b, "tp2_nccl")


def test_memory_quality_permits_only_the_declared_worker_without_precision_or_topology_changes():
    a = {"config": dict(dtype="bfloat16", kv_cache_dtype="auto", tensor_parallel_size=1,
                        pipeline_parallel_size=6, kv_sharing_fast_prefill=False)}
    b = {"config": {**a["config"], "worker_cls": "inference_gemma_pp_memory.GemmaPipelineMemoryWorker"}}
    quality.matched_configurations(a, b, "pp_memory")
    b["config"]["kv_cache_dtype"] = "fp8"
    with pytest.raises(ValueError, match="configurations"):
        quality.matched_configurations(a, b, "pp_memory")


def test_native_prefill_quality_keeps_full_dot_topology_and_precision():
    a = {"config": dict(dtype="bfloat16", kv_cache_dtype="auto", tensor_parallel_size=1,
                        pipeline_parallel_size=6, kv_sharing_fast_prefill=False,
                        max_num_batched_tokens=2048)}
    b = {"config": {**a["config"], "max_num_batched_tokens": 512}}
    quality.matched_configurations(a, b, "prefill512")
    b["config"]["tensor_parallel_size"] = 2
    with pytest.raises(ValueError, match="prefill configuration"):
        quality.matched_configurations(a, b, "prefill512")
    b["config"]["tensor_parallel_size"] = 1
    b["config"]["kv_cache_dtype"] = "fp8"
    with pytest.raises(ValueError, match="configurations"):
        quality.matched_configurations(a, b, "prefill512")


@pytest.mark.parametrize("candidate,stages", [("pp3_5090", 3), ("pp2_5090", 2)])
def test_pipeline_quality_preserves_full_matrix_products_and_memory_budget(candidate, stages):
    a = {"config": dict(dtype="bfloat16", kv_cache_dtype="auto", tensor_parallel_size=1,
                        pipeline_parallel_size=6, kv_sharing_fast_prefill=False,
                        gpu_memory_utilization=.8)}
    b = {"config": {**a["config"], "pipeline_parallel_size": stages}}
    quality.matched_configurations(a, b, candidate)
    b["config"]["tensor_parallel_size"] = 2
    with pytest.raises(ValueError, match="topology"):
        quality.matched_configurations(a, b, candidate)
    b["config"]["tensor_parallel_size"] = 1
    b["config"]["gpu_memory_utilization"] = .92
    with pytest.raises(ValueError, match="configurations"):
        quality.matched_configurations(a, b, candidate)


def test_changed_stock_evidence_is_rejected_before_launching_a_model(tmp_path, monkeypatch):
    source = tmp_path / "stock_source"
    (source / "stock-pp6").mkdir(parents=True)
    files = {"completion.json": '{"generation_complete":true}',
             "stock-pp6/provenance.json": '{"datasets":[]}',
             "stock-pp6/requests.jsonl": "{}\n", "stock-pp6/outputs.jsonl": "{}\n"}
    for name, content in files.items():
        (source / name).write_text(content)
    hashes = {name: hashlib.sha256((source / name).read_bytes()).hexdigest() for name in files}
    (source / "stock-pp6/outputs.jsonl").write_text("CHANGED\n")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ",".join(f"GPU-{i}" for i in range(6)))
    monkeypatch.setattr(quality, "baseline_ready", lambda *_: None)
    monkeypatch.setattr(quality, "datasets", lambda *_: {})
    def no_model(*args, **kwargs):
        raise AssertionError("Changed evidence must fail before a model starts")
    monkeypatch.setattr(quality.subprocess, "Popen", no_model)
    spec = dict(model="large", datasets=[], baseline_job="unused", baseline_audit="unused",
                reuse_stock_generation=str(source), reuse_stock_sha256=hashes)
    with pytest.raises(ValueError, match="evidence changed"):
        quality.generate(SimpleNamespace(output=tmp_path / "new_output"), spec)


def test_screen_selection_preserves_original_dataset_indices():
    spec = {"datasets": [{"name": "gsm8k", "indices": [19, 2, 70]}]}
    assert quality.indices(spec, "gsm8k", 100) == [19, 2, 70]
    spec["datasets"][0]["indices"] = [2, 2]
    with pytest.raises(ValueError, match="selection"):
        quality.indices(spec, "gsm8k", 100)


def test_equal_total_accuracy_cannot_hide_a_paired_quality_regression(tmp_path, monkeypatch):
    source = tmp_path / "generation"
    source.mkdir()
    (source / "completion.json").write_text('{"generation_complete": true}')
    runtime = tmp_path / "runtime.json"
    runtime.write_text("{}")
    config = dict(model="unchanged", pipeline_parallel_size=6, kv_sharing_fast_prefill=False)
    for variant, answers in (("stock", [1, 0]), ("mirage", [0, 1])):
        directory = source / f"{variant}-pp6"
        directory.mkdir()
        actual = dict(config)
        if variant == "mirage":
            actual["worker_cls"] = "benchmarks.training_perf.inference_mirage_worker.MirageWorker"
        (directory / "requests.jsonl").write_text('{"prompt_token_ids": [1, 2]}\n')
        (directory / "outputs.jsonl").write_text("".join(json.dumps({
            "dataset": "gsm8k", "index": i, "text": f"#### {answer}"}) + "\n"
            for i, answer in enumerate(answers)))
        (directory / "provenance.json").write_text(json.dumps({"config": actual,
            "weights": [], "model_config_sha256": "same", "versions": {},
            "CUDA_VISIBLE_DEVICES": "same", "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
            "mirage_spec_sha256": hashlib.sha256(b"{}").hexdigest()}))
    monkeypatch.setattr(quality, "datasets", lambda _: {"gsm8k": [{"answer": "#### 1"}] * 2})
    monkeypatch.setattr(quality.signal, "signal", lambda *_: None)
    output = tmp_path / "grade"
    quality.grade(SimpleNamespace(output=output), {"model": "large", "candidate": "mirage",
        "mirage_spec": str(runtime), "generation_output": str(source)})
    result = json.loads((output / "summary.json").read_text())
    assert result["scores"] == {"stock": {"gsm8k": 1}, "mirage": {"gsm8k": 1}}
    assert result["native_correct_candidate_incorrect"] == [["gsm8k", 0]]
    assert not result["paired_no_regression_on_this_corpus"]
