"""Paired Qwen FP8/MTP4/xhigh task quality in one eager engine, two fixed seeds."""
from dataclasses import asdict
import importlib.metadata
import json
import os
from pathlib import Path
import tempfile
import time

from inference_bench import serialize, sha, write
from inference_quality import code_answer, datasets, indices, numeric_answer, prompt, sandbox
from inference_qwen import CHAT_TEMPLATE_KWARGS, engine_config, reasoning_prompt, mtp_delta, validate_reasoning
from inference_qwen_fp8_causal import toggle


def selected(spec, kind, count, shard):
    if not 0 <= shard < spec["shards"]:
        raise ValueError("Invalid frozen quality shard")
    return [i for i in indices(spec, kind, count) if i % spec["shards"] == shard]


def sampling(seed, length):
    if seed not in (42, 43) or not 0 < length < 32768:
        raise ValueError("Use the two preregistered seeds and a prompt fitting32K")
    return dict(temperature=1., top_p=.95, top_k=20, min_p=0., presence_penalty=0.,
                repetition_penalty=1., seed=seed, max_tokens=min(8192, 32768 - length))


def settings(spec):
    result = engine_config(spec["qwen"], 1, 6)
    result.update(enforce_eager=True, async_scheduling=True,
                  worker_cls="inference_qwen_fp8_worker.QwenFp8TileWorker")
    return result


def generate(args, spec):
    if os.environ["CUDA_VISIBLE_DEVICES"].split(",") != spec["gpu_uuids"]:
        raise ValueError("Reserve all six pinned GPUs0–5, excluding6")
    for key in ("prepare_completion", "qualification_contract"):
        if sha(Path(spec["qwen"][key])) != spec["qwen"][f"{key}_sha256"]:
            raise ValueError("Pinned official Qwen prerequisite changed")
    validate_reasoning(spec["qwen"])
    causal = Path(spec["causal_completion"])
    causal_receipt = json.loads(causal.read_text())
    if (sha(causal) != spec["causal_completion_sha256"] or not causal_receipt["paired_frozen_screen_passed"]
            or causal_receipt.get("chat_template_kwargs") != CHAT_TEMPLATE_KWARGS):
        raise ValueError("Require a corrected, completed causal screen with xhigh reasoning")
    if spec["seeds"] != [42, 43]:
        raise ValueError("Keep both declared original-policy sampling seeds")
    data = datasets(spec)
    args.output.mkdir(parents=True, exist_ok=False)
    ipc = Path(tempfile.mkdtemp(prefix="qq15-", dir="/alex/gemma_swe_artifacts"))
    os.environ.update(TMPDIR=str(ipc), VLLM_RPC_BASE_PATH=str(ipc), VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_WORKER_MULTIPROC_METHOD="spawn", GEMMA_QWEN_FP8_TILES_SPEC=spec["tiles_spec"],
        PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MAX_JOBS="1",
        TORCHINDUCTOR_COMPILE_THREADS="1", TOKENIZERS_PARALLELISM="false")
    for key in ("VLLM_CACHE_ROOT", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "FLASHINFER_WORKSPACE_BASE"):
        os.environ[key] = str(args.output / "cache" / key)
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.reasoning import ReasoningParserManager
    config = settings(spec)
    write(args.output / "provenance.json", dict(config=config, source_sha256=sha(Path(__file__)),
        spec_sha256=sha(args.spec), seeds=spec["seeds"], datasets=spec["datasets"],
        chat_template_kwargs=dict(CHAT_TEMPLATE_KWARGS),
        versions={k: importlib.metadata.version(k) for k in ("vllm", "torch", "transformers", "triton")},
        model_config_sha256=sha(Path(config["model"]) / "config.json"),
        shard=args.shard, shards=spec["shards"], ipc=str(ipc),
        scope="One model, stock/tuned kernels per batch with effective RPC selector checks. "
              "Eager/async/MP0, original FP8/MTP4/xhigh/FP32SSM/BF16KV/32K. "
              "Prefix cache disabled in both, matching original cold reference. NaturalEOS <=8192 "
              "within32K. References never enter prompts. Performance qualification is separate."))
    tokenizer = AutoTokenizer.from_pretrained(config["model"], local_files_only=True)
    reasoning_class = ReasoningParserManager.get_reasoning_parser("qwen3")
    llm = LLM(**config)
    calls = 0
    with (args.output / "requests.jsonl").open("w") as requests, (args.output / "outputs.jsonl").open("w") as outputs, (args.output / "batches.jsonl").open("w") as batches:
        for kind, items in data.items():
            selection = selected(spec, kind, len(items), args.shard)
            batch_size = 1 if kind == "retrieval" else 6
            for start in range(0, len(selection), batch_size):
                batch = selection[start:start + batch_size]
                questions = [prompt(kind, items[i]) for i in batch]
                inputs = [{"prompt_token_ids": reasoning_prompt(tokenizer, text)} for text in questions]
                for seed in spec["seeds"]:
                    params = [sampling(seed, len(p["prompt_token_ids"])) for p in inputs]
                    for variant, enabled in (("stock", False), ("tuned", True)):
                        effective = llm.collective_rpc(toggle, args=(enabled,))
                        for index, item, policy in zip(batch, inputs, params, strict=True):
                            requests.write(json.dumps(dict(dataset=kind, index=index, seed=seed,
                                variant=variant, sampling_parameters=policy, **item)) + "\n")
                        requests.flush()
                        before = [asdict(m) for m in llm.get_metrics()]
                        began = time.monotonic()
                        replies = llm.generate(inputs, [SamplingParams(**p) for p in params], use_tqdm=False)
                        after = [asdict(m) for m in llm.get_metrics()]
                        if len(replies) != len(batch):
                            raise ValueError("Missing paired quality reply")
                        for index, question, item, policy, reply in zip(batch, questions, inputs, params, replies, strict=True):
                            row = serialize(reply)
                            if not row["token_ids"] or row["metrics"] is None or row["metrics"]["is_corrupted"]:
                                raise ValueError("Quality needs finite nonempty timed model outputs")
                            raw = tokenizer.decode(row["token_ids"], skip_special_tokens=False)
                            request = ChatCompletionRequest(model="offline-quality-only",
                                messages=[{"role": "user", "content": question}],
                                chat_template_kwargs=dict(CHAT_TEMPLATE_KWARGS))
                            parser = reasoning_class(tokenizer)
                            parser.adjust_initial_state_from_prompt(item["prompt_token_ids"])
                            thought, content = parser.extract_reasoning(raw, request)
                            row.update(dataset=kind, index=index, seed=seed, variant=variant,
                                raw_text=row["text"], raw_decoded=raw, text=content or "",
                                reasoning_content=thought, thinking_closed=content is not None,
                                prompt_tokens=len(item["prompt_token_ids"]), sampling_parameters=policy)
                            outputs.write(json.dumps(row) + "\n")
                            calls += 1
                        outputs.flush()
                        batches.write(json.dumps(dict(dataset=kind, indices=batch, seed=seed, variant=variant,
                            effective_selector=effective, wall_seconds=time.monotonic() - began,
                            mtp=mtp_delta(before, after))) + "\n")
                        batches.flush()
                print(json.dumps(dict(dataset=kind, completed=start + len(batch), selected=len(selection), calls=calls)), flush=True)
    expected = sum(len(selected(spec, kind, len(items), args.shard)) for kind, items in data.items()) * 4
    if calls != expected:
        raise ValueError("Incomplete paired seed/variant coverage")
    write(args.output / "actual_activation_audit.json", llm.collective_rpc(
        "fp8_report", args=(str(args.output / "actual_activation_audit"),)))
    write(args.output / "completion.json", dict(completed=True, promoted=False, calls=calls,
        shard=args.shard, shards=spec["shards"], spec_sha256=sha(args.spec)))


def grade(args, spec):
    data = datasets(spec)
    records, requests = {}, {}
    versions = None
    for directory in map(Path, spec["generation_outputs"]):
        complete = json.loads((directory / "completion.json").read_text())
        if not complete["completed"] or complete["spec_sha256"] != sha(args.spec):
            raise ValueError("Incomplete or unmatched generation shard")
        provenance = json.loads((directory / "provenance.json").read_text())
        if provenance["config"] != settings(spec) or provenance["spec_sha256"] != sha(args.spec):
            raise ValueError("Unmatched model or decoding configuration")
        if provenance["chat_template_kwargs"] != CHAT_TEMPLATE_KWARGS:
            raise ValueError("Unmatched xhigh reasoning configuration")
        if versions is not None and versions != provenance["versions"]:
            raise ValueError("Software versions changed between shards")
        versions = provenance["versions"]
        for line in (directory / "requests.jsonl").read_text().splitlines():
            row = json.loads(line)
            key = row["variant"], row["seed"], row["dataset"], row["index"]
            if key in requests:
                raise ValueError("Duplicate quality request")
            if row["sampling_parameters"] != sampling(row["seed"], len(row["prompt_token_ids"])):
                raise ValueError("Sampling policy or output allowance changed")
            requests[key] = row["prompt_token_ids"]
        for line in (directory / "batches.jsonl").read_text().splitlines():
            row = json.loads(line)
            enabled = row["variant"] == "tuned"
            switches = row["effective_selector"]
            if (len(switches) != 6 or any(r["enabled"] != enabled or r["worker_class"] != "QwenFp8TileWorker" for r in switches)
                    or any((r["actual_m1_down_tile"]["BLOCK_SIZE_M"] == 64) == enabled for r in switches)):
                raise ValueError("Native/tuned selector did not effectively switch on every GPU")
        for line in (directory / "outputs.jsonl").read_text().splitlines():
            row = json.loads(line)
            key = row["variant"], row["seed"], row["dataset"], row["index"]
            if key in records:
                raise ValueError("Duplicate quality output")
            records[key] = row
    expected = {(variant, seed, kind, index) for variant in ("stock", "tuned") for seed in spec["seeds"]
                for kind, items in data.items() for index in indices(spec, kind, len(items))}
    if records.keys() != expected:
        raise ValueError("Missing full paired corpus/seed/variant coverage")
    if requests.keys() != expected:
        raise ValueError("Missing paired requests")
    for variant, seed, kind, index in expected:
        if variant == "stock" and requests["stock", seed, kind, index] != requests["tuned", seed, kind, index]:
            raise ValueError("Stock/tuned prompt tokens differ")
    args.output.mkdir(parents=True, exist_ok=False)
    scores, memo = {}, {}
    with (args.output / "outcomes.jsonl").open("w") as output:
        for key, row in sorted(records.items()):
            variant, seed, kind, index = key
            task = data[kind][index]
            if kind in ("gsm8k", "retrieval"):
                answer = numeric_answer(row["text"])
                passed = answer is not None and answer == numeric_answer(task["answer"])
            else:
                code = code_answer(row["text"], task)
                identity = (index, code)
                if identity not in memo:
                    memo[identity] = sandbox(code, task, spec["docker_image"])
                passed = memo[identity]
            scores[key] = bool(passed)
            output.write(json.dumps(dict(variant=variant, seed=seed, dataset=kind, index=index,
                passed=bool(passed), thinking_closed=row["thinking_closed"], finish_reason=row["finish_reason"])) + "\n")
            output.flush()
    losses = [(seed, kind, index) for variant, seed, kind, index in expected if variant == "stock"
              and scores["stock", seed, kind, index] and not scores["tuned", seed, kind, index]]
    write(args.output / "summary.json", dict(
        scores={str(seed): {v: {kind: sum(value for (variant, s, k, _), value in scores.items()
            if variant == v and s == seed and k == kind) for kind in data} for v in ("stock", "tuned")} for seed in spec["seeds"]},
        counts={k: len(indices(spec, k, len(v))) for k,v in data.items()},
        native_correct_candidate_incorrect=sorted(losses), paired_no_regression_on_this_corpus=not losses,
        token_identical_pairs=sum(records["stock", seed, kind, i]["token_ids"] == records["tuned", seed, kind, i]["token_ids"]
            for _, seed, kind, i in expected if _ == "stock"),
        unique_sandboxed_programs=len(memo), promoted=False,
        scope="Independent stock/tuned outputs, both original-policy seeds. Final content only is graded; "
              "reasoning/raw IDs retained. Identical code for the same task shares one sandbox result. "
              "Zero paired loss required; no universal-quality or production-mode claim."))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "grade"))
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    {"generate": generate, "grade": grade}[args.action](args, json.loads(args.spec.read_text()))
