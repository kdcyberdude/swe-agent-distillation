"""Bounded single-GPU rank32 E4B pilot; NLL is a training diagnostic only.

Inputs must be admitted, pretokenized public teacher windows. The frozen BF16
base is dequantized from the exact official CT checkpoint, never merged/exported.
"""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import time

BASE = Path("/alex/gemma_swe_artifacts/models/gemma-4-e4b-it-qat-w4a16-ct")
TARGETS = r"model\.language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)"
PROTOCOL = "mini-bash-to-adk-v1"
SERIALIZATION = "adk-native-prefix-v2"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_paths(train, validation, output):
    train, validation, output = (Path(p).resolve() for p in (train, validation, output))
    if train == validation or any(p == output or output in p.parents for p in (train, validation)):
        raise ValueError("input/output paths overlap")
    return train, validation, output


def read_rows(path):
    rows = []
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        ids, start, source = row.get("input_ids"), row.get("loss_start"), row.get("source", {})
        valid = (isinstance(ids, list) and 2 <= len(ids) <= 32768
                 and all(type(token) is int and token >= 0 for token in ids)
                 and type(start) is int and 0 < start < len(ids)
                 and type(row.get("token_count")) is int and row["token_count"] == len(ids)
                 and type(row.get("target_tokens")) is int and row["target_tokens"] == len(ids) - start
                 and row.get("serialization_version") == SERIALIZATION
                 and isinstance(source, dict)
                 and all(isinstance(source.get(key), str) and source[key].strip()
                         for key in ("repo", "instance_id", "record_id"))
                 and source.get("protocol_conversion_version") == PROTOCOL
                 and source.get("verification") == "publisher_resolved_not_locally_replayed")
        if not valid:
            raise ValueError(f"invalid tokens, mask, or source at {path}:{number}")
        rows.append(row)
    if not rows:
        raise ValueError(f"empty cohort: {path}")
    return rows


def load_cohorts(train, validation, output, smoke_max_tokens=0):
    train, validation, _ = check_paths(train, validation, output)
    cohorts = [read_rows(train), read_rows(validation)]
    repos = [{r["source"]["repo"].strip().lower().removesuffix(".git").rstrip("/") for r in rows}
             for rows in cohorts]
    tasks = [{r["source"]["instance_id"].strip().lower() for r in rows} for rows in cohorts]
    if repos[0] & repos[1] or tasks[0] & tasks[1]:
        raise ValueError("train/validation repository or task overlap")
    summary = {}
    for index, name in enumerate(("train", "validation")):
        original = cohorts[index]
        selected = [r for r in original if not smoke_max_tokens or r["token_count"] <= smoke_max_tokens]
        if not selected:
            raise ValueError(f"empty selected cohort: {name}")
        summary[name] = {"rows": len(selected), "excluded_smoke_rows": len(original) - len(selected),
                         "input_tokens": sum(r["token_count"] for r in selected),
                         "target_tokens": sum(r["target_tokens"] for r in selected),
                         "max_tokens": max(r["token_count"] for r in selected),
                         "repositories": sorted({r["source"]["repo"].strip().lower().removesuffix(".git").rstrip("/")
                                                 for r in selected}),
                         "tasks": sorted({r["source"]["instance_id"].strip().lower() for r in selected})}
        cohorts[index] = selected
    return *cohorts, summary


def masked_loss_sum(model, row, device):
    import torch
    ids = torch.tensor([row["input_ids"]], dtype=torch.long, device=device)
    count = row["target_tokens"]
    # Last N of L-1 positions predict exactly ids[S:L]; Gemma applies softcap.
    logits = model(input_ids=ids[:, :-1], logits_to_keep=count, use_cache=False).logits
    if logits.shape[:2] != (1, count):
        raise ValueError("model did not return exactly the supervised logits")
    loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                                              ids[:, row["loss_start"]:].reshape(-1), reduction="sum")
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite masked loss")
    return loss


def backward_batch(model, rows, device, on_window=None):
    targets, total = sum(r["target_tokens"] for r in rows), 0.0
    for row in rows:
        loss = masked_loss_sum(model, row, device)
        (loss / targets).backward()
        total += loss.detach().item()
        if on_window is not None:
            on_window(row)
    return {"nll": total / targets, "target_tokens": targets,
            "input_tokens": sum(r["token_count"] for r in rows), "rows": len(rows)}


def evaluate(model, rows, device):
    import torch
    training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            total = sum(masked_loss_sum(model, row, device).item() for row in rows)
        targets = sum(r["target_tokens"] for r in rows)
        return {"nll": total / targets, "target_tokens": targets,
                "input_tokens": sum(r["token_count"] for r in rows), "rows": len(rows)}
    finally:
        model.train(training)


def load_model(base, config):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import CompressedTensorsConfig, Gemma4ForConditionalGeneration
    quantization = CompressedTensorsConfig.from_dict({**config["quantization_config"], "dequantize": True})
    model = Gemma4ForConditionalGeneration.from_pretrained(
        base, quantization_config=quantization, device_map={"": "cpu"}, dtype=torch.bfloat16,
        attn_implementation="sdpa", local_files_only=True)
    model.requires_grad_(False)
    matched = [name for name, _ in model.named_modules() if re.fullmatch(TARGETS, name)]
    text = config["text_config"]
    if len(matched) != text["num_hidden_layers"] * 2 - text.get("num_kv_shared_layers", 0):
        raise ValueError("unexpected text q/v adapter targets")
    model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0,
                                           target_modules=TARGETS, bias="none", task_type="CAUSAL_LM"))
    model.config.use_cache = model.config.get_text_config().use_cache = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if any(p.requires_grad != (".lora_" in name) for name, p in model.named_parameters()):
        raise ValueError("base must be frozen and only LoRA parameters trainable")
    return model.to("cuda:0"), matched


def run(args):
    train_path, validation_path, output = check_paths(args.train, args.validation, args.output)
    base = args.base.resolve()
    if base != BASE.resolve() or base == output or base in output.parents or output in base.parents:
        raise ValueError("requires exact official CT base and nonoverlapping output")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("output must be empty; retain previous pilot evidence")
    started = time.monotonic()
    manifest = {"status": "running", "diagnostic_only": True, "base": str(base), "seed": 7,
                "pilot_mode": "short_context_smoke" if args.smoke_max_tokens else "full_context_pilot",
                "max_context": 32768, "arguments": {k: str(v) if isinstance(v, Path) else v
                                                  for k, v in vars(args).items()},
                "optimizer_steps": 0, "train_input_tokens": 0, "train_target_tokens": 0,
                "token_counter_scope": "completed_backward_windows",
                "adapter_checkpoint": None, "protocol_conversion_version": PROTOCOL,
                "serialization_version": SERIALIZATION}

    def emit(event, **fields):
        elapsed = time.monotonic() - started
        with (output / "events.jsonl").open("a") as stream:
            stream.write(json.dumps({"event": event, "elapsed_seconds": elapsed, **fields}) + "\n")
        manifest["elapsed_seconds"] = elapsed
        temporary = output / "manifest.json.tmp"
        temporary.write_text(json.dumps(manifest, indent=2) + "\n")
        temporary.replace(output / "manifest.json")

    def expired(signum, frame):
        raise TimeoutError("pilot wall-clock budget exhausted")

    def record_window(row):
        manifest["train_input_tokens"] += row["token_count"]
        manifest["train_target_tokens"] += row["target_tokens"]
        emit("backward_window", pending_step=manifest["optimizer_steps"] + 1,
             input_tokens=row["token_count"], target_tokens=row["target_tokens"],
             record_id=row["source"]["record_id"])

    previous_handler = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, args.max_seconds)
    try:
        emit("started")
        manifest["sha256"] = {"train": sha256(train_path), "validation": sha256(validation_path),
                              "model_config": sha256(base / "config.json"), "source": sha256(__file__)}
        train, validation, manifest["cohorts"] = load_cohorts(
            train_path, validation_path, output, args.smoke_max_tokens)
        config = json.loads((base / "config.json").read_text())
        if config["model_type"] != "gemma4" or config["quantization_config"]["quant_method"] != "compressed-tensors":
            raise ValueError("unexpected checkpoint configuration")
        if any(max(r["input_ids"]) >= config["text_config"]["vocab_size"] for r in train + validation):
            raise ValueError("token outside model vocabulary")
        import torch
        if not re.fullmatch(r"GPU-[A-Za-z0-9-]+", os.environ.get("CUDA_VISIBLE_DEVICES", "")) or torch.cuda.device_count() != 1:
            raise ValueError("requires exactly one launcher-assigned GPU UUID")
        manifest["versions"] = {package: version(package) for package in
                                ("torch", "transformers", "peft", "compressed-tensors")}
        manifest["cuda_visible_devices"] = os.environ["CUDA_VISIBLE_DEVICES"]
        manifest["recipe"] = {"rank": 32, "alpha": 64, "lr": 1e-4, "weight_decay": 0.0,
                              "effective_batch": args.effective_batch, "dequantize": True,
                              "dtype": "bfloat16", "attention": "sdpa", "targets": TARGETS}
        torch.manual_seed(7)
        randomizer = random.Random(7)
        emit("loading_model")
        model, manifest["adapter_targets"] = load_model(base, config)
        parameters = [p for p in model.parameters() if p.requires_grad]
        manifest["trainable_parameters"] = sum(p.numel() for p in parameters)
        optimizer = torch.optim.AdamW(parameters, lr=1e-4, weight_decay=0.0)
        manifest["validation_initial"] = evaluate(model, validation, "cuda:0")
        emit("validation_initial", **manifest["validation_initial"])
        model.train()
        while manifest["optimizer_steps"] < args.max_steps:
            order = list(range(len(train)))
            randomizer.shuffle(order)
            for begin in range(0, len(order), args.effective_batch):
                batch = [train[i] for i in order[begin:begin + args.effective_batch]]
                optimizer.zero_grad(set_to_none=True)
                result = backward_batch(model, batch, "cuda:0", on_window=record_window)
                norm = torch.nn.utils.clip_grad_norm_(parameters, float("inf"), error_if_nonfinite=True).item()
                if norm <= 0 or any(p.grad is not None for p in model.parameters() if not p.requires_grad):
                    raise FloatingPointError("zero adapter gradient or frozen base gradient")
                optimizer.step()
                if any(not torch.isfinite(p).all() for p in parameters):
                    raise FloatingPointError("nonfinite adapter parameters")
                manifest["optimizer_steps"] += 1
                emit("optimizer_step", step=manifest["optimizer_steps"], grad_norm=norm, finite=True, **result)
                if manifest["optimizer_steps"] == args.max_steps:
                    break
        manifest["validation_final"] = evaluate(model, validation, "cuda:0")
        emit("validation_final", **manifest["validation_final"])
        checkpoint = output / "adapter"
        model.save_pretrained(checkpoint, safe_serialization=True)
        manifest["adapter_checkpoint"] = str(checkpoint)
        manifest["adapter_sha256"] = {p.name: sha256(p) for p in checkpoint.iterdir() if p.is_file()}
        manifest["status"] = "complete"
        emit("complete", checkpoint=str(checkpoint))
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        emit("failed", error=manifest["error"])
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "train", "validation", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--max-seconds", type=float, default=1200)
    parser.add_argument("--effective-batch", type=int, choices=(4, 8), default=4)
    parser.add_argument("--smoke-max-tokens", type=int, default=0, help="diagnostic-only short-context filter")
    args = parser.parse_args()
    if args.max_steps <= 0 or not math.isfinite(args.max_seconds) or args.max_seconds <= 0 or not 0 <= args.smoke_max_tokens <= 32768:
        parser.error("invalid step, wall-clock, or smoke token budget")
    run(args)


if __name__ == "__main__":
    main()
