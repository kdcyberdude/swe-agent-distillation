"""Common-native held-out NLL after the measured large SFT run.

Evaluation reuses the resident raw-weight transport. Model/scorer work happens
only when evaluate() receives the live runner namespace and a pinned fixture.
"""
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
RESEARCH = HERE / "research"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_disjoint(fixture, training):
    """Reject leakage at either the full repository or instance boundary."""
    for key in ("repo", "instance_id"):
        heldout = {example["source"][key] for example in fixture["examples"]}
        trained = {example["source"][key] for example in training["examples"]}
        if not heldout or not trained or any(not isinstance(value, str) or not value
                                            for value in heldout | trained):
            raise ValueError("Nonempty training and evaluation source identities required")
        if heldout & trained:
            raise ValueError("Held-out evaluation overlaps training " + key)


def load_fixture(plan):
    record = plan["quality_fixture"]
    raw = Path(record["path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError("Held-out fixture SHA256 changed")
    fixture = json.loads(raw)
    if (fixture.get("format") != "sft_quality_eval_v1"
            or fixture.get("role") != "evaluation_only"
            or len(fixture["examples"]) != 44 or fixture["global_target_tokens"] != 2850):
        raise ValueError("Original evaluation-only44-example/2850-target fixture required")
    training_raw = Path(plan["inputs"]).read_bytes()
    validate_disjoint(fixture, json.loads(training_raw))
    return fixture, hashlib.sha256(training_raw).hexdigest()


@contextmanager
def preserve_state(torch, policy, optimizer, config, state_digest, *, devices):
    before = state_digest(policy, optimizer)
    modes = [(module, module.training) for module in policy.modules()]
    cache, python_rng = config.use_cache, random.getstate()
    try:
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            policy.eval()
            config.use_cache = False
            yield
    finally:
        for module, mode in modes:
            module.training = mode
        config.use_cache = cache
        random.setstate(python_rng)
        if state_digest(policy, optimizer) != before:
            raise RuntimeError("Evaluation mutated adapters, gradients, or optimizer state")


def evaluate(namespace):
    plan = namespace["plan"]
    if not plan.get("quality_fixture"):
        return None
    fixture, training_sha = load_fixture(plan)
    scorer = _load(RESEARCH / "sft_quality_nll_v1.py", "large_sft_common_native_quality")
    examples = scorer.validate_fixture(fixture)
    scheduler = _load(RESEARCH / "grpo-fullcycle-large-default-20261011-fullmodel-v1.py",
                      "large_sft_uninstrumented_quality_scheduler")
    torch, dist, rank = (namespace[key] for key in ("torch", "dist", "rank"))
    policy, runtime, state = (namespace[key] for key in ("policy", "runtime", "state"))
    attention = namespace["attention"]
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    if ALL_ATTENTION_FUNCTIONS[attention.NAME] is not attention.tiled_attention_forward:
        raise ValueError("Quality scoring requires restored original native attention")
    if dist.get_world_size() != 6 or dist.get_rank() != rank:
        raise ValueError("Original all-six evaluation cohort required")
    original_weights = runtime.weights
    config = policy.text_model.config
    device = namespace["selected"][0].device
    records = []
    dist.barrier()
    torch.cuda.synchronize()
    started = namespace["energy"].snapshot()
    completed = False
    try:
        # The unused-KV binding checks the incoming training mode. Enter it
        # first; preserve_state restores that mode before the binding exits.
        with namespace["unused_kv"].binding(policy, enabled=True), \
                namespace["norm_storage"].binding(policy, torch, namespace["original_norm"], enabled=True), \
                preserve_state(torch, policy, namespace["optimizer"], config,
                               scorer.state_digest, devices=[rank]):
            for index in range(rank, math.ceil(len(examples) / 6) * 6, 6):
                padding = index >= len(examples)
                example = examples[0] if padding else examples[index]
                ids = torch.tensor(example["input_ids"], dtype=torch.long, device=device)
                positions = torch.arange(example["loss_start"], len(ids), device=device)
                masks = {"full_attention": attention.TrainingMask(len(ids), None),
                         "sliding_attention": attention.TrainingMask(len(ids), 1024)}
                runtime.weights = scheduler.new_pass(namespace["cursor"], runtime.transport,
                                                     namespace["pass_gate"], enabled=True)

                def objective(_value):
                    hidden = policy.text_model(input_ids=ids.unsqueeze(0), attention_mask=masks,
                                               use_cache=False).last_hidden_state[0]
                    # This is a freshly loaded pinned SFT scorer, never the
                    # measured loop's observer facade. Keep the tied head
                    # inside the same root FSDP scope as the model body.
                    return scorer.reference.selected_logprobs(hidden, policy.lm_head, ids, positions,
                        chunk_size=128, softcap=config.final_logit_softcapping)

                with scheduler.scope(policy, torch, namespace["grouped_forward"], state.function,
                                     runtime.transport, runtime.weights, enabled=True) as checkpoint:
                    logprobs = policy._group32k_operation(objective, None)
                    checkpoint.complete(backward=False)
                if (not bool(torch.isfinite(logprobs).all())
                        or logprobs.numel() != example["target_tokens"]):
                    raise ValueError("Nonfinite or incomplete held-out score")
                records.append(dict(example_id=example["example_id"],
                    instance_id=example["source"]["instance_id"], repo=example["source"]["repo"],
                    family=example["family"], rank=rank, evaluation_index=index, padding=padding,
                    physical_target_tokens=example["target_tokens"],
                    target_tokens=0 if padding else example["target_tokens"],
                    input_tokens=0 if padding else len(ids),
                    nll_sum=0.0 if padding else float(-logprobs.double().sum())))
        completed = True
    finally:
        # Failed transports keep their current cursor for the runner's retained
        # failure diagnostics. Successful evaluation restores the completed
        # training cursor expected by the original final cleanup.
        if completed:
            runtime.weights = original_weights
    dist.barrier()
    torch.cuda.synchronize()
    interval = namespace["energy"].interval(started, namespace["energy"].snapshot())
    gathered = [None] * 6
    dist.all_gather_object(gathered, dict(rank=rank, records=records, energy=interval,
                                        training_state_preserved=True))
    result = None
    if rank == 0:
        result = dict(score=scorer.aggregate_nll(
                [record for row in gathered for record in row["records"]], fixture, world_size=6),
            per_rank=gathered, inputs_sha256=plan["quality_fixture"]["sha256"],
            training_inputs_sha256=training_sha, attention=attention.NAME,
            timing_scope="Evaluation after measured training and state export; all evaluation time and board energy excluded from training MFU",
            scope="Final common-native teacher-forced held-out NLL; requires matched control for quality comparison")
        (Path(namespace["output"]) / "quality.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result
