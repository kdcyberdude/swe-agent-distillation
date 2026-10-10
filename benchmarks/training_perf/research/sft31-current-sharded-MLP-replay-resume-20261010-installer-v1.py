"""Private instance-forward installation; restores before raw-owner cleanup."""
from contextlib import contextmanager
import hashlib
import importlib.util
import inspect
from pathlib import Path
from types import MethodType

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-sharded-MLP-replay-resume-20261010-"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


candidate = load(HERE / (PREFIX + "candidate-v1.py"), "private_MLP_checkpoint_source")
binding = load(HERE / "sft31-current-P2P-layer-sharded-owner-resume-20261010-training-binding-v2.py",
               "retained_layer_shard_secondary_handler")
require = candidate.require


@contextmanager
def installation(output, rank, mode, plan, write):
    require(mode == "candidate" and rank in range(6) and plan["inner_mlp_replay"]["root_admitted"],
            "One reviewed physical0-5 MLP replay candidate")
    source = candidate.ORIGINAL.read_text()
    body = candidate.forward_source(source)
    stats = {"installed_MLPs": 0, "MLP_instance_forwards_restored": False,
             "outer_checkpoints_preserved": False, "original_MLP_arithmetic_preserved": False,
             "candidate_module_source_sha256": hashlib.sha256(candidate.candidate_source(source).encode()).hexdigest(),
             "candidate_forward_source_sha256": hashlib.sha256(body.encode()).hexdigest(),
             "forward_replay_calls_removed": None, "expected_private_VJP_calls_per_backward": 700,
             "expected_total_private_VJP_calls": 1400, "expected_outer_layer_entries": 240}
    restored, installed, primary, completed = [], False, None, False

    def install(policy):
        nonlocal installed
        require(not installed and len(policy.text_model.layers) == 60,
                "Install once after original initialization, before warmup")
        for layer in policy.text_model.layers:
            module = layer.mlp
            original = type(module).forward
            require(type(module).__name__ == "RecomputedMLP"
                    and Path(original.__code__.co_filename).resolve() == candidate.ORIGINAL
                    and inspect.getsource(original).strip() in source,
                    "Exact live original MLP wrapper; no q/v or norm wrapper")
            require(layer.gradient_checkpointing is True,
                    "Every original outer decoder checkpoint remains enabled")
            namespace = dict(original.__globals__)
            exec(compile(body, str(candidate.ORIGINAL) + ":private_inner_checkpoint_bypass", "exec"), namespace)
            replacement = MethodType(namespace["forward"], module)
            restored.append((layer, module, "forward" in module.__dict__, module.__dict__.get("forward"),
                             replacement, original, module._original_forward, layer._gradient_checkpointing_func))
            module.forward = replacement
            stats["installed_MLPs"] += 1
        installed = True
        stats.update(outer_checkpoints_preserved=True, original_MLP_arithmetic_preserved=True,
                     installed_before_original_warmup=True)

    try:
        yield install
        require(installed, "Original training-ready callback must install sixty MLP methods")
        completed = True
    except BaseException as error:
        primary = error
        raise
    finally:
        secondaries = []
        try:
            errors = []
            for layer, module, had, prior, replacement, original, arithmetic, outer in reversed(restored):
                try:
                    require(module.__dict__.get("forward") is replacement,
                            "Only restore our still-owned MLP instance method")
                    if had:
                        module.forward = prior
                    else:
                        del module.forward
                    require(type(module).forward is original and module._original_forward is arithmetic
                            and layer.gradient_checkpointing is True and layer._gradient_checkpointing_func is outer,
                            "Original MLP arithmetic and outer checkpoint remain unchanged")
                except BaseException as error:
                    errors.append(type(error).__name__ + ": " + str(error)[:512])
            stats["MLP_instance_forwards_restored"] = all(
                module.__dict__.get("forward") is prior if had else "forward" not in module.__dict__
                for _, module, had, prior, *_ in restored)
            require(not errors and stats["MLP_instance_forwards_restored"],
                    "Restore every installed MLP method: " + repr(errors[:8]))
        except BaseException as error:
            completed = False
            secondaries.append(("MLP_method_cleanup", error))
        try:
            write(output / f"inner-MLP-checkpoint-bypass-rank{rank}.json",
                  {"rank": rank, "mode": mode, "completed": completed, "stats": stats,
                   "primary_failure_retained": primary is not None,
                   "all_qualification_held": True})
        except BaseException as error:
            secondaries.append(("MLP_receipt", error))
        if secondaries:
            binding.retain_secondaries(primary, secondaries)
            if primary is None:
                raise secondaries[0][1]
