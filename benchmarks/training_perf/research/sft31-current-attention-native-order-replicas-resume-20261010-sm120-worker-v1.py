"""Default-off replica screen over the frozen eight-operation scaffold."""
import argparse
import importlib.util
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-attention-native-order-replicas-resume-20261010-sm120-"
PREP = HERE / (PREFIX + "preparation-v1.json")
AP = HERE / (PREFIX + "admitted-plan-v1.json")
CANDIDATE = HERE / "sft31-current-attention-native-order-replicas-resume-20261010-candidate-v1.py"
SCAFFOLD = HERE / "sft31-current-attention-native-order-replicas-resume-20261010-sm120-scaffold-v1.py"


def load_stdlib_scaffold():
    spec = importlib.util.spec_from_file_location("owned_native_order_head_scaffold", SCAFFOLD)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


scaffold = load_stdlib_scaffold()
scaffold.PREP, scaffold.AP = PREP, AP
original_load, original_backend = scaffold.load, scaffold.private_backend
candidate = None


def owned_backend(native, heads):
    global candidate
    if heads == 4:
        return original_backend(native, heads)
    if candidate is None:
        # Called only inside run after source/lease/Torch/UUID/capability guards.
        candidate = original_load(CANDIDATE, "owned_native_order_replica_candidate")
    return candidate.create(native, heads)


def owned_load(path, name):
    module = original_load(path, name)
    if name != "owned_head_strict_helper":
        return module
    original_scope = module.Scope
    class HonestScope(original_scope):
        def __init__(self, backend, torch, rank, mode):
            super().__init__(backend, torch, rank, mode)
            if getattr(backend, "_native_order_replica_body", False):
                inverse = dict(self.source_inverse)
                inverse["candidate_body_before_flag_seam_sha256"] = inverse.pop("original_backward_sha256")
                inverse["candidate_body_after_flag_seam_sha256"] = inverse.pop("strict_backward_sha256")
                inverse["candidate_body_CPU_accumulation_cast_return_and_tensor_operations_unchanged_by_flag_seam"] = inverse.pop(
                    "original_CPU_accumulation_cast_return_and_tensor_operations_unchanged")
                inverse.update(scope="One strict-flag seam in the NEW replica candidate body; not a native-v8 body arithmetic inverse.",
                    native_v8_backward_body_unchanged=False,
                    original_native_backward_source_sha256=backend._native_order_original_backward_source_sha256,
                    candidate_source_path=backend._native_order_candidate_source)
                self.source_inverse = inverse
    return SimpleNamespace(**{**vars(module), "Scope": HonestScope})


scaffold.load, scaffold.private_backend = owned_load, owned_backend


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_GPU_calls":0}')
    else:
        scaffold.require(args.plan and args.output, "Root replica-screen command")
        scaffold.run(args.plan, args.output)
