"""Exact main-process/source controls for the nested-factory replay."""

from pathlib import Path
import sys
from types import FunctionType

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/adapters"))
import natural17_recomputed_replay_v1 as candidate
import qat_recomputed_replay_binding_v1 as binding
import qat_recomputed_mlp_policy_v1 as mlp
import qat_recomputed_qv_norm_policy_v1 as qv_norm
import qat_chunked_replay_binding_v2 as rank_binding
import qat_chunked_activations_policy_v1 as activations
import qat_chunked_qv_policy_v1 as projections
import gemma_tiled_efficient_training_v1 as attention
import natural17_chunked_replay_exec_v1 as prior

subprocess = prior.subprocess
scope = dict(prior.__dict__)
scope.update(candidate=candidate, binding=binding, activations=activations,
             projections=projections, attention=attention)
for name in ("self_identity", "snapshot_sources", "main"):
    function = getattr(prior, name)
    value = FunctionType(function.__code__, scope, function.__name__, function.__defaults__, function.__closure__)
    value.__kwdefaults__ = function.__kwdefaults__
    scope[name] = value
self_identity, snapshot_sources = scope["self_identity"], scope["snapshot_sources"]


def main():
    candidate.base.require(binding.mlp is mlp and binding.qv_norm is qv_norm and
                           binding.rank_binding is rank_binding,
                           "Imported nested checkpoint bindings differ")
    return scope["main"]()


if __name__ == "__main__":
    sys.exit(main())
