"""Pinned seven-FD pad32 ingress, privately routed to the mask candidate."""
from pathlib import Path
from types import FunctionType

base = __import__("baseline32k-small-sft-fa4-pad32-worker-v2")
operation = __import__("baseline32k-fa4-sm120-mask-operation-v1")
config = __import__("baseline32k-fa4-sm120-mask-candidate-v1")
HERE, ROOT, native = base.HERE, base.ROOT, base.native
require, read, write, sha, stable_stat, restore = (getattr(base, n) for n in ("require", "read", "write", "sha", "stable_stat", "restore"))
PREFIX = "baseline32k-fa4-sm120-mask-"
ENTRY = Path(__file__).resolve()
PREP, AP = HERE / (PREFIX + "PREP-v1.json"), HERE / (PREFIX + "admitted-v1.json")
EXECUTION = base.EXECUTION
MASK_CONTRACT = {"use_r2p": False, "scope": "private SM120 BW32x32/atom2",
                 "unchanged_seqlen_causal_local_scalar_branches": True,
                 "original_global_pointers_unchanged": True, "forward_unchanged": True,
                 "original_padding_and_tolerances_unchanged": True}
original_validate = FunctionType(base.original_validate.__code__, dict(base.original_validate.__globals__, operation=operation), "original_validate")
padding_validate = FunctionType(base.validate_plan.__code__, dict(base.validate_plan.__globals__, original_validate=original_validate), "padding_validate")


def validate_plan(prep, plan):
    padding_validate(prep, plan)
    require(plan["mask_fix"] == MASK_CONTRACT, "Exact private explicit-coordinate mask contract")
    return plan


scope = dict(base.scope, AP=AP, PREP=PREP, ENTRY=ENTRY, EXECUTION=EXECUTION, operation=operation,
             validate_plan=validate_plan, __file__=__file__, __doc__=__doc__)
for name in ("admission", "queue_sources", "identity_gate"):
    old = getattr(base, name)
    scope[name] = FunctionType(old.__code__, scope, name, old.__defaults__, old.__closure__)
    globals()[name] = scope[name]
runtime = {}


class Operation:
    remaining = staticmethod(operation.base.base.base.remaining)

    @staticmethod
    def configure(binding, deadline, *, enabled=False):
        return operation.configure(binding, deadline, output=runtime["output"], enabled=enabled)


resolver = FunctionType(base.resolver.__code__, dict(base.resolver.__globals__, config=config, operation=Operation), "resolve_backend")


def resolve_backend(plan, output, deadline):
    runtime["output"] = output
    return resolver(plan, output, deadline)


scope["resolve_backend"] = resolve_backend
run = FunctionType(base.run.__code__, scope, "run", base.run.__defaults__, base.run.__closure__)
scope["run"] = run
main = FunctionType(base.main.__code__, scope, "main", base.main.__defaults__, base.main.__closure__)
if __name__ == "__main__":
    main()
