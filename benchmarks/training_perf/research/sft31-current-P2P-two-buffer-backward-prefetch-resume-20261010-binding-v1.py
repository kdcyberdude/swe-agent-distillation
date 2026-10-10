"""Default-off reverse raw prefetch; original FSDP/math/private VJP preserved."""
import hashlib
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE / "sft31-current-P2P-two-buffer-prefetch-resume-20261010-binding-v1.py"
OLD_SHA = "578a2e1d3a0ac5507191b16d1025435a14f89952114b7095a5b9851c21e121c0"
if hashlib.sha256(OLD.read_bytes()).hexdigest() != OLD_SHA:
    raise ValueError("Exact frozen forward-prefetch binding required")
_spec = importlib.util.spec_from_file_location("private_frozen_forward_prefetch", OLD)
old = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(old)
require, CAP = old.require, old.CAP
OWNER = HERE / "sft31-current-P2P-two-buffer-backward-prefetch-resume-20261010-candidate-v1.py"
training_source, helper_source = old.training_source, old.helper_source


class LayerProtocol(old.LayerProtocol):
    def enter(self, layer):
        # FSDP pre_backward may issue implicit next AG before this recompute.
        # Reusing raw59 skips the inherited new-gather join; close that seam.
        if self.current_phase == "backward" and self.owner.visit_index == 0:
            self.drain_FSDP()
        super().enter(layer)


_factory_source = old.transform(old._factory_source, [
    ('require(plan["layer_sharded_binding"] == binding_plan, "Exact root binding in actual training plan")',
     'require(plan["layer_sharded_binding"] == binding_plan and plan["two_buffer_prefetch"]["backward_prefetch"] is True\n                and plan["two_buffer_prefetch"]["phases"] == ["forward", "backward"], "Exact root backward-prefetch binding in actual training plan")'),
    ('scope="rank_equal_byte_shards_plus_two_forward_prefetch_buffers"',
     'scope="rank_equal_byte_shards_plus_two_forward_backward_prefetch_buffers"')])
_namespace = {**old._namespace, "OWNER": OWNER, "LayerProtocol": LayerProtocol}
exec(compile(_factory_source, str(Path(__file__).resolve()) + ":exact_factory_inverse", "exec"), _namespace)


def make_scope_module(dist, binding_plan):
    require(binding_plan.get("backward_prefetch") is True,
            "Default-off explicit root-reviewed backward-prefetch switch")
    return _namespace["make_scope_module"](dist, binding_plan)
