"""Private forward-only prefetch binding. Frozen one-update math/hooks unchanged."""
import ast
import hashlib
import importlib.util
import inspect
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE / "sft31-current-P2P-layer-sharded-owner-resume-20261010-training-binding-v2.py"
OLD_SHA = "987696fa52f1a78a80a0d0c59f9c5f53e9f9d8f4e3bb60d1a13fce06dde14d71"
if hashlib.sha256(OLD.read_bytes()).hexdigest() != OLD_SHA:
    raise ValueError("Frozen primary/secondary cleanup source pin")
_spec = importlib.util.spec_from_file_location("private_frozen_binding_secondaries", OLD)
old = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(old)
baseline = old.baseline
require = baseline.require
CAP = 3346366464
OWNER = HERE / "sft31-current-P2P-two-buffer-prefetch-resume-20261010-candidate-v1.py"
training_source = baseline.training_source


def transform(source, seams):
    current = source
    for before, after in seams:
        require(current.count(before) == 1 and after not in current, "One exact prefetch private source seam")
        current = current.replace(before, after, 1)
    inverse = current
    for before, after in reversed(seams):
        require(inverse.count(after) == 1, "One prefetch source inverse")
        inverse = inverse.replace(after, before, 1)
    require(inverse == source, "Entire unchanged FSDP/native/math/objective source inverse")
    ast.parse(current)
    return current


def helper_source(source):
    return transform(baseline.helper_source(source), [
        ("CAP = 3045998592", "CAP = 3346366464"),
        ('self.plan["raw_resident"]["cap_bytes_per_rank"] == CAP',
         'self.plan["two_buffer_prefetch"]["raw_cap_bytes_per_rank"] == CAP and self.plan["raw_resident"]["cap_bytes_per_rank"] == CAP')])


class LayerProtocol(baseline.LayerProtocol):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.comm_streams = None

    def verify_streams(self, layer):
        states = self.policy._get_fsdp_state()._state_ctx.all_states
        expected = [module._get_fsdp_state() for module in [*self.policy.text_model.layers, self.policy]]
        require(len(states) == 61 and {id(s) for s in states} == {id(s) for s in expected}, "Exact lazy FSDP61 states")
        context = self.policy._get_fsdp_state()._comm_ctx
        groups = [group for state in states for group in state._fsdp_param_groups]
        require(len(groups) == 61 and all(state._comm_ctx is context for state in states), "Exact default shared FSDP context/groups")
        streams = tuple(getattr(context, name) for name in
                        ("all_gather_copy_in_stream", "all_gather_stream", "reduce_scatter_stream", "all_reduce_stream"))
        require(len({id(s) for s in streams}) == 4, "Audited four distinct internal comm streams")
        for state in states:
            require(not state._states_to_forward_prefetch and not state._states_to_backward_prefetch,
                    "No explicit/manual FSDP prefetch cohort")
        for group in groups:
            require(group.comm_ctx is context and group.unshard_async_op is False
                    and type(group.mesh_info).__name__ == "FSDPMeshInfo"
                    and group._all_reduce_hook is None and group._all_reduce_hook_stream is None,
                    "Default1D FSDP, shared asyncFalse path, no custom hook stream")
        selected = self.policy.text_model.layers[layer]._get_fsdp_state()._fsdp_param_groups[0]
        require(context.get_all_gather_streams(False, selected._training_state) == streams[:2],
                "Reject current caller-stream/manual all-gather fallback")
        self.comm_streams = streams
        self.owner.shared_streams_verified = True

    def sync(self):
        try:
            return super().sync()
        except BaseException as error:
            self.owner.poison("inherited_device_join", error)
            raise

    def drain_FSDP(self):
        try:
            return super().drain_FSDP()
        except BaseException as error:
            self.owner.poison("inherited_FSDP_join", error)
            raise

    def enter(self, layer):
        if self.comm_streams is None:
            self.verify_streams(layer)
        super().enter(layer)  # Existing Work+device joins, promotion, post-join.
        self.owner.check_current_bytes()
        self.owner.prefetch_next(self.comm_streams)  # Fence comm streams, not caller.


_SEAMS = [
    ('and self.owner.gather_bytes <= LAYER_BYTES and self.owner.raw_bytes <= CAP,',
     'and self.owner.gather_bytes <= 2 * LAYER_BYTES and self.owner.raw_bytes <= CAP,'),
    ('            self.stats.update(scope="rank_equal_byte_shards_plus_one_synchronous_layer", original_global_raw_bytes=RAW_BYTES,',
     '            self.stats.update(scope="rank_equal_byte_shards_plus_two_forward_prefetch_buffers", original_global_raw_bytes=RAW_BYTES,'),
    ('                    self.stats["cleanup_device_sync_returned"] = 1\n                except BaseException as error:\n                    errors.append(type(error).__name__ + ": " + str(error)[:2048])',
     '                    self.stats["cleanup_device_sync_returned"] = 1\n                except BaseException as error:\n                    self.owner.poison("scope_cleanup_device_join", error)\n                    errors.append(type(error).__name__ + ": " + str(error)[:2048])'),
    ('            if self.raw_group is not None:\n                try:',
     '            if self.raw_group is not None and not (closing_owner is not None and closing_owner.retention_required):\n                try:'),
    ('            self.stats["sharded_cleanup_errors"] = errors',
     '            if closing_owner is not None:\n                self.stats["two_buffer_prefetch"] = closing_owner.report(self.completed and not errors)\n                if closing_owner.retention_required:\n                    self.stats["raw_group_cleanup"] = "retained_with_failed_join_owner"\n            self.stats["sharded_cleanup_errors"] = errors')]

_namespace = {**vars(baseline), "OWNER": OWNER, "CAP": CAP, "helper_source": helper_source,
              "LayerProtocol": LayerProtocol, "_retain_layer_shard_secondaries": old.retain_secondaries}
_factory_source = transform(old.corrected_source(inspect.getsource(baseline.make_scope_module)), _SEAMS)
exec(compile(_factory_source, str(Path(__file__).resolve()) + ":private_complete_inverse", "exec"), _namespace)
make_scope_module = _namespace["make_scope_module"]
