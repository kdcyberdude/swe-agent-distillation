"""Bounded stdlib source/descriptor proof; no CUDA, model reads or admission."""
import ast
from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import time
from types import MethodType, SimpleNamespace as NS

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-P2P-two-buffer-backward-prefetch-resume-20261010-"
OLD_PREFIX = "sft31-current-P2P-two-buffer-prefetch-resume-20261010-"
PINS = {}


def read(path, expected=None):
    data = Path(path).read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if expected is not None:
        assert sha == expected, str(path)
    PINS[str(Path(path).resolve())] = {"bytes": len(data), "sha256": sha}
    assert sum(p["bytes"] for p in PINS.values()) <= 32 * 1024**2
    return data


def load(name, alias, expected=None):
    path = HERE / name
    read(path, expected)
    spec = importlib.util.spec_from_file_location(alias, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fsdp_dispatch(fixture, owner, torch, states):
    """Execute unchanged installed dispatch bodies with metadata collaborators."""
    path = HERE.parents[1] / ".venv/lib/python3.12/site-packages/torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py"
    tree = ast.parse(read(path, "352b8369138d5947dbb968c23db867ecdb1aac808ff7c7d21a529d80414c474d"))
    names = {"pre_backward", "_backward_prefetch", "_prefetch_unshard", "get_all_gather_streams"}
    functions = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(functions) == len(names)
    @contextmanager
    def record_function(*args): yield
    namespace = {"_dynamo_disable": lambda f: f, "record_function": record_function,
                 "TrainingState": NS(FORWARD="FORWARD", PRE_BACKWARD="PRE_BACKWARD"),
                 "logger": NS(debug=lambda *args: None)}
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *functions], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path) + ":unchanged_dispatch_bodies", "exec"), namespace)
    context = states[0]._comm_ctx
    context.get_all_gather_streams = MethodType(namespace["get_all_gather_streams"], context)
    groups = [state._fsdp_param_groups[0] for state in states[:60]]
    context.post_forward_order = groups
    def unshard(self, async_op):
        assert async_op is False
        if self._all_gather_result is not None: return
        streams = context.get_all_gather_streams(async_op, self._training_state)
        assert streams == (context.all_gather_copy_in_stream, context.all_gather_stream)
        # Metadata approximation of the pinned foreach_all_gather stream path.
        streams[1].wait_stream(streams[0])
        torch.cuda.log.append(("FSDP_AG", self.layer))
        self._all_gather_result = NS(all_gather_work=None)
    def wait_for_unshard(self):
        torch.cuda.log.append(("FSDP_copyout", self.layer))
        self._all_gather_result = None
    @contextmanager
    def use_training_state(self, value):
        previous, self._training_state = self._training_state, value
        try: yield
        finally: self._training_state = previous
    for index, group in enumerate(groups):
        group.layer, group._module_fqn = index, str(index)
        group._post_forward_indices, group._num_param_groups = [index], 1
        group.unshard, group.wait_for_unshard = MethodType(unshard, group), MethodType(wait_for_unshard, group)
        group.use_training_state = MethodType(use_training_state, group)
        group._with_fqn = lambda value: value
        group.pre_backward = MethodType(namespace["pre_backward"], group)
        group._backward_prefetch = MethodType(namespace["_backward_prefetch"], group)
        group._prefetch_unshard = namespace["_prefetch_unshard"]
    return groups


def main():
    resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**3, 4 * 1024**3))
    start = time.monotonic()
    read(__file__)
    candidate = load(PREFIX + "candidate-v1.py", "reverse_raw_candidate")
    binding = load(PREFIX + "binding-v1.py", "reverse_raw_binding")
    fixture = load(OLD_PREFIX + "proof-v1.py", "frozen_metadata_fixture",
                   "43063b51e67e11f4470c697c718fa897a9a39f7e22afa0692e3f29a9c813de61")
    original = load("sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py", "unchanged_raw_owner")
    ledger = json.loads(read(HERE / "sft31-packed-layer-owner-full-v1-plan.json",
                            "66d30c3938d5008e22e8ddc9813ead02988dd5ea03b88b842415ef80724737f6"))
    for module in (binding.old, binding.old.old, binding.old.baseline, candidate.baseline):
        read(module.__file__)
    reused = json.loads(read(HERE / (OLD_PREFIX + "proof-v1.json")))
    assert reused["passed"] is True
    read(HERE / (OLD_PREFIX + "candidate-v1.py"), candidate.OLD_SHA)
    read(binding.old.baseline.HELPER)
    assert binding.helper_source(binding.old.baseline.HELPER.read_text()) == binding.old.helper_source(binding.old.baseline.HELPER.read_text())
    assert binding.training_source is binding.old.training_source
    # The owner and scope factories each execute their exact whole-source inverse.
    assert candidate._inverse == candidate._source
    gates = {"exact_owner_and_factory_inverse_original_math_caps_and_helpers": True,
             "reuse_pinned_forward_prefetch_success_cleanup_failure_and_alias_proof": True}
    fsdp_dir = HERE.parents[1] / ".venv/lib/python3.12/site-packages/torch/distributed/fsdp/_fully_shard"
    for name, sha in {"_fsdp_collectives.py": "47a1eb2da6636cec4a59d5ca4edf3fa4c60f2b974e3be0d2474e05895e1ebc6c",
                      "_fsdp_state.py": "41e1665055431b48d5cbd282955e7d2bad0c6a1cac5615e256547412071dd2af",
                      "_fsdp_common.py": "5c68f30b50d96a85de61e672165bcaf7708af92ae4140427866d0e728eac4a66"}.items():
        read(fsdp_dir / name, sha)
    collective_source = (fsdp_dir / "_fsdp_collectives.py").read_text()
    ag = collective_source[collective_source.index("def foreach_all_gather("):collective_source.index("def foreach_all_gather_copy_out(")]
    assert ag.index("all_gather_stream.wait_stream(all_gather_copy_in_stream)") < ag.index("all_gather_work = all_gather_comm(")
    rs = collective_source[collective_source.index("def foreach_reduce("):]
    assert rs.index("reduce_scatter_stream.wait_stream(current_stream)") < rs.index("reduce_scatter_comm(")
    gates["installed_benchmark_FSDP_AG_and_RS_stream_source_pinned"] = True
    binding_plan = dict(root_admitted=True, source_review_passed=True, activation_storage="gpu",
                        rank_group=list(range(6)), new_group_timeout_seconds=120, backward_prefetch=True)
    plan = dict(phase="CPU_descriptor_only", checkpoint_identity=ledger["checkpoint_identity"],
                layer_sharded_binding=binding_plan, raw_resident={"cap_bytes_per_rank": candidate.CAP},
                two_buffer_prefetch={"raw_cap_bytes_per_rank": candidate.CAP, "backward_prefetch": True,
                                     "phases": ["forward", "backward"]})
    def build(rank=0):
        values = fixture.fixture(candidate, original, ledger, rank)
        owner, torch, dist, native, policy, entries, function, specs, states = values
        Scope = binding.make_scope_module(dist, binding_plan)["RawTrainingScope"]
        scope = Scope(native, HERE, rank, plan)
        scope.owner, scope.binding, scope.policy = owner, NS(entries=entries), policy
        scope.preload_all_raw()
        original_gather = dist.all_gather_into_tensor
        def gather(*args, **kwargs):
            log = torch.cuda.log
            if owner.phase == "backward":
                latest_ag = max((i for i, row in enumerate(log) if row[0] == "FSDP_AG"), default=-1)
                assert any(row == ("device_sync",) for row in log[latest_ag + 1:]), "Join FSDP before crossing raw communicator"
            log.append(("raw_AG", owner.issue_ledger[-1]["layer"], kwargs["async_op"]))
            return original_gather(*args, **kwargs)
        dist.all_gather_into_tensor = gather
        return values, scope
    host_orders = []
    for rank in range(6):
        values, scope = build(rank)
        owner, torch, dist, native, policy, entries, function, specs, states = values
        for repetition in range(2):
            for phase in ("forward", "backward"):
                scope.protocol.phase(phase, repetition, 0)
                groups = fsdp_dispatch(fixture, owner, torch, states) if phase == "backward" else None
                for layer in owner.phase_order:
                    if groups is not None: groups[layer].pre_backward(True)
                    before = len(owner.issue_ledger)
                    index = len(torch.cuda.log)
                    old_current = owner.current_slot
                    policy.text_model.layers[layer].forward(None)
                    segment = torch.cuda.log[index:]
                    if phase == "backward" and layer == 59:
                        assert owner.current_slot is old_current and owner.current_layer == 59
                        assert len(owner.issue_ledger) == before + 1 and owner.issue_ledger[-1]["layer"] == 58
                        assert segment[0] == ("device_sync",)
                    if layer != owner.phase_order[-1]:
                        record = max(i for i, row in enumerate(segment) if row == ("record", "prefetch"))
                        fences = segment[record + 1:]
                        assert all(not (row[0] == "wait_event" and row[1] == "caller") for row in fences)
                        assert sum(row[0] == "wait_event" for row in fences) == 4
                    if phase == "backward":
                        spec = next(s for s in specs.values() if s["layer"] == layer)
                        for _ in range(12 if layer < 40 else 11):
                            assert function.backward(NS(spec=spec, needs_input_grad=(False,)), None) == (None, None)
                            assert owner._fresh()["state"] == "CURRENT"
                        try: function.backward(NS(spec={**spec, "layer": (layer + 1) % 60}, needs_input_grad=(False,)), None)
                        except ValueError: pass
                        else: raise AssertionError("Stale VJP layer accepted")
                        states[0]._comm_ctx.reduce_scatter_stream.wait_stream(torch.cuda.caller)
                        torch.cuda.log.append(("FSDP_RS", layer))
        assert len(owner.slots) == 2 and owner.raw_peak_bytes == candidate.CAP == 3346366464
        assert len(owner.issue_ledger) == len(dist.calls) == owner.byte_checks_returned == 237
        assert owner.async_started == owner.async_returned == owner.Work_wait_returned == 236
        assert len(owner.visits) == 240 and scope.protocol.private_VJP_calls == 1400
        assert scope.protocol.device_sync_returned == 476
        assert all(row["async"] for row in owner.issue_ledger if row["phase"] == "backward")
        assert [row["layer"] for row in owner.issue_ledger if row["phase"] == "backward"] == list(range(58, -1, -1)) * 2
        host_orders.append([row for row in torch.cuda.log if row[0] in ("raw_AG", "FSDP_AG", "FSDP_RS")])
        scope.completed = True
        scope.close()
        assert scope.stats["two_buffer_prefetch"]["completed"] and not owner.slots and not owner.local_shards and len(dist.destroyed) == 1
        if rank == 0: successful_report = scope.stats["two_buffer_prefetch"]
    assert all(order == host_orders[0] for order in host_orders)
    gates["source_dispatch_six_rank_global_host_order_first_BW_join_raw59_reuse_reverse58to0"] = True
    gates["all_four_comm_stream_fences_caller_overlap_boundary_retirement_and_1400_private_VJP_guards"] = True
    gates["actual_factory_two_slots_237gathers_236async_240visits_476joins_cleanup"] = True
    for failure in ("boundary_device", "boundary_Work", "backward_Work", "backward_fence"):
        values, scope = build()
        owner, torch, dist, native, policy, entries, function, specs, states = values
        scope.protocol.phase("forward", 0, 0)
        for layer in range(60): policy.text_model.layers[layer].forward(None)
        scope.protocol.phase("backward", 0, 0)
        groups = fsdp_dispatch(fixture, owner, torch, states)
        groups[59].pre_backward(True)
        if failure == "boundary_device": torch.cuda.fail_device = True
        if failure == "boundary_Work":
            class PendingWork(fixture.Work):
                def wait(self): raise RuntimeError("pending FSDP Work join injected")
            groups[58]._all_gather_result = NS(all_gather_work=PendingWork(dist))
        if failure == "backward_Work": dist.fail_wait = True
        if failure == "backward_fence":
            scope.protocol.comm_streams[0].wait_event = lambda event: (_ for _ in ()).throw(RuntimeError("comm ready fence injected"))
        try: policy.text_model.layers[59].forward(None)
        except (ValueError, RuntimeError): pass
        else: raise AssertionError("New backward failure did not raise")
        try: scope.close()
        except ValueError: pass
        assert owner.retention_required and len(owner.slots) == 2 and len(owner.local_shards) == 60
        assert scope.owner is owner and not owner.slots_released and not dist.destroyed
        assert scope.stats["two_buffer_prefetch"]["completed"] is False
        if failure in ("backward_Work", "backward_fence"):
            assert any(slot["input"] is not None and slot["work"] is not None for slot in owner.slots)
        gates["new_" + failure + "_retains_owner_slots_inputs_work_group"] = True
    try: binding.make_scope_module(dist, {**binding_plan, "backward_prefetch": False})
    except ValueError: gates["explicit_backward_switch_default_off"] = True
    else: raise AssertionError("Backward switch bypass")
    result = {"schema": "two_buffer_backward_source_proof_v1", "passed": all(gates.values()), "gates": gates,
              "source_pins": PINS, "successful_descriptor_report": successful_report,
              "global_host_collective_order_sha256": hashlib.sha256(json.dumps(host_orders[0]).encode()).hexdigest(),
              "scope": "Actual private factory and unchanged installed FSDP dispatch bodies; collaborators and collective stream paths are metadata-only. No runtime ordering or CUDA performance claim.",
              "qualification": {"GPU_correctness": False, "ordering_runtime": False, "fit": False, "performance": False, "training_quality": False},
              "wall_seconds": time.monotonic() - start, "peak_rss_KiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    target = HERE / (PREFIX + "proof-v1.json")
    assert not target.exists()
    target.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"passed": result["passed"], "gates": len(gates), "receipt": str(target), "wall_seconds": result["wall_seconds"], "peak_rss_KiB": result["peak_rss_KiB"]}))


if __name__ == "__main__": main()
