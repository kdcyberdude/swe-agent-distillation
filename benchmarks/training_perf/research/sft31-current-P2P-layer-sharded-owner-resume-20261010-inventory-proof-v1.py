"""Bounded scalar/API proof; no Torch, checkpoint or training-fixture payload reads."""
import ast
from contextlib import contextmanager
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import MethodType, SimpleNamespace

H = Path(__file__).resolve().parent
PREFIX = "sft31-current-P2P-layer-sharded-owner-resume-20261010-"
checks, receipts, read_bytes = [], [], 0


def read(path):
    global read_bytes
    raw = path.read_bytes(); read_bytes += len(raw)
    assert read_bytes <= 32 * 2**20
    receipts.append({"path": str(path), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
    return raw


def load(path, name):
    read(path)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def check(ok, name):
    assert ok, name
    checks.append(name)


def main():
    started = time.perf_counter()
    assert os.sched_getaffinity(0) == {45} and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20)); signal.alarm(60)
    inherited_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    local_read_open_bytes = 0
    def audit(event, args):
        nonlocal local_read_open_bytes
        if event == "open" and isinstance(args[0], (str, bytes)):
            path = Path(os.fsdecode(args[0]))
            if str(H) in str(path) and args[1] is not None and "r" in args[1]:
                assert path.suffix != ".safetensors" and path.name != "sft_31b_short_varying_quality_v1.json"
                if path.is_file(): local_read_open_bytes += path.stat().st_size
                assert local_read_open_bytes <= 32 * 2**20
    sys.addaudithook(audit)
    read(Path(__file__).resolve())
    helper = load(H / (PREFIX + "inventory-helper-v1.py"), "actual_scalar_inventory_helper")
    entry = load(H / (PREFIX + "inventory-entry-v1.py"), "actual_scalar_inventory_entry")
    controller = load(H / (PREFIX + "inventory-controller-v1.py"), "actual_scalar_inventory_controller")
    g = load(H / "sft31-current-GPU-accum-original6-resume-20261010-entry-v1.py", "actual_current_G_source_compare")
    original = load(H / "sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py", "actual_owner_function_for_observer")
    snapshot = read(H / "sft31_packed_gpu_retention_selected_worker_snapshot_resume_20261008.py").decode()
    training = entry.training_source(snapshot, "candidate")
    phases = [('                _layer_protocol_phase("forward", repetition, batch_index)\n', ''),
              ('                _layer_protocol_phase("backward", repetition, batch_index)\n', '')]
    inverse = training
    for before, after in phases:
        assert inverse.count(before) == 1
        inverse = inverse.replace(before, after, 1)
    check(inverse == g.training_source(snapshot, "candidate"),
          "Actual current-G training body byte inverse after removing only two scalar phase markers")
    source = controller.controller_source(); inverse = source
    for before, after in reversed(controller.SEAMS):
        assert inverse.count(after) == 1
        inverse = inverse.replace(after, before, 1)
    check(inverse == controller.prior.controller_source(), "Actual inherited bounded controller complete byte inverse")
    check("job['cpu_threads']==24 and job['worker_threads']==4" in source
          and "job['timeout_seconds']==300" in source and "rss<=180*2**30" in source
          and "<=1*2**30" in source, "Rendered all6 CPU24math4/180GiB/300s/1GiB guards")
    ast.parse(entry.route_main_source(inspect.getsource(entry.original.load_prior().main)))
    ast.parse(entry.raw_outer_source(inspect.getsource(entry.original.run)))
    check("_layer_protocol_phase" in entry.route_main_source(inspect.getsource(entry.original.load_prior().main)),
          "Actual inner and outer namespace phase-callback source seams parse")
    # Actual original owner_function creates the class; stub has no tensor methods.
    owner = SimpleNamespace(active=True, generation=9, torch=SimpleNamespace(autograd=SimpleNamespace(Function=object)),
                            native=SimpleNamespace(_native_forward=lambda x, spec: x), validate=lambda spec: None)
    calls = []
    def raw(self, spec, stem):
        calls.append(("raw", spec["layer"], stem)); return marker
    def prepared(self, spec, device):
        calls.append(("prepared", spec["layer"])); return self.raw(spec, spec["stem"])
    owner.raw, owner.prepared = MethodType(raw, owner), MethodType(prepared, owner)
    function = original.owner_function(owner)
    def projection_forward(function):
        def forward(module, value):
            return function.forward(SimpleNamespace(), value, module._actor_native_marlin_spec)
        return forward
    projections, marker = [], object()
    for i in range(410):
        module = SimpleNamespace(_actor_native_marlin_spec={"layer": i % 60, "stem": "test" + str(i)})
        module.forward = MethodType(projection_forward(function), module)
        projections.append((module, None, None, "test" + str(i)))
    class Layer:
        def __init__(self, index): self.index = index
        def forward(self, value):
            owner.prepared({"layer": self.index, "stem": "layer" + str(self.index)}, None)
            return value
    policy = SimpleNamespace(text_model=SimpleNamespace(layers=[Layer(i) for i in range(60)]))
    old_raw, old_prepared = owner.raw, owner.prepared
    old_backward = function.__dict__["backward"]
    observer = helper.Inventory(policy, owner, projections, 0)
    observer.set_phase("forward", 0, 0)
    for layer in policy.text_model.layers:
        check(layer.forward(marker) is marker, "Actual forward-wrapper return identity layer" + str(layer.index))
    observer.set_phase("backward", 0, 0)
    ctx = SimpleNamespace(spec={"layer": 59, "stem": "test59"}, needs_input_grad=(False, False))
    check(function.backward(ctx, marker) == (None, None),
          "Actual private static backward wrapper invokes real original no-input-gradient path")
    check(any(e[1] == "VJP_begin" and e[5] == 59 for e in observer.events), "Real private VJP boundary recorded")
    record = observer.close(False)
    check(record["owned_methods_and_private_class_restored"] and owner.raw is old_raw
          and owner.prepared is old_prepared and function.__dict__["backward"] is old_backward
          and all("forward" not in x.__dict__ for x in policy.text_model.layers),
          "Exact instance-descriptor/private-class restoration and removal of new instance methods")
    # Checkpoint early-stop is a real installed exception class extracted without Torch.
    checkpoint_path = H.parents[1] / ".venv/lib/python3.12/site-packages/torch/utils/checkpoint.py"
    tree = ast.parse(read(checkpoint_path))
    node = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == "_StopRecomputationError")
    scope = {}; exec(compile(ast.Module(body=[node], type_ignores=[]), str(checkpoint_path), "exec"), scope)
    stop = scope["_StopRecomputationError"]()
    policy.text_model.layers[2].forward = MethodType(lambda self, x: (_ for _ in ()).throw(stop), policy.text_model.layers[2])
    observer = helper.Inventory(policy, owner, projections, 0)
    observer.set_phase("backward", 1, 0)
    try:
        policy.text_model.layers[2].forward(marker)
    except BaseException as error:
        check(error is stop and observer.events[-1][-1] == "_StopRecomputationError" and not observer.frames,
              "Actual installed checkpoint early-stop identity/end record/frame cleanup preserved")
    else: raise AssertionError("Early stop lost")
    observer.close(False)
    # Real outer cleanup keeps a productive primary exception if retention fails.
    @contextmanager
    def context(*args): yield
    saved_context, saved_write = entry.base.raw_route_context, entry.write
    entry.base.raw_route_context, entry.write = context, lambda *args: (_ for _ in ()).throw(OSError("retention"))
    observer = helper.Inventory(policy, owner, projections, 0)
    entry.INVENTORY = observer
    primary = ValueError("original productive failure")
    try:
        with entry.raw_route_context(None, H, 0, "candidate", {}): raise primary
    except ValueError as error:
        check(error is primary and observer.closed and entry.INVENTORY is None
              and any("retention" in x for x in error.__notes__),
              "Real outer cleanup restores owner/class and preserves primary with secondary note")
    finally: entry.base.raw_route_context, entry.write = saved_context, saved_write
    try: entry.admission(entry.base.AP)
    except ValueError:
        check(True, "Real admission rejects old earned AP as authorization for NEW job")
    else: raise AssertionError("Old AP unexpectedly admitted")
    check("torch" not in sys.modules, "No framework imports")
    # Account imported local sources after bounded pure-Python imports.
    seen = {r["path"] for r in receipts}
    for module in tuple(sys.modules.values()):
        path = getattr(module, "__file__", None)
        if path and str(H) in str(path) and str(Path(path)) not in seen and str(path).endswith(".py"):
            read(Path(path)); seen.add(str(Path(path)))
    memory = {line.split(':')[0]: int(line.split()[1]) * 1024
              for line in Path('/proc/self/status').read_text().splitlines()
              if line.startswith(("VmHWM:", "VmRSS:", "VmPeak:", "VmSize:"))}
    check(memory["VmHWM"] <= 512 * 2**20, "Actual process RSS high-water stays below512MiB")
    result = {"status": "CPU_SCALAR_OBSERVER_AND_CURRENT_G_SOURCE_INVERSE_PASS_RUNTIME_ORDER_UNKNOWN",
              "checks": checks, "source_and_metadata_receipts": receipts,
              "observed_actual_GPU_layer_order": None, "actual_training_updates": 0,
              "scope": "Actual new helper plus original private owner function/control flow with scalar stubs; no tensor or numerical/autograd/CUDA proof",
              "resources": {"CPU": 45, "math_threads": 1, "CUDA_VISIBLE_DEVICES": "",
                  "AS_limit_bytes": 512 * 2**20, "deadline_seconds": 60,
                  "logical_source_metadata_bytes_read": read_bytes, "read_limit_bytes": 32 * 2**20,
                  "audited_local_read_open_file_bytes": local_read_open_bytes,
                  "seconds": time.perf_counter() - started, "peak_RSS_bytes": memory["VmHWM"],
                  "inherited_ru_maxrss_at_start_bytes": inherited_maxrss,
                  "ru_maxrss_at_end_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                  "memory_accounting": "Own /proc/self/status VmHWM; inherited launcher ru_maxrss reported separately",
                  "framework_imports": 0, "tensor_payload_reads": 0, "GPU_calls": 0}}
    (H / (PREFIX + "inventory-proof-v1.json")).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "checks": len(checks), "resources": result["resources"]}))


if __name__ == "__main__": main()
