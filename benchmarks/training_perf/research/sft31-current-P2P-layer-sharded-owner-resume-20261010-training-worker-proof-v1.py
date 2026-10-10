"""Small source/namespace checks only; never imports a framework or admits a job."""
import ast
from contextlib import contextmanager
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import types

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-P2P-layer-sharded-owner-resume-20261010-"


def run():
    before_modules = set(sys.modules)
    path = HERE / (PREFIX + "training-entry-v1.py")
    spec = importlib.util.spec_from_file_location("actual_private_layer_worker_proof", path)
    worker = importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)
    controller = worker.load(HERE / (PREFIX + "training-controller-v1.py"), "actual_private_layer_controller_proof")
    checks = []
    def check(condition, label):
        if not condition: raise AssertionError(label)
        checks.append(label)
    snapshot = Path(worker.original.read(worker.base.PREP)["selected_worker_snapshot"]).read_text()
    frozen = worker.routed(worker.base.training_source(snapshot, "candidate"),
                          (("    torch.set_num_threads(2)", "    torch.set_num_threads(4)"),))
    current = worker.training_source(snapshot, "candidate")
    inverse = current
    callbacks = (
        '                _layer_shard_phase("forward", repetition, batch_index)\n',
        '                _layer_shard_phase("backward", repetition, batch_index)\n',
        '                _layer_shard_storage_guard(args.activation_storage)\n')
    for callback in callbacks:
        check(inverse.count(callback) == 1, "Exactly one actual " + callback.strip())
        inverse = inverse.replace(callback, "", 1)
    check(inverse == frozen, "Complete tensor source inverse after three passive layer/storage callbacks")
    check(hashlib.sha256(frozen.encode()).hexdigest() == "47fb8c1ec41c66691a1317609e21e18ca8e2886e66365f09653ebfa60bc51569",
          "Actual current G tensor body exact; checkpoint/RNG/warmup/reset/loss/Adam unchanged")
    ast.parse(current)
    check('save_on_cpu(pin_memory=False) if args.activation_storage == "cpu" else nullcontext()' in current,
          "Actual GPU argument takes unchanged nullcontext activation-storage branch")
    source = worker.INSTALLER.read_text(); installer = worker.installer_source(source)
    check(worker.routed(installer, tuple((after,before) for before,after in reversed(worker.INSTALLER_SEAMS))) == source,
          "Complete frozen bcd9 installer count-only inverse")
    strict = worker.private_load(worker.INSTALLER, "actual_private_installer_counter_proof")
    check(str(strict.CANDIDATE).endswith("sft31-current-GPU-resident-backward-resume-20261010-candidate-v1.py"),
          "Actual private installer selects frozen c98 CUDA-return body")
    check(inspect.signature(strict.install).bind(object(), 0, "candidate", root_admitted=True) is not None,
          "Actual private install signature/root flag binds")
    binding = worker.load(worker.BINDING, "actual_frozen_binding_API_proof")
    check(inspect.signature(binding.make_scope_module).bind(object(), {}) is not None,
          "Actual frozen binding namespace factory signature binds")
    check(inspect.signature(binding.training_source).bind("source") is not None,
          "Actual frozen tensor callback signature binds")
    check(inspect.signature(binding.LayerProtocol.phase).bind(object(), "forward", 0, 0) is not None,
          "Actual protocol phase callback signature binds")
    outer = worker.raw_outer_source(inspect.getsource(worker.original.run))
    tree = ast.parse(outer)
    nested = next(node for node in ast.walk(tree) if isinstance(node,ast.FunctionDef) and node.name == "row_only_init")
    scope = {"mode":"candidate", "require":worker.require, "_raw_route_init":lambda *args:("original-policy","original-mesh")}
    exec(compile(ast.Module(body=[nested],type_ignores=[]),str(path)+":actual_nested_init_proof","exec"),scope)
    check(scope["row_only_init"](object(),object(),object()) == ("original-policy","original-mesh"),
          "Actual compiled nested candidate initializer resolves public root route alias")
    main = worker.route_main_source(inspect.getsource(worker.original.load_prior().main))
    for callback in ("_layer_shard_phase", "_layer_shard_storage_guard"):
        check("namespace['"+callback+"']="+callback in main and "globals_['"+callback+"']="+callback in outer,
              "Actual outer and inner executed namespaces bind " + callback)
    check("len(os.sched_getaffinity(0))==24" in main and "os.environ.get('OMP_NUM_THREADS')=='4'" in main
          and "signal.alarm(240)" in main, "Actual rank CPU24/math4/240-second guards")
    routed = controller.controller_source(); ast.parse(routed)
    check(worker.routed(routed,tuple((after,before) for before,after in reversed(controller.SEAMS))) == controller.prior.controller_source(),
          "Complete inherited controller inverse; bounds/lease/command/firsterror gates retained")
    check("job['cpu_threads']==24 and job['worker_threads']==4" in routed
          and "time.monotonic()-start<=270 and time.monotonic()-began<=285" in routed
          and "job['timeout_seconds']==300" in routed and "<=1*2**30" in routed,
          "Actual controller allocation/child/whole/artifact hard bounds")
    check("{**plan['source_sha256'],str(AP):sha(AP)}" in routed
          and PREFIX+"training-entry-v1.py" in routed,
          "Actual MF exact AP registry and concrete child entry contract")
    # Exercise the actual owned factory-loader context on success and primary
    # failure with stdlib fakes. No Torch/CUDA implementation is imported.
    original_load, original_context = worker.load, worker.base.raw_route_context
    prior_loader = worker.base.base.load_helper
    old_torch, old_dist = sys.modules.get("torch"), sys.modules.get("torch.distributed")
    fake_torch, fake_dist = types.ModuleType("torch"), types.ModuleType("torch.distributed")
    fake_torch.distributed = fake_dist
    sys.modules.update({"torch":fake_torch,"torch.distributed":fake_dist})
    observed = []
    def factory(dist, plan):
        observed.append((dist,plan)); return {"scope_tag":"bounded-owned-shards"}
    worker.load = lambda path,name: types.SimpleNamespace(make_scope_module=factory)
    @contextmanager
    def route(*args):
        check(worker.base.base.load_helper().scope_tag == "bounded-owned-shards", "Actual private base.load_helper substitution is reached")
        yield
    worker.base.raw_route_context = route
    try:
        plan={"layer_sharded_binding":{"root_admitted":True,"source_review_passed":True}}
        with worker.raw_route_context(object(),HERE,0,"candidate",plan): pass
        check(worker.base.base.load_helper is prior_loader, "Actual factory loader restored after success")
        primary=ValueError("productive-primary")
        try:
            with worker.raw_route_context(object(),HERE,0,"candidate",plan): raise primary
        except BaseException as error:
            check(error is primary and worker.base.base.load_helper is prior_loader,
                  "Actual factory loader restored with productive primary identity retained")
        check(len(observed)==2 and all(row[0] is fake_dist for row in observed), "Both actual context entries bind the runtime distributed API")
    finally:
        worker.load, worker.base.raw_route_context = original_load, original_context
        for name,old in (("torch",old_torch),("torch.distributed",old_dist)):
            if old is None: sys.modules.pop(name,None)
            else: sys.modules[name]=old
    check("torch" not in sys.modules and not any(n.startswith("numpy") for n in set(sys.modules)-before_modules),
          "Zero framework/array/GPU imports; stdlib fake modules removed")
    return {"passed":True,"checks":checks,"check_count":len(checks),
        "executed_training_source_sha256":hashlib.sha256(current.encode()).hexdigest(),
        "protected_G_tensor_source_sha256":hashlib.sha256(frozen.encode()).hexdigest(),
        "rendered_controller_sha256":hashlib.sha256(routed.encode()).hexdigest(),
        "framework_imports":0,"tensor_payload_bytes_read":0,"GPU_calls":0,
        "actual_admission_executed":False,"actual_CUDA_eligible":False}


if __name__ == "__main__": print(json.dumps(run(),indent=2))
