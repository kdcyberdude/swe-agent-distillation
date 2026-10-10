"""CPU source proof only; no admission, tensor payload or framework calls."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-GPU-return-original6-resume-20261010-"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    begun, checks = time.monotonic(), []
    sys.path.insert(0, str(HERE))

    def check(value, label):
        if not value:
            raise ValueError(label)
        checks.append(label)

    entry = load(HERE / (PREFIX + "entry-v1.py"), "private_GPU_return_entry_proof")
    controller = load(HERE / (PREFIX + "controller-v1.py"), "private_GPU_return_controller_proof")
    for module, label in ((entry, "entry"), (controller, "controller")):
        check(module._inverse == module._source, "Whole immutable G " + label + " source inverse")
        compile(module._rendered, "<private_source_proof>", "exec")
    current = load(entry.ORIGINAL, "unchanged_G_training_body_reference")
    prep = json.loads(current.PREP.read_text())
    snapshot = Path(prep["selected_worker_snapshot"]).read_text()
    body = entry.training_source(snapshot, "candidate")
    check(body == current.training_source(snapshot, "candidate"), "Entire tensor training body byte exact to actual G")
    check(hashlib.sha256(body.encode()).hexdigest() ==
          "47fb8c1ec41c66691a1317609e21e18ca8e2886e66365f09653ebfa60bc51569", "Actual protected body digest")
    check(entry.PREFIX == PREFIX and entry.PREP.name == PREFIX + "preparation-v1.json"
          and entry.AP.name == PREFIX + "admitted-plan-v1.json", "Actual entry private PREP/AP namespace")
    check(controller.worker.PREFIX == PREFIX and controller.PREP == entry.PREP
          and controller.AP == entry.AP, "Actual controller selects the new entry")
    check(entry.STRICT_HELPER.name ==
          "sft31-current-GPU-resident-backward-resume-20261010-installer-v1.py", "Actual installer binding")
    check(entry.admission.__globals__["_gpu_return_architecture_gates"] is entry._gate_module.validate,
          "Actual compiled admission namespace has the new gate")
    rendered_controller = controller.controller_source()
    compile(rendered_controller, "<actual_controller_source>", "exec")
    check(PREFIX + "entry-v1.py" in rendered_controller and "GPU_RETURN_ORIGINAL6_COMPLETED" in
          rendered_controller and "'original_final_CPU_casts_preserved':False" in rendered_controller,
          "Actual generated child and truthful CUDA-return summary")
    rank_main = entry.route_main_source(__import__("inspect").getsource(entry.original.load_prior().main))
    check("signal.alarm(240)" in rank_main and "len(os.sched_getaffinity(0))==24" in rank_main
          and "os.environ.get('OMP_NUM_THREADS')=='4'" in rank_main
          and "<=270" in rendered_controller and "<=285" in rendered_controller,
          "Original rank240 child270 controller285 resource deadlines")
    source = (HERE / (PREFIX + "gates-v1.py")).read_text()
    check('"SM89", "SM120"' in source and '"CPU_staged_return_pair_diagnostic"' in source,
          "Both fresh architectures and unchanged pair policy are required")
    try:
        entry._gate_module.validate({"root_source_admission": {"GPU_return_architecture_prerequisites":
                                     {"SM89": {}, "SM120": None}}}, None, entry.require, None)
    except ValueError:
        checks.append("Missing fresh SM120 closure rejects before hashes/runtime")
    else:
        raise ValueError("Unmeasured architecture gate passed")
    check(not any(name in sys.modules for name in ("torch", "numpy", "transformers", "safetensors")),
          "No framework imported")
    result = dict(schema="GPU_return_original6_CPU_source_proof_v1", passed=True, checks=checks,
                  CPU_seconds=time.monotonic() - begun, tensor_training_body_sha256=hashlib.sha256(body.encode()).hexdigest(),
                  tensor_payload_bytes_read=0, actual_admission_executed=False, actual_CUDA_eligible=False,
                  cleanup_scope="Original G ownership and primary/secondary cleanup code unchanged by exact source inverse.",
                  qualification=dict(numerical=False, pilot=False, performance=False, broader_quality=False,
                                     sustained=False, hardware_limit=False))
    path = HERE / (PREFIX + "proof-v1.json")
    if path.exists():
        raise ValueError("Immutable proof already exists")
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"passed": True, "checks": len(checks), "CPU_seconds": result["CPU_seconds"]}))


if __name__ == "__main__":
    main()
