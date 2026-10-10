"""Exclusive six-GPU generic fused-pack one-update controller; default off."""
import argparse
import importlib.util
from pathlib import Path
import signal

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-attention-fused-pack-training-resume-20261010-"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


worker = load(HERE / (PREFIX + "worker-v1.py"), "held_generic_pack_worker")
prior = load(HERE / "sft31-current-attention-centered-BF16-training-resume-20261010-controller-v1.py",
             "pristine_centered_controller_for_generic_pack")
ROOT, PREP, AP, require = worker.ROOT, worker.PREP, worker.AP, worker.require


def verify_packing(active):
    rows = [worker.read(active / f"centered-attention-update1-backward-rank{rank}.json") for rank in range(6)]
    records = [row["manual_attention_scopes"][0] for row in rows]
    require(all(record["completed"] and not record["cleanup_errors"]
                and record["packing_ledger"]["forward_pack_calls"] == 6720
                and record["packing_ledger"]["backward_pack_calls"] == 6720
                and record["fused_ledger"]["launches"] == 3360
                and record["fill_ledger"] == dict(entries=360, completed=360, restored=360,
                     incoming=[record["incoming_fill"]] * 360, secondary_errors=[])
                and record["final_fill"] == record["incoming_fill"] for record in records),
            "All-rank actual generic packing/fused counts and fill restoration")
    worker.write(active / "all-rank-fused-pack-closure.json", {
        "passed": True, "records": records,
        "qualification": {"numerical_learner": False, "pilot_training_quality": False,
                          "broader_quality": False, "controlled_gain": False, "sustained_MFU": False}})


def controller_source():
    source = prior.controller_source()
    marker = "        write(output/'result.json',"
    seams = (("sft31-current-attention-centered-BF16-training-resume-20261010-worker-v1.py", PREFIX + "worker-v1.py"),
             (marker, "        verify_packing(active)\n\n" + marker),
             ("CENTERED_BF16_ATTENTION_UPDATE1_COMPLETED_ALL_QUALIFICATION_HELD",
              "GENERIC_FUSED_PACK_ATTENTION_ADAM1_COMPLETED_ALL_QUALIFICATION_HELD"),
             ("'inner_MLP_checkpoint_bypassed':True,", "'inner_MLP_checkpoint_bypassed':True,'generic_fused_pack_attention':True,"))
    result = worker.routed(source, seams)
    inverse = result
    for before, after in reversed(seams):
        require(inverse.count(after) == 1, "Unique controller inverse seam")
        inverse = inverse.replace(after, before, 1)
    require(inverse == source, "Exact original controller resource/lease/observer inverse")
    return result


def run(output):
    scope = {**vars(prior.prior.prior.prior.prior.prior.grouped.original),
             "__file__": str(Path(__file__).resolve()), "PREP": PREP, "AP": AP,
             "admission": worker.admission, "verify_packing": verify_packing}
    exec(compile(controller_source(), __file__ + ":private_generic_pack_controller", "exec"), scope)
    scope["controller"](output)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--run", action="store_true")
    parser.add_argument("--plan", type=Path); parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}'); return
    require(args.plan == AP and args.output, "Exact new fused-pack controller")
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("Whole285s fused-pack controller")))
    signal.alarm(285)
    try: run(args.output)
    finally: signal.alarm(0)


if __name__ == "__main__": main()
