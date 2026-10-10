"""Original bounded controller with disjoint P2P and fused-pack receipt joins."""
import argparse
import importlib.util
from pathlib import Path
import signal

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-P2P-fused-pack-combined-resume-20261010-"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


worker = load(HERE / (PREFIX + "worker-v1.py"), "held_combined_worker")
gf = load(HERE / (worker.GF + "controller-v1.py"), "earned_generic_pack_controller")
p2 = load(HERE / (worker.P2 + "controller-v1.py"), "earned_two_buffer_controller")
ROOT, PREP, AP, require = worker.ROOT, worker.PREP, worker.AP, worker.require


def verify_combined(active):
    p2.verify_prefetch(active)
    gf.verify_packing(active)
    raw = [worker.read(active / f"raw-resident-route-rank{rank}.json") for rank in range(6)]
    manual = [worker.read(active / f"centered-attention-update1-backward-rank{rank}.json")["manual_attention_scopes"][0] for rank in range(6)]
    for row, scope in zip(raw, manual):
        stats, record = row["stats"], row["stats"]["two_buffer_prefetch"]
        require(record["async_started"] == record["async_returned"] == 118
                and record["Work_wait_started"] == record["Work_wait_returned"] == 118
                and record["represented_byte_checks_started"] == record["represented_byte_checks_returned"] == 237
                and record["slot_errors"] == 0 and not record["retention_required"]
                and record["shared_FSDP_streams_verified"] and record["forward_only"]
                and record["cap_bytes_per_rank"] == worker.CAP,
                "118 async/119 synchronous gathers,237 byte checks and audited shared-stream mode")
        protocol = stats["layer_protocol"]
        require(protocol["private_VJP_calls"] == 1400 and protocol["layer_forward_recompute_calls"] == 240
                and protocol["phases"] == [[0,"forward"],[0,"backward"],[1,"forward"],[1,"backward"]]
                and protocol["new_device_synchronizations_started"] == protocol["new_device_synchronizations_returned"] == 474
                and protocol["cleanup_errors"] == [] and protocol["methods_and_private_class_restored"],
                "Original warm/reset/update phase order,VJPs and consumer transition joins")
        require(scope["manual_mm_ledger"]["FP32_output_mm"] == scope["manual_mm_ledger"]["BF16_input_mm"] == 64320
                and scope["regions_restored"] == 360 and scope["registry_restored"]
                and scope["native_class_unchanged"] and scope["no_P_retention"]
                and type(scope["incoming_fill"]) is bool and scope["final_fill"] is scope["incoming_fill"],
                "Original ordered tensor-core count and strict/fill lifetime restoration")
    worker.write(active / "all-rank-combined-closure.json", {
        "passed": True, "raw_issue_ledger_matches": True,
        "prefetch_records": [row["stats"]["two_buffer_prefetch"] for row in raw],
        "manual_records": manual, "qualification": {"numerical": False, "pilot_training_quality": False,
            "broader_quality": False, "controlled_gain": False, "sustained_MFU": False}})


def controller_source():
    source = gf.prior.controller_source()
    marker = "        write(output/'result.json',"
    seams = (("sft31-current-attention-centered-BF16-training-resume-20261010-worker-v1.py", PREFIX + "worker-v1.py"),
        (marker, "        verify_combined(active)\n\n" + marker),
        ("CENTERED_BF16_ATTENTION_UPDATE1_COMPLETED_ALL_QUALIFICATION_HELD",
         "P2P_FUSED_PACK_COMBINED_ADAM1_COMPLETED_ALL_QUALIFICATION_HELD"),
        ("'inner_MLP_checkpoint_bypassed':True,", "'inner_MLP_checkpoint_bypassed':True,'forward_P2P_prefetch':True,'generic_fused_pack_attention':True,'combined_P2P_fused_pack':True,"),
        ("Six-way raw byte shards plus one synchronous layer", "Six-way raw byte shards plus two bounded forward-prefetch slots and generic fused packing"))
    result = worker.routed(source, seams)
    inverse = result
    for before, after in reversed(seams):
        require(inverse.count(after) == 1, "Unique combined controller inverse")
        inverse = inverse.replace(after, before, 1)
    require(inverse == source, "Exact original lease,observer,launch,cleanup and resource inverse")
    return result


def run(output):
    scope = {**vars(gf.prior.prior.prior.prior.prior.prior.grouped.original),
        "__file__": str(Path(__file__).resolve()), "PREP": PREP, "AP": AP,
        "admission": worker.admission, "verify_combined": verify_combined}
    exec(compile(controller_source(), __file__ + ":private_combined_controller", "exec"), scope)
    scope["controller"](output)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--run", action="store_true")
    parser.add_argument("--plan", type=Path); parser.add_argument("--output", type=Path); args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}'); return
    require(args.plan == AP and args.output, "Exact held combined controller")
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("Whole285s combined controller")))
    signal.alarm(285)
    try: run(args.output)
    finally: signal.alarm(0)


if __name__ == "__main__": main()
