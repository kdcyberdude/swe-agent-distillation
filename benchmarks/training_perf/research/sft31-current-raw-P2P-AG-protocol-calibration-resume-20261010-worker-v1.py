"""Bounded packed-byte all-gather control; default off, no model training."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import types

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = "sft31-current-raw-P2P-AG-protocol-calibration-resume-20261010-"
PROVIDER = ROOT / "grpo_workstation_lab/reports/p2p_driver_isolated_NCCL_control_worker_v1.py"
PROVIDER_SHA = "2e3869310c5127f7709109156e766a540b2759ba3467acc86ca08fe0b1fbdf7a"
PREP = HERE / (PREFIX + "prepare-v1.json")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def render():
    raw = PROVIDER.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PROVIDER_SHA:
        raise ValueError("Frozen nonzero collective provider")
    original = raw.decode()
    changes = (
        ("shard = max(1, requested_bytes // (2 * world))", "shard = requested_bytes // world", 1),
        ("dtype=torch.bfloat16", "dtype=torch.uint8", 5),
        ("'actual_global_buffer_bytes': total * 2", "'actual_global_buffer_bytes': total", 1),
        ("'source_bytes_each_rank': source.numel() * 2", "'source_bytes_each_rank': source.numel()", 1),
        ("'integer_exact_BF16_pattern_passes': 7", "'nonzero_exact_uint8_pattern_passes': 7", 1),
        ("source.fill_(rank + 1)", "source.fill_(rank + 1 + repetition * world)", 1),
        ("== i + 1).all().item()", "== i + 1 + repetition * world).all().item()", 1),
    )
    source = original
    for before, after, count in changes:
        if source.count(before) != count:
            raise ValueError("Exact packed-byte provider seam: " + before)
        source = source.replace(before, after)
    inverse = source
    for before, after, count in reversed(changes):
        if inverse.count(after) != count:
            raise ValueError("Exact provider inverse count")
        inverse = inverse.replace(after, before)
    if inverse != original:
        raise ValueError("Complete original provider inverse")
    ast.parse(source)
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"GPU_calls":0,"learner_updates":0}')
        return
    assert not sys.flags.optimize and args.plan and args.output
    prep, plan = (json.loads(p.read_bytes()) for p in (PREP, args.plan))
    assert prep["default_off"] and not prep["dispatch_admitted"]
    assert not plan["default_off"] and plan["dispatch_admitted"]
    assert args.plan == HERE / (PREFIX + plan["arm"] + "-admitted-v1.json")
    assert plan["arm"] in ("auto", "simple")
    assert set(plan) == set(prep) | {"root_source_admission"}
    assert all(plan[k] == v for k, v in prep.items()
               if k not in ("default_off", "dispatch_admitted", "source_sha256", "arm", "protocol"))
    assert plan["protocol"] == (None if plan["arm"] == "auto" else "Simple")
    review = plan["root_source_admission"]
    assert plan["source_sha256"] == {**prep["source_sha256"], str(PREP): sha(PREP), review["path"]: review["sha256"]}
    assert all(sha(p) == digest for p, digest in plan["source_sha256"].items())
    assert Path("/proc/sys/kernel/random/boot_id").read_text().strip() == plan["boot_id"]
    assert os.environ["CUDA_VISIBLE_DEVICES"].split(",") == plan["uuids"]
    assert int(os.environ["WORLD_SIZE"]) == 6 and len(os.sched_getaffinity(0)) == 12
    assert os.environ.get("NCCL_P2P_LEVEL") == "SYS"
    assert os.environ.get("NCCL_PROTO") == plan["protocol"]
    assert not any(k in os.environ for k in ("NCCL_ALGO", "NCCL_P2P_DISABLE"))
    assert plan["requested_global_buffer_bytes"] == [269402112, 300367872]
    assert all(n % 6 == 0 for n in plan["requested_global_buffer_bytes"])
    provider = types.ModuleType("private_packed_byte_collective_control")
    provider.__file__ = str(PROVIDER)
    exec(compile(render(), str(__file__) + ":exact_uint8_provider", "exec"), provider.__dict__)
    provider.SIZES = tuple(plan["requested_global_buffer_bytes"])
    provider.SPEC = {**provider.SPEC, "kind": "packed_byte_all_gather_protocol_control",
        "scope": plan["scope"], "collectives": ["all_gather_into_tensor"],
        "requested_global_buffer_bytes": list(provider.SIZES), "ROOT_external_lifetime_limit_seconds": 60,
        "ROOT_external_GPU_budget_GiB_each": 3, "ROOT_external_host_memory_budget_GiB": 12,
        "ROOT_external_CPU_limit": 12, "learner_updates": 0, "physical_wire_bandwidth": None,
        "training_MFU": None, "hardware_limit_proven": False}
    def record(value, **kwargs):
        result = json.loads(value)
        result.update(arm=plan["arm"], requested_protocol=plan["protocol"],
                      represented_raw_payload_bytes=True, source_plan_sha256=sha(args.plan))
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / "collective-control.json").open("x") as stream:
            stream.write(json.dumps(result, indent=2) + "\n")
        print(json.dumps({"status": result["status"], "arm": result["arm"], "learner_updates": 0}), **kwargs)
    provider.print = record
    sys.argv = [str(PROVIDER), "--execute", "--expected-uuids", ",".join(plan["uuids"]), "--p2p-control", "default"]
    provider.main()


if __name__ == "__main__":
    main()
