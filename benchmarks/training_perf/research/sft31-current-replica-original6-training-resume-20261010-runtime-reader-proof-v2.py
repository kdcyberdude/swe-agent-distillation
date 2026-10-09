"""CPU46 tiny real-byte safetensors tests; no actual terminal/state payload read."""
import ast
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import struct
import subprocess
import sys
import tempfile
import time

resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20))
resource.setrlimit(resource.RLIMIT_CPU, (25, 30))
HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-replica-original6-training-resume-20261010-"
path = HERE / (PREFIX + "runtime-reader-v2.py")
spec = importlib.util.spec_from_file_location("tiny_replica_runtime_reader", path)
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)
checks, fixture_bytes = [], 0
began = time.monotonic()


def check(name, ok):
    assert ok, name
    checks.append(name)


def reject(name, call):
    try:
        call()
    except (ValueError, KeyError):
        checks.append(name)
    else:
        raise AssertionError(name)


def write(path, tensors):
    global fixture_bytes
    header, payload = {}, b""
    for name, dtype, shape, data in tensors:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(payload), len(payload) + len(data)]}
        payload += data
    raw = json.dumps(header, separators=(",", ":")).encode()
    body = struct.pack("<Q", len(raw)) + raw + payload
    path.write_bytes(body)
    fixture_bytes += len(body)
    return body


check("CPU46 empty CUDA and one math thread", os.sched_getaffinity(0) == {46} and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
      and all(os.environ.get(k) == "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")))
with tempfile.TemporaryDirectory(prefix="replica_original6_reader_tiny_") as tmp:
    file = Path(tmp) / "tiny.safetensors"
    body = write(file, [("a", "BF16", [4], struct.pack("<4H", 0, 0x8000, 0x3F80, 0x7F7F)),
                        ("b", "F32", [], struct.pack("<f", 6)), ("c", "F64", [], struct.pack("<d", 6))])
    budget = reader.Budget(payload=len(body))
    actual = reader.stream_file(file, budget)
    check("fresh whole hash/header/represented hashes finite in one complete pass", actual["terminal"]["sha256"] == hashlib.sha256(body).hexdigest()
          and actual["tensors"]["a"]["represented_sha256"] == hashlib.sha256(struct.pack("<4H", 0, 0x8000, 0x3F80, 0x7F7F)).hexdigest()
          and actual["tensors"]["b"]["scalar"] == actual["tensors"]["c"]["scalar"] == 6
          and budget.payload_bytes == len(body) and actual["single_full_file_pass"])
    joined = hashlib.sha256()
    reader.stream_file(file, reader.Budget(), {"a": joined})
    check("same-pass ordered represented shard hash hook", joined.hexdigest() == actual["tensors"]["a"]["represented_sha256"])
    for dtype, pack, bits in (("BF16", "H", 0x7F80), ("BF16", "H", 0x7FC1), ("BF16", "H", 0xFF80),
                             ("F32", "I", 0x7F800000), ("F32", "I", 0x7FC00001), ("F32", "I", 0xFF800000),
                             ("F64", "Q", 0x7FF0000000000000), ("F64", "Q", 0x7FF8000000000001), ("F64", "Q", 0xFFF0000000000000)):
        write(file, [("bad", dtype, [], struct.pack("<" + pack, bits))])
        reject("IEEE finite rejects " + dtype + " " + hex(bits), lambda: reader.stream_file(file, reader.Budget()))
    file.write_bytes(body[:-1]); reject("truncated payload rejected", lambda: reader.stream_file(file, reader.Budget()))
    file.write_bytes(body + b"x"); reject("uncovered trailing byte rejected", lambda: reader.stream_file(file, reader.Budget()))
    file.write_bytes(body); reject("declared logical payload ceiling enforced", lambda: reader.stream_file(file, reader.Budget(payload=len(body) - 1)))
    raw = b'{"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}'
    file.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0\0")
    reject("duplicate tensor key rejected", lambda: reader.stream_file(file, reader.Budget()))
    raw = b'{"a":{"dtype":"BF16","shape":[1],"data_offsets":[1,3]}}'
    file.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0\0\0")
    reject("noncontiguous gap rejected", lambda: reader.stream_file(file, reader.Budget()))
    raw = b'{"a":{"dtype":"BF16","shape":[2],"data_offsets":[0,2]}}'
    file.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0\0")
    reject("extent/shape mismatch rejected", lambda: reader.stream_file(file, reader.Budget()))
    names = ["lora_%d" % i for i in range(220)]
    geometry = dict.fromkeys(names, [6, 1])
    metadata = {"format": "sft_local_adapter_adam_state_v1", "rank": 0, "world_size": 6,
                "parameter_names": names, "full_adapter_file": "adapters.full.safetensors", "tensors": {}}
    tensors = []
    for i, name in enumerate(names):
        for key in (f"parameter_{i}", f"optimizer_{i}_exp_avg", f"optimizer_{i}_exp_avg_sq", f"optimizer_{i}_step"):
            step = key.endswith("_step")
            item = {"parameter_name": name, "dtype": "torch.float32" if step else "torch.bfloat16",
                    "global_shape": [] if step else [6, 1], "local_shape": [] if step else [1, 1], "distributed": not step}
            if not step:
                item.update(mesh_ranks=list(range(6)), mesh_coordinate=[0], placements=["S(0)"])
            if key.startswith("optimizer"):
                item["optimizer_key"] = key.split("_", 2)[2]
            metadata["tensors"][key] = item
            tensors.append((key, "F32" if step else "BF16", item["local_shape"], struct.pack("<f", 6) if step else struct.pack("<H", 0x3F80)))
    body = write(file, tensors)
    state = reader.stream_file(file, reader.Budget())
    reader.validate_state(state, metadata, names, geometry, 0)
    check("actual tiny880 byte extents/finite values and220 genuine step6 scalar predicates", state["tensor_count"] == 880)
    bad = copy.deepcopy(state); bad["tensors"]["optimizer_0_step"]["scalar"] = 5
    reject("Adam step5 cannot pass step6", lambda: reader.validate_state(bad, metadata, names, geometry, 0))
    bad = copy.deepcopy(state); bad["tensors"].pop("optimizer_219_exp_avg_sq")
    reject("missing880 extent rejected", lambda: reader.validate_state(bad, metadata, names, geometry, 0))
    bad = copy.deepcopy(metadata); bad["tensors"]["parameter_0"]["mesh_coordinate"] = [1]
    reject("wrong rank shard geometry rejected", lambda: reader.validate_state(state, bad, names, geometry, 0))
    bad = copy.deepcopy(state); bad["tensors"]["parameter_0"]["finite"] = False
    reject("nonfinite state predicate rejected", lambda: reader.validate_state(bad, metadata, names, geometry, 0))

# Execute the REAL retained witness function against actual completed small metadata.
# This catches namespace dependencies without any tensor payload read.
v1_prep = json.loads((HERE / (PREFIX + "runtime-reader-preparation-v1.json")).read_text())
metadata_bytes = 0
def actual_metadata(path):
    global metadata_bytes
    path = Path(path)
    body = path.read_bytes()
    metadata_bytes += len(body)
    assert metadata_bytes < 16 * 2**20
    ref = v1_prep["actual_metadata"][str(path)]
    assert len(body) == ref["bytes"] and hashlib.sha256(body).hexdigest() == ref["sha256"]
    return json.loads(body)
job = Path(v1_prep["job"])
active = job / "worker/candidate"
plan = actual_metadata(v1_prep["GPU_AP"]["path"])
outer = actual_metadata(job / "launch.json")
inner = actual_metadata(active / "launch.json")
pin_map = {name: ref["sha256"] for name, ref in v1_prep["actual_metadata"].items()}
witness = reader.retained_function(v1_prep["retained_witness_provider"], "validate_witness",
    {**vars(reader), "JOB": job, "MF_SHA": v1_prep["GPU_MF"]["sha256"]})
for rank in range(6):
    runtime = actual_metadata(active / f"packed-retention-rank{rank}.json")
    startup = actual_metadata(active / f"lease-startup-rank{rank}.json")
    boot = actual_metadata(active / f"rank{rank}.boot.json")
    check("actual rank%d retained witness source/startup joins" % rank,
          runtime["queue_ancestor_lease_witness"] == startup["queue_ancestor_lease_witness"])
    witness(runtime["queue_ancestor_lease_witness"], boot, inner, outer, plan, pin_map)
    check("actual rank%d real retained witness callable with pathlib binding" % rank, True)
before = (HERE / (PREFIX + "runtime-reader-v1.py")).read_text()
after = path.read_text()
check("whole V2 reader inverse is import-pathlib and preparation namespace only",
      after.replace("import os\nimport pathlib\n", "import os\n", 1).replace(
          "runtime-reader-preparation-v2.json", "runtime-reader-preparation-v1.json", 1) == before)

cli = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=10)
check("actual default-off CLI", cli.returncode == 0 and json.loads(cli.stdout) == {"default_off": True, "framework_imports": 0, "GPU_calls": 0})
check("no framework imports", not any(k in sys.modules for k in ("torch", "numpy", "transformers", "safetensors", "vllm")))
check("reader source AST", bool(ast.parse(path.read_text())))
result = {"status": "SOURCE_AND_TINY_REAL_BYTE_FINITE_EXTENT_ADAM_PREDICATES_PASS_ACTUAL_PAYLOAD_HELD",
    "checks": checks, "check_count": len(checks), "wall_seconds": time.monotonic() - began,
    "cost": {"CPU": 46, "math_threads": 1, "AS_bytes": 512 * 2**20, "wall_seconds": 30},
    "tiny_fixture_bytes_written": fixture_bytes, "actual_terminal_state_model_payload_bytes_read": 0,
    "reader": {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
    "proof": {"path": str(Path(__file__).resolve()), "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
    "actual_completed_witness_metadata_bytes": metadata_bytes, "actual_witness_ranks": list(range(6)),
    "qualification": reader.QUALIFICATION, "scope": "Actual retained witness callable on allsix completed small metadata plus generic fresh stream/state predicates on stdlib-generated tiny binary fixtures; no actual source303 bulk hash, runtime closure, terminal/state payload, Torch or GPU calls."}
(HERE / (PREFIX + "runtime-reader-proof-v2.json")).write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({"status": result["status"], "checks": len(checks), "wall_seconds": result["wall_seconds"]}))
