"""Source-only V2 cap regression; no actual experiment trace is opened."""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
import types

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-sharded-MLP-replay-resume-20261010-"


def check():
    assert sorted(os.sched_getaffinity(0)) == [46]
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    assert all(os.environ.get(k) == "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"))
    resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20))
    signal.alarm(90)
    began = time.monotonic()
    sys.path.insert(0, str(HERE))
    original = HERE / (PREFIX + "profile-trace-reader-v1.py")
    current = HERE / (PREFIX + "profile-trace-reader-v2.py")
    old = original.read_text()
    new = current.read_text()
    guard = '        ("            annotations.append((a,b,name,e[\'tid\']))\\n", "            annotations.append((a,b,name,e[\'tid\']))\\n            require(len(annotations)<=100000,\'Bounded annotation events at insertion\')\\n"),\n'
    inverse = new
    assert inverse.count(guard) == 1
    inverse = inverse.replace(guard, "", 1)
    for name in ("proposal", "admitted-plan"):
        a = "profile-trace-reader-" + name + "-v2.json"
        b = "profile-trace-reader-" + name + "-v1.json"
        assert inverse.count(a) == 1
        inverse = inverse.replace(a, b, 1)
    assert inverse == old
    ast.parse(new)

    # Execute the retained eleven real source/synthetic checks with only the
    # reader path and this CPU proof's affinity substituted. No final writer.
    proof = HERE / (PREFIX + "profile-trace-reader-proof-v1.py")
    replay = proof.read_text()
    assert replay.count('==[44]') == 1
    assert replay.count('profile-trace-reader-v1.py') == 1
    replay = replay.replace('==[44]', '==[46]', 1).replace('profile-trace-reader-v1.py', 'profile-trace-reader-v2.py', 1)
    namespace = {"__file__": str(proof), "__name__": "retained_read_only_V2_proof"}
    exec(compile(replay, str(proof), "exec"), namespace)
    retained = namespace["check"]()
    assert retained["passed"] and len(retained["checks"]) == 11

    import importlib.util
    spec = importlib.util.spec_from_file_location("targeted_V2_cap_reader", current)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    stream = reader.load(reader.STREAM, "targeted_V2_cap_stream")
    source, seams = reader.parser_source(stream)
    lifted = {"__file__": str(stream.OLD), "__name__": "synthetic_cap_generator", "PRIVATE": reader.PRIVATE}
    exec(compile(source, str(stream.OLD), "exec"), lifted)

    class SyntheticPath:
        def stat(self): return types.SimpleNamespace(st_size=1)
        def __str__(self): return "synthetic://annotation-tail-no-file"

    class SyntheticART:
        def __truediv__(self, _): return SyntheticPath()

    class SyntheticTrace:
        trailing = 0
        def __init__(self, _): self.sha256 = "synthetic"; self.meta = {"traceEvents": []}
        def __iter__(self):
            def event(category, name, start, end):
                return dict(ph="X", cat=category, name=name, ts=start, dur=end-start, pid=77, tid=88, args={})
            yield event("user_annotation", "SFT31/complete_update", 0, 10)
            yield event("user_annotation", "SFT31/critical/rank2/update1/backward/call0/synthetic/Layer", 1, 9)
            yield event("kernel", "synthetic_kernel", 2, 3)
            for _ in range(self.trailing): yield event("user_annotation", "irrelevant_trailing_annotation", 4, 5)

    lifted.update(ART=SyntheticART(), Trace=SyntheticTrace, read=lambda _: dict(pid=77))
    SyntheticTrace.trailing = 99998
    row = lifted["recover"](2, 1)
    assert row["raw_event_counts"]["user_annotation"] == 100000
    SyntheticTrace.trailing = 99999
    try:
        lifted["recover"](2, 1)
    except ValueError as error:
        assert str(error) == "Bounded annotation events at insertion"
    else:
        raise AssertionError("Annotation overflow accepted")
    assert not any(name == "torch" or name.startswith("torch.") for name in sys.modules)
    signal.alarm(0)
    return dict(schema="MLP_rank2_Adam1_reader_source_proof_v2", passed=True,
                checks={**retained["checks"], "exact_V1_inverse_three_seams": True,
                        "exact_annotation_cap_accepted": True, "first_annotation_overflow_rejected_at_insertion": True},
                retained_proof=retained, CPU_seconds=time.monotonic()-began,
                source_only_synthetic_generators=True, actual_experiment_trace_reads=0,
                tensor_payload_bytes=0, framework_GPU_calls=0,
                actual_root_AP_admission_executed=False, actual_runtime_attribution_verified=False,
                qualification={k: False for k in ("numerical", "pilot", "performance", "broader_quality", "sustained", "hardware_limit")})


if __name__ == "__main__":
    if "--check" not in sys.argv:
        print('{"default_off":true,"actual_trace_reads":0,"GPU_calls":0}')
    else:
        result = check()
        path = HERE / (PREFIX + "profile-trace-reader-proof-v2.json")
        with path.open("x") as output: json.dump(result, output, indent=2, allow_nan=False); output.write("\n")
        print(json.dumps(dict(passed=result["passed"], checks=len(result["checks"]), CPU_seconds=result["CPU_seconds"])))
