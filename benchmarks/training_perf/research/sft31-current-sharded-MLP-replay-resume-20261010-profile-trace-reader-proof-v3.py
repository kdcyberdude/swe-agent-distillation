"""Source and tiny C-backend regressions; actual experiment trace stays unread."""
import ast
from decimal import Decimal
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import resource
import signal
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-sharded-MLP-replay-resume-20261010-"


def inverse_v3(source):
    before = '    seams=(("        with self.path.open(\\"rb\\") as stream:\\n",\n'
    after = ('    seams=(("backend.items(Hashed(),\\"traceEvents.item\\",use_float=True)", "backend.items(Hashed(),\\"traceEvents.item\\",use_float=False)"),\n'
             '        (\'require(isinstance(event,dict),"Object trace event");yield event\',\n'
             '         \'require(isinstance(event,dict),"Object trace event")\\n                    for key in ("ts","dur"):\\n                        if isinstance(event.get(key),Decimal):event[key]=float(event[key])\\n                    yield event\'),\n'
             '        ("        with self.path.open(\\"rb\\") as stream:\\n",\n')
    changes = [("profile-trace-reader-proposal-v2.json", "profile-trace-reader-proposal-v3.json"),
               ("profile-trace-reader-admitted-plan-v2.json", "profile-trace-reader-admitted-plan-v3.json"),
               (before, after),
               ('"fd_stat":fd_stat,"file_stat":file_stat}', '"fd_stat":fd_stat,"file_stat":file_stat,"Decimal":Decimal}')]
    for old, new in reversed(changes):
        assert source.count(new) == 1
        source = source.replace(new, old, 1)
    return source


def check():
    assert sorted(os.sched_getaffinity(0)) == [46]
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    assert all(os.environ.get(k) == "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"))
    resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20))
    signal.alarm(90)
    began = time.monotonic()
    sys.path.insert(0, str(HERE))
    current = HERE / (PREFIX + "profile-trace-reader-v3.py")
    assert inverse_v3(current.read_text()) == (HERE / (PREFIX + "profile-trace-reader-v2.py")).read_text()
    ast.parse(current.read_text())

    # Reuse the exact fourteen checks, targeting V3 and first undoing only V3
    # for the retained V2->V1 inverse assertion. No retained final writer.
    previous = HERE / (PREFIX + "profile-trace-reader-proof-v2.py")
    replay = previous.read_text()
    seams = [('current = HERE / (PREFIX + "profile-trace-reader-v2.py")', 'current = HERE / (PREFIX + "profile-trace-reader-v3.py")'),
             (".replace('profile-trace-reader-v1.py', 'profile-trace-reader-v2.py', 1)", ".replace('profile-trace-reader-v1.py', 'profile-trace-reader-v3.py', 1)"),
             ("    inverse = new\n", "    inverse = inverse_v3(new)\n")]
    for old, new in seams:
        assert replay.count(old) == 1
        replay = replay.replace(old, new, 1)
    namespace = dict(__file__=str(previous), __name__="retained_read_only_V3_checks", inverse_v3=inverse_v3)
    exec(compile(replay, str(previous), "exec"), namespace)
    retained = namespace["check"]()
    assert retained["passed"] and len(retained["checks"]) == 14

    import ijson.backends.yajl2_c as backend
    identifier = 10159970886764011175
    raw = ('{"traceEvents":[{"ph":"X","cat":"kernel","name":"nccl",'
           '"ts":1.1,"dur":0.2,"args":{"Comms Id":' + str(identifier) + '}}]}').encode()
    try:
        list(backend.items(io.BytesIO(raw), "traceEvents.item", use_float=True))
    except backend.common.JSONError as error:
        assert "integer overflow" in str(error)
    else:
        raise AssertionError("Original large-integer failure not reproduced")
    parsed = list(backend.items(io.BytesIO(raw), "traceEvents.item", use_float=False))[0]
    assert type(parsed["args"]["Comms Id"]) is int and parsed["args"]["Comms Id"] == identifier
    assert parsed["ts"] == Decimal("1.1") and parsed["dur"] == Decimal("0.2")

    spec = importlib.util.spec_from_file_location("V3_checked_C_iterator", current)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    stream = reader.load(reader.STREAM, "V3_retained_C_stream")
    with tempfile.TemporaryDirectory(prefix="V3-tiny-C-integer-") as directory:
        trace = Path(directory) / "synthetic.trace.json"
        trace.write_bytes(raw)
        iterator = reader.checked_trace(stream, reader.file_stat(trace))(trace)
        actual = list(iterator)[0]
        reference = list(backend.items(io.BytesIO(raw.replace(str(identifier).encode(), b"7")), "traceEvents.item", use_float=True))[0]
        assert type(actual["args"]["Comms Id"]) is int and actual["args"]["Comms Id"] == identifier
        assert type(actual["ts"]) is float and type(actual["dur"]) is float
        assert (actual["ts"], actual["dur"], actual["ts"] + actual["dur"]) == (reference["ts"], reference["dur"], reference["ts"] + reference["dur"])
        assert iterator.sha256 == hashlib.sha256(raw).hexdigest()
    assert not any(name == "torch" or name.startswith("torch.") for name in sys.modules)
    signal.alarm(0)
    return dict(schema="MLP_rank2_Adam1_reader_source_proof_v3", passed=True,
                checks={**retained["checks"], "exact_whole_V2_inverse_four_source_edits": True,
                        "actual_C_backend_original_integer_overflow_reproduced": True,
                        "actual_C_backend_large_integer_and_Decimal_fractions_preserved": True,
                        "actual_checked_iterator_integer_identity_and_legacy_fractional_timing": True},
                retained_proof=retained, CPU_seconds=time.monotonic()-began,
                large_integer_identifier=identifier, timing_conversion_keys=["ts", "dur"],
                timing_conversion="Decimal timing fields only -> binary64, matching legacy use_float=True timing arithmetic",
                actual_experiment_trace_reads=0, tensor_payload_bytes=0, framework_GPU_calls=0,
                actual_root_AP_admission_executed=False, actual_runtime_attribution_verified=False,
                qualification={k: False for k in ("numerical", "pilot", "performance", "broader_quality", "sustained", "hardware_limit")})


if __name__ == "__main__":
    if "--check" not in sys.argv:
        print('{"default_off":true,"actual_trace_reads":0,"GPU_calls":0}')
    else:
        result = check()
        with (HERE / (PREFIX + "profile-trace-reader-proof-v3.json")).open("x") as output:
            json.dump(result, output, indent=2, allow_nan=False); output.write("\n")
        print(json.dumps(dict(passed=result["passed"], checks=len(result["checks"]), CPU_seconds=result["CPU_seconds"])))
