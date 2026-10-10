"""Focused real V2 failure paths; unchanged V1 thirteen-case proof reused."""
from contextlib import redirect_stderr
import hashlib
import importlib.util
import inspect
import io
import json
import os
from pathlib import Path
import resource
import signal
import time

START = time.monotonic()
assert os.sched_getaffinity(0) == {45} and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
assert all(os.environ.get(k) == "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"))
resource.setrlimit(resource.RLIMIT_AS, (768*2**20, 768*2**20))
signal.alarm(120)
HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-P2P-layer-sharded-owner-resume-20261010-"
OUTPUT = HERE / (PREFIX + "training-binding-proof-v2.json")
assert not OUTPUT.exists()
READS = {}
def ref(path):
    path = Path(path); value = path.read_bytes()
    row = {"path":str(path.resolve()),"bytes":len(value),"sha256":hashlib.sha256(value).hexdigest()}
    READS[str(path.resolve())] = row
    assert sum(x["bytes"] for x in READS.values()) <= 32*2**20
    return row
path = HERE / (PREFIX + "training-binding-v2.py")
spec = importlib.util.spec_from_file_location("actual_V2_failure_proof", path)
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
source = inspect.getsource(module.baseline.make_scope_module)
current = module.corrected_source(source)
inverse = current
for before, after in reversed(module.SEAMS): inverse=inverse.replace(after,before,1)
assert inverse == source
assert inspect.signature(module.make_scope_module) == inspect.signature(module.baseline.make_scope_module)
assert module.training_source is module.baseline.training_source and module.LayerProtocol is module.baseline.LayerProtocol
assert module.helper_source is module.baseline.helper_source
prior = json.loads((HERE / (PREFIX + "training-binding-proof-v1.json")).read_text())
assert prior["passed"] is True and prior["check_count"] == 13
assert ref(module.V1)["sha256"] == module.V1_SHA
assert ref(HERE / (PREFIX + "training-binding-proof-v1.json"))["sha256"] == "ea72cf87929d124dae8bdb597934440f58afd46fff7a7eda4abe6a9aa2c44a5b"
plan={"root_admitted":True,"source_review_passed":True,"activation_storage":"gpu",
      "rank_group":list(range(6)),"new_group_timeout_seconds":120}
checks=[]
class Primary(ValueError):
    def add_note(self, *args): raise OSError("actual_note_failure")
class BrokenString(OSError):
    def __str__(self): raise OSError("secondary_string_failure")
class BrokenStderr:
    def write(self, value): raise OSError("stderr_failure")
    def flush(self): pass

def actual_case(cleanup_error, receipt_error, productive_primary, stream):
    namespace=module.make_scope_module(object(),plan)
    scope_type=namespace["RawTrainingScope"]
    original_close=scope_type.close
    if cleanup_error is not None:
        def failing_close(self):
            raise cleanup_error
        scope_type.close=failing_close
    attempts=[]
    def writer(path,record):
        attempts.append(record)
        if receipt_error is not None: raise receipt_error
    caught=None
    try:
        with redirect_stderr(stream):
            with namespace["route_context"]("native",Path("/scalar-only"),0,"candidate",{"phase":"training"},writer) as scope:
                if productive_primary is not None: raise productive_primary
                # This test ends the context without training: override only
                # its original no-owner audit, not cleanup/reporting behavior.
                scope.audit_raw=lambda:None
    except BaseException as error:
        caught=error
    finally:
        scope_type.close=original_close
    assert len(attempts)==1
    return caught,attempts[0]

# Independent reviewer reproduction against the REAL new context.
p=Primary("actual_training_primary");stream=io.StringIO()
caught,record=actual_case(None,OSError("actual_receipt_secondary"),p,stream)
assert caught is p and record["primary_failure_retained"] is True
assert caught._layer_shard_secondary_errors == [{"stage":"receipt","type":"OSError","message":"actual_receipt_secondary"}]
assert "receipt" in stream.getvalue() and "actual_receipt_secondary" in stream.getvalue()
checks.append("real receipt failure + failing primary.add_note retains primary, structured receipt detail and stderr fallback")

# Cleanup and writer are distinct retained errors, not first-error replacement.
p=Primary("actual_training_primary");stream=io.StringIO()
caught,record=actual_case(OSError("actual_cleanup_secondary"),OSError("actual_receipt_secondary"),p,stream)
assert caught is p
assert [x["stage"] for x in caught._layer_shard_secondary_errors]==["cleanup","receipt"]
assert all(text in stream.getvalue() for text in ("actual_cleanup_secondary","actual_receipt_secondary"))
assert len(stream.getvalue().encode())<=8192
checks.append("real cleanup and receipt double failure retains both stages and primary with bounded stderr")

# Without a productive error, first cleanup remains the thrown exception and
# the later receipt is attached rather than silently discarded.
cleanup=OSError("actual_cleanup_primary");stream=io.StringIO()
caught,record=actual_case(cleanup,OSError("actual_receipt_secondary"),None,stream)
assert caught is cleanup and record["completed"] is False and record["primary_failure_retained"] is False
assert [x["stage"] for x in caught._layer_shard_secondary_errors]==["cleanup","receipt"]
assert any("actual_receipt_secondary" in x for x in caught.__notes__)
checks.append("real no-productive-primary path raises first cleanup and retains later receipt")

p=Primary("actual_training_primary")
caught,record=actual_case(None,OSError("actual_receipt_secondary"),p,BrokenStderr())
assert caught is p and caught._layer_shard_secondary_errors[0]["stage"]=="receipt"
checks.append("real failing stderr preserves primary and structured secondary attachment")

p=Primary("actual_training_primary");stream=io.StringIO()
caught,record=actual_case(None,BrokenString("bad_string"),p,stream)
assert caught is p and caught._layer_shard_secondary_errors[0]["message"]=="<secondary message unavailable>"
assert "BrokenString" in stream.getvalue()
checks.append("real broken secondary string cannot replace productive primary")

# Ensure the actual byte cap also holds for maximally escaped retained messages.
p=Primary("bounded");stream=io.StringIO()
with redirect_stderr(stream): module.retain_secondaries(p,[("cleanup",OSError("\u0000"*4096)),("receipt",OSError("\u0000"*4096))])
assert len(stream.getvalue().encode())<=8192
assert all(stage in stream.getvalue() for stage in ("cleanup","receipt"))
checks.append("bounded stderr byte limit includes both stages with heavily escaped messages")

for suffix in ("training-binding-v2.py","training-binding-proof-v2.py","candidate-v2.py","candidate-v1.py",
               "training-binding-independent-review-v1.json"):
    ref(HERE/(PREFIX+suffix))
result={"schema":"sft31_layer_shard_binding_V2_secondary_failure_source_proof_v1","passed":True,
        "checks":checks,"focused_case_count":len(checks),"unchanged13cases_reused":ref(HERE/(PREFIX+"training-binding-proof-v1.json")),
        "V1_source":ref(module.V1),"whole_private_factory_inverse":True,"actual_function_signature_unchanged":True,
        "actual_layerprotocol_helper_training_functions_identical":True,"source_registry":list(READS.values()),
        "CPU":45,"math_threads":1,"elapsed_seconds":time.monotonic()-START,
        "peak_own_RSS_bytes":int(next(x.split()[1] for x in Path("/proc/self/status").read_text().splitlines()if x.startswith("VmHWM:")))*1024,
        "cost_limit":{"AS_bytes":768*2**20,"wall_seconds":120,"source_metadata_bytes":32*2**20},
        "indexed_source_metadata_bytes":sum(x["bytes"]for x in READS.values()),
        "framework_imports":0,"tensor_payload_bytes":0,"GPU_calls":0,"training_updates":0,
        "qualification":{x:False for x in ("numerical","pilot","broader_quality","performance","sustained","hardware_limit")}}
OUTPUT.write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps({"passed":True,"focused_cases":len(checks),"seconds":result["elapsed_seconds"],
                  "peak_RSS_bytes":result["peak_own_RSS_bytes"],"indexed_bytes":result["indexed_source_metadata_bytes"]}))
