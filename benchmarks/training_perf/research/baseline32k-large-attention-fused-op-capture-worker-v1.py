"""Original native warmup/reset/one-update screen with two bounded fixtures."""
from functools import partial
import hashlib
import importlib.util
import os
from pathlib import Path
from types import FunctionType

HERE = Path(__file__).resolve().parent
ENTRY = Path(__file__).resolve()
PREP = HERE / "baseline32k-large-attention-fused-op-capture-PREP-v1.json"
AP = HERE / "baseline32k-large-attention-fused-op-capture-admitted-v1.json"
BASE = HERE / "baseline32k-large-SFT600-observer-worker-v1.py"
BASE_SHA = "b2c79947d10eb88b27db399d81a9ba2630f6b459afec107bf6fae8c373128134"


def load(path,name):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


if hashlib.sha256(BASE.read_bytes()).hexdigest() != BASE_SHA:
    raise ValueError("Frozen native one-update observer capacity source")
base = load(BASE,"private_frozen_native_capacity_capture_basis")
capture_source = load(HERE/"baseline32k-large-attention-fused-op-capture-v1.py","private_native_KV_fixture_capture")
native, observer = base.native, base.observer
require, read, write, sha, ROOT, STAGE, OBSERVER = base.require, base.read, base.write, base.sha, base.ROOT, base.STAGE, base.OBSERVER


def validate_plan(prep,plan):
    require(prep.get("fixture_capture") == plan.get("fixture_capture") == capture_source.TARGET,
        "Exact bounded rank2/layer59 native warmup fixture capture")
    return base.validate_plan(prep,plan)


namespace = dict(base.namespace, ENTRY=ENTRY, PREP=PREP, AP=AP, validate_plan=validate_plan)
for name in ("admission","queue_sources","rank_leases"):
    function = getattr(base,name)
    namespace[name] = FunctionType(function.__code__,namespace,name,function.__defaults__,function.__closure__)
admission, queue_sources, rank_leases = (namespace[name] for name in ("admission","queue_sources","rank_leases"))
original_run = FunctionType(base.original_run.__code__,namespace,"run",base.original_run.__defaults__,base.original_run.__closure__)


def run(plan,output):
    rank = int(os.environ["LOCAL_RANK"])
    capture = capture_source.Capture(plan,Path(output)/"rank2.attention-fixtures",rank,enabled=True)
    namespace["attention_binding"] = capture_source.bind_attention(native.attention_binding,capture)
    bridge = base.Bridge(plan,output,rank)
    return base.bind_run(original_run,bridge)(plan,output)


namespace["run"] = run
main = FunctionType(base.native.main.__code__,namespace,"main",base.native.main.__defaults__,base.native.main.__closure__)
if __name__ == "__main__":
    main()
