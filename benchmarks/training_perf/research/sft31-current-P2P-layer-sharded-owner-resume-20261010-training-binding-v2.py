"""Immutable V1 reuse with bounded cleanup/receipt secondary retention only."""
import ast
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys

V1 = Path(__file__).resolve().with_name("sft31-current-P2P-layer-sharded-owner-resume-20261010-training-binding-v1.py")
V1_SHA = "d5640c8f91029939c1a27f91bdf1b32a56ec3be84d78555dc08911d6c34a6edb"
if hashlib.sha256(V1.read_bytes()).hexdigest() != V1_SHA:
    raise ValueError("Frozen V1 source pin changed")
spec = importlib.util.spec_from_file_location("frozen_actual_layer_binding_V1", V1)
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)
helper_source, training_source = baseline.helper_source, baseline.training_source
LayerProtocol = baseline.LayerProtocol
RAW_BYTES, LOCAL_BYTES, LAYER_BYTES, CAP = baseline.RAW_BYTES, baseline.LOCAL_BYTES, baseline.LAYER_BYTES, baseline.CAP


def retain_secondaries(primary, secondaries):
    # Exactly two bounded stages exist: scope cleanup and receipt writing.
    anchor = primary if primary is not None else secondaries[0][1]
    records = []
    for stage, error in secondaries[:2]:
        try:
            message = str(error)[:512]
        except BaseException:
            message = "<secondary message unavailable>"
        records.append({"stage": stage, "type": type(error).__name__, "message": message})
    try:
        anchor._layer_shard_secondary_errors = records
    except BaseException:
        pass
    failed_note = False
    for record in records:
        try:
            anchor.add_note("Layer-shard secondary: " + json.dumps(record, ensure_ascii=True))
        except BaseException:
            failed_note = True
    if failed_note:
        # A failing add_note must not silence both real secondary stages.
        # The worker/controller retain stderr; bytes are capped, even for Unicode.
        payload = "Layer-shard secondary fallback: " + json.dumps(records, ensure_ascii=True)
        bounded = payload.encode("utf8", errors="replace")[:8191].decode("utf8", errors="ignore") + "\n"
        try:
            sys.stderr.write(bounded)
        except BaseException:
            pass  # Preserve primary; structured exception attachment remains.


TAIL_BEFORE = '            if secondary is not None:\n                if primary is None:\n                    raise secondary\n                try:\n                    primary.add_note("Layer-shard cleanup secondary: " + repr(secondary)[:4096])\n                except BaseException:\n                    pass'
TAIL_AFTER = '            if secondaries:\n                _retain_layer_shard_secondaries(primary, secondaries)\n                if primary is None:\n                    raise secondaries[0][1]'
SEAMS = (("            secondary = None", "            secondaries = []"),
         ("                completed, secondary = False, error", "                completed = False\n                secondaries.append(('cleanup', error))"),
         ("                secondary = secondary or error", "                secondaries.append(('receipt', error))"),
         (TAIL_BEFORE, TAIL_AFTER))


def corrected_source(source):
    current = source
    for before, after in SEAMS:
        baseline.require(current.count(before) == 1 and after not in current, "Exact private V2 secondary seam")
        current = current.replace(before, after, 1)
    inverse = current
    for before, after in reversed(SEAMS):
        baseline.require(inverse.count(after) == 1, "Exact V2 secondary inverse")
        inverse = inverse.replace(after, before, 1)
    baseline.require(inverse == source, "Entire actual Scope/stream/phase/codec/factory source inverse")
    ast.parse(current)
    return current


_namespace = {**vars(baseline), "_retain_layer_shard_secondaries": retain_secondaries}
exec(compile(corrected_source(inspect.getsource(baseline.make_scope_module)),
             str(Path(__file__).resolve()) + ":private_secondary_inverse", "exec"), _namespace)
make_scope_module = _namespace["make_scope_module"]
