"""Default-off local two-operation packet; no framework import at load."""
import hashlib
from pathlib import Path

GLOBAL = Path(__file__).resolve().parent / "sft31-current-attention-BF16-resume-20261010-worker-v3.py"
GLOBAL_SHA = "b77a39caee67ef6d464b470de630ffea17de7702457fe9e21d4dec38a291e94a"

def choose_diagnostic_rows(zero_failures, zero_rows, worst_nonzero_rows):
    # Priority: failing zero-reference rows, then other zero rows (32 total),
    # then worst nonzero rows (32). Identity/dedup preserves this order.
    selected, zero_count = [], 0
    for index in list(zero_failures)[:32] + list(zero_rows)[:32]:
        if index not in selected and zero_count < 32:
            selected.append(index)
            zero_count += 1
    for index in list(worst_nonzero_rows)[:32]:
        if index not in selected:
            selected.append(index)
    if len(selected) > 64:
        raise ValueError("Bounded diagnostic rows")
    return selected

def row_coordinate(index, shape):
    coordinate = []
    for extent in reversed(shape):
        coordinate.append(index % extent)
        index //= extent
    if index:
        raise ValueError("Original row shape index")
    return list(reversed(coordinate))

def local_row_diagnostics(torch, xx, rr, zero, zero_bad, relative, name, shape):
    # Metrics only: no threshold or candidate arithmetic is changed.
    zero_failures = torch.nonzero(zero_bad, as_tuple=False).flatten()[:32].to("cpu").tolist()
    zero_rows = torch.nonzero(zero, as_tuple=False).flatten()[:32].to("cpu").tolist()
    scores = torch.where(zero, torch.full_like(relative, -float("inf")), relative)
    order = torch.topk(scores, k=min(32, scores.numel()), largest=True, sorted=True).indices
    order = order[~zero[order]].to("cpu").tolist()
    selected = choose_diagnostic_rows(zero_failures, zero_rows, order)
    ref_norm, value_norm = rr.norm(dim=-1), xx.norm(dim=-1)
    error_norm = (xx-rr).norm(dim=-1)
    max_abs = (xx-rr).abs().amax(dim=-1)
    rows = []
    # Original result shape is recovered from the actual reference argument.
    row_shape = shape[:-1]
    for index in selected:
        coordinate = row_coordinate(index, row_shape)
        is_zero = bool(zero[index])
        rows.append(dict(row_coordinate=coordinate,
            sequence_position=coordinate[1 if name == "Y" else 2],
            sequence_axis="query" if name in ("Y","gQ") else "key",
            reference_exact_zero=is_zero, candidate_exact_zero=bool((xx[index] == 0).all()),
            reference_row_L2=float(ref_norm[index]), candidate_row_L2=float(value_norm[index]),
            error_row_L2=float(error_norm[index]), max_absolute_residual=float(max_abs[index]),
            relative_row_L2=None if is_zero else float(relative[index]),
            selection="zero_reference" if is_zero else "worst_nonzero_relative"))
    # Count first-token versus other zero-row failures without exporting tensors.
    sequence_length = shape[1 if name == "Y" else 2]
    flat = torch.arange(zero.numel(), device=zero.device, dtype=torch.int64)
    position = (flat // shape[2]) % sequence_length if name == "Y" else flat % sequence_length
    first = position == 0
    return dict(max_retained_rows=64, retained_rows=rows,
        reference_zero_rows=int(zero.sum()), reference_zero_failures=int(zero_bad.sum()),
        reference_zero_first_position_rows=int((zero & first).sum()),
        reference_zero_first_position_failures=int((zero_bad & first).sum()),
        reference_zero_other_position_rows=int((zero & ~first).sum()),
        reference_zero_other_position_failures=int((zero_bad & ~first).sum()),
        truncated_zero_reference_rows=int(zero.sum()) > sum(r["reference_exact_zero"] for r in rows),
        sequence_axis="query" if name in ("Y","gQ") else "key",
        diagnostic_only=True, acceptance_thresholds_changed=False)

SOURCE_SEAMS = (
    ('PREFIX = "sft31-current-attention-BF16-resume-20261010-"',
     'PREFIX = "sft31-current-attention-BF16-local-resume-20261010-"', 1),
    ('CANDIDATE = HERE / (PREFIX + "candidate-v3.py")', 'CANDIDATE = HERE / (PREFIX + "candidate-v1.py")', 1),
    ("preparation-gpu{card}-v3.json", "preparation-gpu{card}-v1.json", 1),
    ("admitted-plan-gpu{card}-v3.json", "admitted-plan-gpu{card}-v1.json", 1),
    ('["global"]', '["local"]', 3),
    ('== "global"', '== "local"', 1),
    ('{"global"}', '{"local"}', 1),
    ("Global first, at most eight operations/card", "Exact local D256 cohort, at most eight operations/card", 1),
    ("ACTUAL_GLOBAL_BF16_PRECISION_OPERATION_SCREEN_COMPLETE_ALL_QUALIFICATION_HELD",
     "ACTUAL_LOCAL_BF16_PRECISION_OPERATION_SCREEN_COMPLETE_ALL_QUALIFICATION_HELD", 1),
    ("Global genuine D512 represented BF16 QKV/gO", "Local D256/groups2/window1024 represented BF16 QKV/gO", 1),
    ('    return dict(relative_L2=relative, max_abs=float(diff.max()), coordinate_failures=int(bad.sum()),',
     '    row_diagnostics = local_row_diagnostics(torch, xx, rr, zero, zero_bad, row_relative, name, tuple(r.shape))\n'
     '    return dict(row_diagnostics=row_diagnostics, relative_L2=relative, max_abs=float(diff.max()), coordinate_failures=int(bad.sum()),', 1),
)
global_source = GLOBAL.read_text()
if hashlib.sha256(global_source.encode()).hexdigest() != GLOBAL_SHA:
    raise ValueError("Frozen global V3 worker pin")
local_source = global_source
for before, after, count in SOURCE_SEAMS:
    if local_source.count(before) != count:
        raise ValueError("Exact local source seam")
    local_source = local_source.replace(before, after)
source_inverse = local_source
for before, after, count in reversed(SOURCE_SEAMS):
    if source_inverse.count(after) != count:
        raise ValueError("Exact local source inverse")
    source_inverse = source_inverse.replace(after, before)
if source_inverse != global_source:
    raise ValueError("Whole global worker source inverse")
_namespace = dict(__name__=__name__, __file__=__file__, local_row_diagnostics=local_row_diagnostics)
exec(compile(local_source, __file__ + ":private_local_operation", "exec"), _namespace)
globals().update({k:v for k,v in _namespace.items() if not k.startswith("__")})
