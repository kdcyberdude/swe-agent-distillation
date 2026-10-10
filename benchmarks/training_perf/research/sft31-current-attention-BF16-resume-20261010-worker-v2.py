"""Default-off four-call global operation fork; no framework import at load."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = "sft31-current-attention-BF16-resume-20261010-"
CANDIDATE = HERE / (PREFIX + "candidate-v2.py")
RESIDENT = HERE / "sft31-current-GPU-resident-backward-resume-20261010-candidate-v1.py"
PRIOR = HERE / "sft31-current-GPU-resident-backward-resume-20261010-worker-v1.py"
HEAD = HERE / "sft31-current-attention-head-parallelism-resume-20261010-v1.py"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def admission(path, output):
    plan = json.loads(path.read_text())
    card = plan["GPU"]["index"]
    prep_path = HERE / (PREFIX + f"preparation-gpu{card}-v2.json")
    prep = json.loads(prep_path.read_text())
    require(card in (0, 3) and path.resolve() == HERE / (PREFIX + f"admitted-plan-gpu{card}-v2.json"),
            "Exact root-owned card-specific admission")
    require(prep["default_off"] and not prep["dispatch_allowed"]
            and not plan["default_off"] and plan["dispatch_allowed"]
            and set(plan) == set(prep) | {"root_source_admission"}
            and all(plan[k] == v for k, v in prep.items() if k not in ("default_off", "dispatch_allowed")),
            "Protected pre-output precision policy, source and cost")
    require(output.resolve() == ROOT / "benchmarks/results/training_perf/gpu_queue/jobs" / plan["job_label"] / "worker",
            "Exact fresh owned output")
    for name, digest in plan["source_sha256"].items():
        require(sha(name) == digest, "Pinned source/metadata: " + name)
    review = plan["root_source_admission"]
    require(sha(review["path"]) == review["sha256"]
            and json.loads(Path(review["path"]).read_text())["source_review_passed"], "Actual root review")
    producer = json.loads(Path(plan["retained_reference_producer"]["path"]).read_text())
    reference = plan["retained_references"]["global"]
    require(producer["owned_allocator_cleanup_pass"] and producer["numerical_qualified"] is False
            and next(c["reference"] for c in producer["cases"] if c["kind"] == "global") == reference,
            "Retained reference producer with historical numerical holds")
    original = json.loads(Path(plan["original_reference_AP"]["path"]).read_text())
    require(original["capture_join"]["metadata"]["global"] == plan["metadata"]["global"]
            and original["numerical_policy"] == plan["reference_numerical_policy"],
            "Exact represented-input, scalar, original mask/math and FP32-reference join")
    provenance = json.loads(Path(plan["capture_provenance"]["path"]).read_text())
    require(provenance["capture_provenance_passed"] and provenance["root_capture_review_eligible"],
            "Actual closed capture provenance")
    require(plan["precision_variants"] == ["BF16"] and plan["full_operations"] == 2
            and plan["metadata"].keys() == {"global"}, "Global first, at most eight operations/card")
    for control in plan["retained_V1_FP32_controls"]:
        for item in control["pins"].values():
            require(sha(item["path"]) == item["sha256"], "Actual V1 control/failure metadata integrity")
        result = json.loads(Path(control["pins"]["result"]["path"]).read_text())
        require(result["flags_restored"] and result["owned_allocator_cleanup_pass"]
                and result["primary_error"]["message"] == "One exact original v8 nested grad seam"
                and [v["precision"] for c in result["cases"] for v in c["variants"]] == ["FP32"],
                "Retained V1 two-operation FP32 control and pre-BF16 binding failure only")
    return plan


def backend(native, precision):
    resident = load(RESIDENT, "owned_current_c98_resident").create(native, 32)
    resident._accumulator_device = resident._gradient_return_stage = "gpu"
    if precision == "FP32":
        return resident
    require(precision == "BF16", "Explicit precision arm")
    return load(CANDIDATE, "owned_BF16_precision").create(resident, enabled=True)


def precision_errors(torch, value, reference, name):
    # New pre-output BF16 screen; no FP64 reference or contractions.
    x, r = value.float(), reference.float()
    require(x.shape == r.shape and bool(torch.isfinite(x).all()) and bool(torch.isfinite(r).all()), "Finite precision metrics")
    diff = (x-r).abs()
    rms = r.square().mean().sqrt()
    tiny = torch.finfo(torch.float32).tiny
    relative = float((x-r).norm() / r.norm().clamp_min(tiny))
    magnitude = r.to(torch.bfloat16).float().abs()
    _, exponent = torch.frexp(magnitude)
    ulp = torch.ldexp(torch.ones_like(r), torch.where(magnitude == 0,
        torch.full_like(exponent, -133), (exponent-8).clamp_min(-133)))
    limit = 4 * ulp + .005 * rms + 32 * torch.finfo(torch.float32).eps * rms
    bad = diff > limit
    rr, xx = r.reshape(-1, r.shape[-1]), x.reshape(-1, x.shape[-1])
    zero = (rr == 0).all(-1)
    zero_bad = zero & (xx != 0).any(-1)
    row_relative = (xx-rr).norm(dim=-1) / rr.norm(dim=-1).clamp_min(tiny)
    relative_cap, row_cap = (.01, .02) if name == "Y" else (.02, .05)
    row_bad = (~zero) & (row_relative > row_cap)
    coordinates = torch.nonzero(bad, as_tuple=False)[:32]
    indices = coordinates.to("cpu").tolist()
    significant = [{"coordinate": i, "value": float(x[tuple(i)]), "reference": float(r[tuple(i)]),
                    "abs_error": float(diff[tuple(i)]), "limit": float(limit[tuple(i)])} for i in indices]
    quantiles = torch.quantile(row_relative, torch.tensor([.5, .95, .99], device=r.device)).to("cpu").tolist()
    return dict(relative_L2=relative, max_abs=float(diff.max()), coordinate_failures=int(bad.sum()),
        row_failures=int(row_bad.sum()), row_relative_L2_p50_p95_p99=quantiles,
        exact_zero_rows=int(zero.sum()), exact_zero_row_failures=int(zero_bad.sum()),
        first32_significant_coordinate_outliers=significant, finite=True,
        passed=relative <= relative_cap and not bool(bad.any()) and not bool(row_bad.any()) and not bool(zero_bad.any()),
        scope="New common-forward/BF16-VJP operation screen only; historical native/reference failures stay held")


# Reuse the retained four-stage operation, strict lifecycle and cleanup runner.
# All imported helpers are stdlib; framework imports occur only in admitted run.
require(sha(PRIOR) == "c392305ca9e3f0648d7504b8c4ffb0ac2e71b2f81e350ca1be589e5cd074d1fe", "Frozen resident helper")
require(sha(HEAD) == "cb8f239d3a59df35e806eeaafa2fc14195e7958106b5320742839aabd9bad185", "Frozen runner")
prior = load(PRIOR, "held_precision_resident_helpers")
source = HEAD.read_text()
node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "run")
original_run = "".join(source.splitlines(keepends=True)[node.lineno-1:node.end_lineno])
RUN_SEAMS = (
    ("90", "60", 3),
    ("plan = admission(path)", "plan = admission(path, output)", 1),
    ("inherited_leases((3,))", "inherited_leases((plan['GPU']['index'],))", 1),
    ("[props.major, props.minor] == [8, 9]", "[props.major, props.minor] == plan['GPU']['capability']", 1),
    ("for heads in plan['head_chunks']:", "for precision in plan['precision_variants']:", 1),
    ("private_backend(native, heads)", "private_backend(native, precision)", 1),
    ("rank=3, mode='control' if heads == 4 else 'candidate'", "rank=plan['GPU']['index'], mode='control' if precision == 'FP32' else 'candidate'", 1),
    ("kind + '-heads' + str(heads) + '-trace.json'", "kind + '-' + precision + '-trace.json'", 1),
    ("dict(head_chunk=heads, unprofiled_host_seconds_diagnostic=unprofiled_seconds,",
     "dict(head_chunk=32, precision=precision, unprofiled_host_seconds_diagnostic=unprofiled_seconds,", 1),
    ("retained_FP32_reference=base.errors(torch, results[name], reference[name], paired=False),",
     "retained_FP32_reference_legacy_diagnostic=base.errors(torch, results[name], reference[name], paired=False),\n                        predeclared_BF16_precision_screen=precision_errors(torch, results[name], reference[name], name),", 1),
    ("strict4_pair_diagnostic=base.errors", "legacy_1e6_pair_diagnostic_only=base.errors", 1),
    ("entry['original_forward_code_unchanged'] = backend.tiled_attention_forward.__code__ is native.tiled_attention_forward.__code__",
     "entry['common_forward_and_VJP_precision_changed'] = precision == 'BF16'\n                entry['outer_forward_entry_code_preserved'] = backend.tiled_attention_forward.__code__ is native.tiled_attention_forward.__code__", 1),
    ("if heads == 4:", "if precision == 'FP32':", 1),
    ("                    strict_scope=scope.finish(True), metrics={})\n                scope = None",
     "                    strict_scope=scope.finish(True), metrics={})\n"
     "                if precision == 'BF16':\n"
     "                    require(all(entry['strict_scope'].get(k) == v for k, v in plan['actual_BF16_strict_runtime_guard_required'].items()), 'Actual two-operation strict counts/flags/descriptor restoration')\n"
     "                    require(backend._precision_ledger == {'forward_SDPA_BF16_calls': 16, 'nested_SDPA_BF16_calls': 4, 'incoming_VJP_BF16_hooks': 4}, 'Actual BF16 operands/output/incoming VJP and both complete-operation counts')\n"
     "                    entry['actual_SDPA_dtype_ledger'] = dict(backend._precision_ledger)\n"
     "                scope = None", 1),
    ("ACTUAL_SM89_STRICT_HEAD_PARALLELISM_SCREEN_COMPLETE_ALL_QUALIFICATION_HELD",
     "ACTUAL_GLOBAL_BF16_PRECISION_OPERATION_SCREEN_COMPLETE_ALL_QUALIFICATION_HELD", 1),
    ("full_operations_completed=8", "full_operations_completed=2", 1),
    ("legacy_1e6_pair_diagnostic_only=base.errors(torch, results[name],\n"
     "                            (results if control is None else control)[name], paired=True),",
     "legacy_1e6_pair_diagnostic_only=None,", 1),
    ("output / 'head-screen.json'", "output / 'BF16-precision-screen.json'", 1),
    ("scope='Unchanged native forward; private backward32 changes head grouping and repeated-KV chunk limits. '\n                  'Strict4 pairs use old residency tolerance only as diagnostics; this arithmetic change needs fresh qualification. '\n                  'One unprofiled then profiled operation per variant, not ABBA or whole-training performance. '\n                  'Retained independent FP32 reference uncertainty and prior absolute/zero failures remain held.'",
     "scope='Global genuine D512 represented BF16 QKV/gO; common-forward and partial VJP precision changes. '\n                  'Original causal mask/scales/chunks, forward head grouping and reverse outer FP32 KV sums retained. '\n                  'Retained operation save_on_cpu differs from current resident training; timing is diagnostic only. '\n                  'Predeclared BF16 screens and old1e-6 diagnostics never waive historical failures or promote qualification.'", 1),
)
rendered_run = original_run
for before, after, count in RUN_SEAMS:
    require(rendered_run.count(before) == count, "Exact operation runner seam")
    rendered_run = rendered_run.replace(before, after)
inverse = rendered_run
for before, after, count in reversed(RUN_SEAMS):
    require(inverse.count(after) == count, "Exact runner inverse")
    inverse = inverse.replace(after, before)
require(inverse == original_run, "Whole retained runner inverse")
namespace = {**vars(prior.scaffold), "HERE": HERE, "ROOT": ROOT, "admission": admission,
             "private_backend": backend, "load": prior.owned_load, "precision_errors": precision_errors}
exec(compile(rendered_run, str(Path(__file__)) + ":private_precision_runner", "exec"), namespace)
run = namespace["run"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_GPU_calls":0}')
    else:
        require(args.plan and args.output, "Explicit root-admitted operation arguments")
        run(args.plan, args.output)
