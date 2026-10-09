"""Source-only candidate functions; no sampler installation or service action."""
import argparse
import ast
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import time

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT/'grpo_workstation_lab/adapters/native_current_head_capture_v1.py'
PREFIX = 'grpo31-ACTING-observer-profile-candidate-'


def source_function(name):
    source = SOURCE.read_text()
    return copy.deepcopy(next(node for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == name))


def one_scalar():
    node = source_function('independent_logprob'); original = copy.deepcopy(node)
    # The represented FP32 reduction and all input/no_grad guards are retained.
    predicate = node.body[-2]; returned = node.body[-1]
    expected = 'bool(torch.isfinite(value)) and float(value.item()) <= 0'
    if not isinstance(predicate, ast.Expr) or ast.unparse(predicate.value.args[0]) != expected:
        raise ValueError('Original finite/nonpositive predicate changed')
    if ast.unparse(returned) != 'return float(value.item())':
        raise ValueError('Original selected scalar return changed')
    node.body[-2:] = ast.parse('scalar = float(value.item())\nsource.require(math.isfinite(scalar) and scalar <= 0, "Independent FP32 current head density must be finite")\nreturn scalar').body
    inverse = copy.deepcopy(node); inverse.body[-3:] = [predicate, returned]
    if ast.dump(inverse, include_attributes=False) != ast.dump(original, include_attributes=False):
        raise ValueError('Original FP32 arithmetic/source inverse failed')
    return ast.fix_missing_locations(node)


def one_hash():
    node = source_function('observe_native_call'); original = copy.deepcopy(node)
    loops = [n for n in node.body if isinstance(n, ast.For)]
    target = loops[-1]
    records = [n for n in target.body if isinstance(n, ast.Assign)
        and [ast.unparse(t) for t in n.targets] == ['record']]
    if len(records) != 1: raise ValueError('Exactly one original raw CURRENT record')
    record = records[0]; index = target.body.index(record)
    if ast.unparse(target.body[index-2]) != "source.require(before == after, 'Current raw logits changed during ordinary sampling')":
        raise ValueError('Unchanged exact byte-equality guard must precede SHA reuse')
    values = record.value.values; keys = [key.value for key in record.value.keys]
    changed = []
    for key, expected in [('raw_logits_sha256_before', 'hashlib.sha256(before).hexdigest()'),
        ('raw_logits_sha256_after', 'hashlib.sha256(after).hexdigest()')]:
        i = keys.index(key)
        if ast.unparse(values[i]) != expected: raise ValueError('Original full-row SHA changed')
        changed.append((i, values[i])); values[i] = ast.Name(id='unchanged_row_sha256', ctx=ast.Load())
    target.body.insert(index, ast.parse('unchanged_row_sha256 = hashlib.sha256(before).hexdigest()').body[0])
    inverse = copy.deepcopy(node); inverse_loop = [n for n in inverse.body if isinstance(n, ast.For)][-1]
    inverse_loop.body.pop(index)
    inverse_record = inverse_loop.body[index]
    for i, value in changed: inverse_record.value.values[i] = value
    if ast.dump(inverse, include_attributes=False) != ast.dump(original, include_attributes=False):
        raise ValueError('Original full-row witness/source inverse failed')
    return ast.fix_missing_locations(node)


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--source-proof', action='store_true')
    args = parser.parse_args()
    if not args.source_proof: print('DEFAULT_OFF'); return
    if os.sched_getaffinity(0) != {45}: raise ValueError('Bounded CPU45 source proof only')
    began = time.monotonic(); scalar, hashed = one_scalar(), one_hash()
    for node in (scalar, hashed): compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), 'exec')
    values = [-math.inf, -1.0, -0.0, 0.0, 1.0, math.inf, math.nan]
    if not all((math.isfinite(value) and value <= 0) == (math.isfinite(float(value)) and float(value) <= 0) for value in values):
        raise ValueError('Original finite/nonpositive accepted scalar set changed')
    output = HERE/(PREFIX+'source-proof-v1.json')
    packet = dict(schema='ACTING_observer_source_preserving_candidate_proposals_v1', default_off=True,
        dispatch_admitted=False, actual_wall_stage_analysis_required=True,
        original_source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        proposal_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        proposals={
            'one_full_row_SHA': dict(source=ast.unparse(hashed), original_source_inverse_exact=True,
                raw_pre_and_post_copy_and_exact_equality_guard_preserved=True,
                stored_before_and_after_SHA_values_mathematically_identical=True,
                changed_hash_constructor_count='N instead of original2N; declare in a NEW candidate reader only',
                maximal_saving='Half of measured original full_row_SHA256_constructor wall; await qualified wall analysis.'),
            'one_head_scalar': dict(source=ast.unparse(scalar), original_source_inverse_exact=True,
                represented_FP32_selected_logit_minus_logsumexp_arithmetic_unchanged=True,
                input_no_grad_finite_nonpositive_and_output_scalar_guards_preserved=True,
                finite_NaN_Inf_signed_zero_acceptance_source_check=True,
                original_scalar_transfers='torch.isfinite boolean transfer, then two value.item transfers for finite nonpositive success',
                candidate_scalar_transfers='One value.item transfer; finite/nonpositive predicate on the exact FP32-represented Python float',
                maximal_saving='Unknown portion of measured original independent_FP32_head_math_and_scalar_sync stage; ranges resolves debt.')},
        original_sampling_q_thinking_seeds_lifetimes_and_terminal_contract_unchanged=True,
        durable_writes_or_source_checks_removed=False, raw_copy_or_witness_omissions=False,
        current_thresholds={'mean_abs': .02, 'max_abs': .10},
        new_actual_GPU_numeric_or_performance_evidence=False,
        missing_before_fresh_GPU_admission=['Qualified wall stage-analysis C0 decision',
            'New create-only service identity/private_TMP/port and actual builder output',
            'Root authority/queue/source closure and a NEW candidate all-witness reader',
            'Exact fixed original body and selected token/CURRENT checks after candidate C0'],
        GPU_HTTP_service_framework_model_payload_calls=0,
        CPU=dict(affinity=[45], seconds=time.monotonic()-began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    with output.open('x') as stream: json.dump(packet, stream, sort_keys=True, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps(dict(path=str(output), sha256=hashlib.sha256(output.read_bytes()).hexdigest())))


if __name__ == '__main__': main()
