"""Held PP1 BASE capacity and original SUMMARY request on one genuine owner."""
import argparse
import ast
import copy
import hashlib
import json
import math
from pathlib import Path
import resource
import signal
import time
from types import FunctionType

import grpo31_actor_gpu5_phase_resume_20261008 as original
import grpo31_TRAIN7_service_resume_20261008 as service
from grpo31_base_epoch_remaining_binder_seed5_supervisor_v5_resume_20261008 import known_launch_identity

HERE = Path(__file__).resolve().parent
PREFIX = 'grpo31-shared-BASE-first-decision-resume-20261008'
PREPARATION = HERE / (PREFIX + '-preparation-v1.json')
ACTUAL = HERE / (PREFIX + '-admitted-plan-v1.json')
TEMPLATE = HERE / (PREFIX + '-held-service-template-v1.json')
OPERAND = HERE / (PREFIX + '-original-SUMMARY-operand-v1.json')
KIND = 'grpo31_shared_immutable_BASE_PP1_ROLE_first_decision_v1'


def sha(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream, 'sha256').hexdigest()


def operand():
    value = json.loads(OPERAND.read_text()); plan = json.loads(PREPARATION.read_text())
    if sha(OPERAND) != plan['original_SUMMARY_operand']['sha256']:
        raise ValueError('Original fixed SUMMARY operand changed')
    body = json.loads(value['request_body_utf8'])
    if not (hashlib.sha256(value['request_body_utf8'].encode()).hexdigest() == value['request_body_sha256']
        and json.dumps(body).encode() == value['request_body_utf8'].encode()
        and body['model'] == service.d.MODEL.name and body['n'] == 1 and body['max_tokens'] == 2048
        and body['seed'] == 2026092900 and body['stream'] is False
        and body['chat_template_kwargs'] == {'enable_thinking': False}
        and len(value['baseline_prompt_token_ids']) + body['max_tokens'] <= 32768):
        raise ValueError('Exact genuine first SUMMARY body/seed/original32k ceiling required')
    return value


def summary_request(manifest, output, body_path):
    # This additional diagnostic role never enters the original dual-owner collector.
    scope['admit'](ACTUAL)
    value = operand()
    if Path(body_path).read_bytes() != value['request_body_utf8'].encode():
        raise ValueError('Exact archived original SUMMARY wire body required')
    return summary_request_body(manifest, output, body_path=body_path, capacity=False)


def summary_gate(output, manifest):
    d = service.d; value = operand(); body = d.read(output / 'request.json'); response = d.read(output / 'response.json')
    transport = d.read(output / 'transport.json'); owner = d.read(Path(manifest['resource_request']['artifact_root']) / 'parent_owned_v1.json')
    choices = response.get('choices', []); original_body = json.loads(value['request_body_utf8'])
    d.require(body == original_body and response['model'] == d.MODEL.name and len(choices) == 1,
        'Actual original frozen SUMMARY body and same BASE alias')
    choice = choices[0]; prompt = response.get('prompt_token_ids'); tokens = choice.get('token_ids')
    entries = choice.get('logprobs', {}).get('content'); vocabulary = d.read(d.MODEL / 'config.json')['text_config']['vocab_size']
    d.require(prompt == value['baseline_prompt_token_ids'] and isinstance(tokens, list) and 0 < len(tokens) <= 2048
        and len(prompt) + len(tokens) <= 32768 and isinstance(entries, list) and len(entries) == len(tokens)
        and all(type(token) is int and 0 <= token < vocabulary for token in prompt + tokens)
        and all(type(row['logprob']) in (int, float) and math.isfinite(row['logprob']) and row['logprob'] <= 0 for row in entries)
        and response['usage']['prompt_tokens'] == len(prompt) and response['usage']['completion_tokens'] == len(tokens)
        and transport['owner'] == owner and d.sha(output / 'request-body.raw.json') == value['request_body_sha256'],
        'Original tokenizer/rendered input, finite raw SUMMARY scores and identical actual physical owner')
    contract = dict(kind=KIND, physical_owner=owner, policy=dict(version='base', alias=d.MODEL.name,
        checkpoint='kaggle:google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2'),
        ACTING=dict(role='ACTING_capacity_only', owner=owner, request=str(output.parent / 'capacity/request.json')),
        SUMMARY=dict(role='frozen_compactor', owner=owner, request=str(output / 'request.json')),
        same_real_physical_owner_explicit=True, zero_adapter_BASE_required=True,
        original_distinct_owner_binding_eligible=False, original_collectors_or_validators_modified=False,
        rendered_memory_max_tokens=8192, combined_token_ceiling=32768, proposal_max_tokens=2048,
        numerical_PP3_to_PP1_SUMMARY_qualification=False, whole_cycle_or_quality_qualified=False)
    d.write(output / 'shared-role-actual-owner-contract.json', contract)
    return dict(response_id=response['id'], prompt_tokens=len(prompt), output_tokens=len(tokens),
        original_SUMMARY_request=value['original_HTTP_record'], raw_behavior_logprobs=[row['logprob'] for row in entries],
        shared_role_actual_owner_contract=contract, optimizer_admission=False, K6_admission=False,
        strict_native_density_qualified=False, SUMMARY_density_qualified=False,
        numerical_PP3_to_PP1_SUMMARY_qualification=False, quality_qualified=False)


def prepared():
    namespace = dict(original.__dict__, __file__=str(Path(__file__).resolve()), actor=service, d=service.d,
        PREPARATION=PREPARATION, TEMPLATE=TEMPLATE, SETUP_SECONDS=220, CAPACITY_SECONDS=50,
        SHORT_SECONDS=180, CLEANUP_SECONDS=45, known_launch_identity=known_launch_identity)
    for name, value in original.__dict__.items():
        if isinstance(value, FunctionType) and value.__globals__ is original.__dict__:
            function = FunctionType(value.__code__, namespace, value.__name__, value.__defaults__, value.__closure__)
            function.__kwdefaults__ = value.__kwdefaults__; namespace[name] = function
    tree = ast.parse(Path(original.__file__).read_text())
    functions = [copy.deepcopy(node) for node in tree.body if isinstance(node, ast.FunctionDef)
        and node.name in ('admit', 'inherited_queue_lease', 'execute')]
    inverse = copy.deepcopy(functions); changes = []; counts = {}
    def change(node, field, new, label):
        changes.append((node, field, getattr(node, field))); setattr(node, field, new); counts[label] = counts.get(label, 0) + 1
    for function in functions:
        for node in ast.walk(function):
            if isinstance(node, ast.Constant):
                if node.value == 'grpo31-actor-gpu5-resume-20261008-admitted-plan-v2.json':
                    change(node, 'value', ACTUAL.name, 'actual_plan_route')
                elif function.name == 'inherited_queue_lease' and node.value == 900:
                    change(node, 'value', 3600, 'queue_drain_envelope')
                elif function.name == 'execute' and node.value == 880:
                    change(node, 'value', 3500, 'controller_drain_envelope')
                elif function.name == 'execute' and node.value == 'short':
                    change(node, 'value', 'summary', 'SUMMARY_request_route')
                elif function.name == 'execute' and node.value == 'grpo31_actor_gpu5_phase_result_v1':
                    change(node, 'value', KIND, 'explicit_shared_role_result_scope')
                elif function.name == 'execute' and node.value == 'current31b_balanced_capacity_and_raw_short_request_complete':
                    change(node, 'value', 'current31b_full_prefill_and_original_SUMMARY_shared_owner_first_decision_complete', 'explicit_first_decision_status')
            if function.name == 'execute' and isinstance(node, ast.Attribute) and node.attr == 'balanced_gate':
                change(node, 'attr', 'full_prefill_gate', 'original_full_prefill_gate')
            if function.name == 'execute' and isinstance(node, ast.keyword):
                if node.arg == 'hard_service_lifetime_seconds': change(node, 'value', ast.Constant(3300), 'original_service_lifetime')
                elif node.arg == 'hard_stop_seconds': change(node, 'value', ast.Constant(30), 'original_service_stop')
                elif node.arg == 'short': change(node, 'arg', 'summary', 'explicit_SUMMARY_result_field')
            if function.name == 'execute' and isinstance(node, ast.Call) and ast.unparse(node.func) == 'p.identity':
                change(node, 'func', ast.Name(id='known_launch_identity', ctx=ast.Load()), 'known_returned_invocation_identity')
                change(node, 'args', [ast.Name(id='p', ctx=ast.Load()), *node.args[1:]], 'identity_support_argument')
                change(node, 'keywords', [*node.keywords,
                    ast.keyword(arg='deadline', value=ast.parse('min(began + 100, service_launch_monotonic + 15)', mode='eval').body),
                    ast.keyword(arg='audit_path', value=ast.parse("out / 'owner-identity-capture-v1.json'", mode='eval').body)], 'identity_original_deadline')
        if function.name == 'execute':
            block = next(node for node in function.body if isinstance(node, ast.Try)).body
            index = next(index for index, node in enumerate(block) if isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == 'launched' for target in node.targets))
            block.insert(index, ast.parse('service_launch_monotonic = time.monotonic()').body[0])
            changes.append((block, 'insert', index)); counts['actual_launch_clock'] = 1
    transformed = copy.deepcopy(functions)
    for node, field, old in reversed(changes):
        if field == 'insert': node.pop(old)
        else: setattr(node, field, old)
    if ast.dump(ast.Module(body=functions, type_ignores=[]), include_attributes=False) != ast.dump(ast.Module(body=inverse, type_ignores=[]), include_attributes=False):
        raise ValueError('Original controller/owner/cleanup/lease inverse failed')
    expected = dict(actual_plan_route=1, queue_drain_envelope=1, controller_drain_envelope=2,
        SUMMARY_request_route=3, original_full_prefill_gate=1, original_service_lifetime=1,
        original_service_stop=1, known_returned_invocation_identity=1, identity_support_argument=1,
        identity_original_deadline=1, actual_launch_clock=1, explicit_shared_role_result_scope=1,
        explicit_first_decision_status=1, explicit_SUMMARY_result_field=1)
    if counts != expected: raise ValueError('Exactly declared controller metadata/lifecycle routes: ' + repr(counts))
    exec(compile(ast.fix_missing_locations(ast.Module(body=transformed, type_ignores=[])), __file__, 'exec'), namespace)
    namespace['raw_short_gate'] = summary_gate
    return namespace, counts


def prepared_summary_request():
    # Only this fixed original SUMMARY diagnostic can use the actor's2048 limit.
    tree = copy.deepcopy(service._tree)
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'request')
    original_body = copy.deepcopy(function); counts = dict(original_SUMMARY_token_ceiling=0, bounded_SUMMARY_HTTP_timeout=0)
    for node in ast.walk(function):
        if isinstance(node, ast.Constant) and type(node.value) is int and node.value in (128, 35):
            old = node.value
            node.value = 2048 if old == 128 else 175
            counts['original_SUMMARY_token_ceiling' if old == 128 else 'bounded_SUMMARY_HTTP_timeout'] += 1
    inverse = copy.deepcopy(function)
    for old, new in ((128, 2048), (35, 175)):
        # The token limit sits in the actor arm; leave the original compactor2048 unchanged.
        if old == 128:
            candidate = next(node for node in ast.walk(inverse) if isinstance(node, ast.IfExp)
                and ast.unparse(node.test) == "m['diagnostic_role'] == 'actor'")
            candidate.body.value = old
        else:
            candidate = next(node for node in ast.walk(inverse) if isinstance(node, ast.IfExp)
                and isinstance(node.test, ast.Name) and node.test.id == 'capacity'
                and isinstance(node.orelse, ast.Constant) and node.orelse.value == new)
            candidate.orelse.value = old
    if counts != dict(original_SUMMARY_token_ceiling=1, bounded_SUMMARY_HTTP_timeout=1) or ast.dump(inverse, include_attributes=False) != ast.dump(original_body, include_attributes=False):
        raise ValueError('Original SUMMARY-only request exact inverse failed')
    namespace = dict(vars(service))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])), __file__, 'exec'), namespace)
    return namespace['request'], counts


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path); parser.add_argument('--output', type=Path)
    parser.add_argument('--request-kind', choices=('capacity', 'summary')); parser.add_argument('--manifest', type=Path)
    args = parser.parse_args()
    if not args.run: print('DEFAULT_OFF'); return
    if args.output is None: raise ValueError('Explicit appended output required')
    resource.setrlimit(resource.RLIMIT_AS, (2**30, 2**30))
    if args.request_kind:
        if args.manifest is None: raise ValueError('Owned physical PP1 manifest required')
        if args.request_kind == 'capacity': service.request(args.manifest, args.output, capacity=True)
        else:
            body = args.output.parent / 'original-SUMMARY-body.json'
            with body.open('xb') as stream: stream.write(operand()['request_body_utf8'].encode())
            summary_request(args.manifest, args.output, body)
        return
    if args.plan is None or args.manifest is not None: raise ValueError('Exact held preparation and one physical service only')
    scope['admitted_plan'] = scope['admit'](args.plan.resolve())
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Shared role3500s controller'))); signal.alarm(3500)
    scope['execute'](args.output.resolve())


# Source-only preparation imports this module; no service startup occurs on import.
scope, controller_source_seams = prepared()
summary_request_body, SUMMARY_request_source_seams = prepared_summary_request()

if __name__ == '__main__': main()
