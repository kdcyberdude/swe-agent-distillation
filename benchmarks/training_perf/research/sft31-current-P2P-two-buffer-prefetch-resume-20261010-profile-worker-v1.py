"""Held rank2 complete-update observer. No transport/consumer joins are changed."""
import ast
import hashlib
import inspect
import linecache
from pathlib import Path
import textwrap
from types import MethodType

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-current-P2P-two-buffer-prefetch-resume-20261010-'
ANCESTOR = HERE / 'sft31-current-attention-centered-BF16-training-resume-20261010-profile-worker-v1.py'


def observed_method_source(source, name):
    source = textwrap.dedent(source)
    lines = source.splitlines(keepends=True)
    assert lines[0].startswith('def ' + name + '(')
    body = ''.join(lines[1:])
    changes = []
    calls = {
        '_issue': [('require(work.wait() is not False, "Prefetch issuing-stream Work.wait failed")', 'issuing_Work_wait'),
                   ('event.record(stream)', 'producer_ready_record')],
        '_retire_current': [('stream.synchronize()', 'consumer_retirement_join')],
        'enter_layer': [('self.torch.cuda.current_stream(self.device).wait_event(slot["ready"])', 'promotion_caller_ready_wait')],
        'prefetch_next': [('stream.wait_event(slot["ready"])', 'future_FSDP_comm_ready_fence')],
        'check_current_bytes': [],
    }
    for before, label in calls[name]:
        matches = [line for line in body.splitlines(keepends=True) if line.strip() == before]
        assert len(matches) == 1
        original = matches[0]
        indent = original[:len(original) - len(original.lstrip())]
        after = indent + 'with _profile_torch.profiler.record_function("SFT31/P2P/' + label + '/rank2/update1"):\n' + '    ' + original
        assert body.count(original) == 1
        body = body.replace(original, after, 1)
        changes.append((original, after))
    target = 'layer' if name in ('_issue', 'enter_layer') else 'self.current_layer'
    label = f'SFT31/P2P/{name}/rank2/update1/phase{{self.phase}}/target{{{target}}}/visit{{self.visit_index}}/generation{{self.generation}}'
    if name == '_issue':
        label += '/async{asynchronous}/ordinal{len(self.issue_ledger)}'
    prefix = '    with _profile_torch.profiler.record_function(f"' + label + '"):\n'
    rendered = lines[0] + prefix + textwrap.indent(body, '    ')
    inverse = textwrap.dedent(rendered.split(prefix, 1)[1])
    inverse = textwrap.indent(inverse, '    ')
    for before, after in reversed(changes):
        assert inverse.count(after) == 1
        inverse = inverse.replace(after, before, 1)
    assert lines[0] + inverse == source
    ast.parse(rendered)
    return rendered


def install_prefetch_observers(registry, owner, torch):
    registry['prefetch_profile_calls'] = {name: 0 for name in
        ('_issue', '_retire_current', 'enter_layer', 'prefetch_next', 'check_current_bytes')}
    for name in registry['prefetch_profile_calls']:
        method = getattr(owner, name)
        namespace = {**method.__func__.__globals__, **inspect.getclosurevars(method.__func__).nonlocals,
                     '_profile_torch': torch}
        code = observed_method_source(inspect.getsource(method.__func__), name)
        exec(compile(code, str(ENTRY) + ':passive_' + name, 'exec'), namespace)
        replacement = MethodType(namespace[name], owner)
        def counted(*args, _method=replacement, _name=name, **kwargs):
            counts = registry['prefetch_profile_calls']
            require(sum(counts.values()) < 2048, 'Bounded passive P2P method calls')
            counts[_name] += 1
            return _method(*args, **kwargs)
        owned_wrap(registry, owner, name, counted)


def profile_admission(path):
    require(Path(path).resolve() == AP, 'Exact held P2P profile AP')
    prep, plan = read(PREP), read(path)
    require(set(plan) == set(prep) | {'root_source_admission'} and prep['default_off'] is True
            and not prep['dispatch_allowed'] and plan['default_off'] is False and plan['dispatch_allowed'],
            'Fresh root admission, held source cannot run')
    mutable = {'default_off', 'dispatch_allowed', 'source_sha256', 'hold_reason'}
    require(all(plan[k] == v for k, v in prep.items() if k not in mutable), 'Protected profile workload/counts/caps')
    review = plan['root_source_admission']
    current.base.pinned(review, 'Pinned root P2P profile source review')
    require(review['source_review_passed'] and review['all_qualification_held'], 'Profile is no qualification promotion')
    for p in (ENTRY, HERE / (PREFIX + 'profile-controller-v1.py'), Path(current.__file__), current.BINDING, current.CANDIDATE):
        require(review['reviewed_source_sha256'][str(p)] == sha(p), 'Actual observer/route/binding/owner source')
    require(plan['source_sha256'] == {**prep['source_sha256'], str(PREP): sha(PREP), review['path']: review['sha256']},
            'Exact AP sources; queue adds AP only')
    for p, digest in plan['source_sha256'].items():
        require(sha(p) == digest, 'Changed frozen profile dependency ' + p)
    earned = current.admission(current.AP)
    changed = {'schema', 'prepared_utc', 'default_off', 'dispatch_allowed', 'job_label', 'decision', 'hold_reason',
               'source_sha256', 'root_source_admission', 'root_binding', 'held_commands', 'future_queue_schema',
               'source_check', 'source_preparation_verification', 'scope', 'profile', 'worker_arguments_by_arm', 'resource_proposal'}
    require(all(plan[k] == v for k, v in earned.items() if k not in changed), 'Exact original P2P Adam1 and arithmetic')
    require(plan['resource_proposal'] == {**earned['resource_proposal'], 'artifact_cap_GiB': 2}
            and plan['worker_arguments_by_arm'] == {'candidate': earned['worker_arguments_by_arm']['candidate'] + PROFILE_ARGS},
            'Only observer arguments and 2GiB artifact allowance')
    profile = plan['profile']
    require(profile['trace_cap_bytes'] == 2**30 and profile['artifact_cap_bytes'] == 2*2**30
            and profile['companion_cap_bytes'] == 8*2**20 and profile['owned_call_cap'] == 16384,
            'Original trace/companion/count/resource bounds')
    runtime = current.base.pinned(profile['previous_P2P_runtime'], 'Actual P2P source/runtime closure')
    finite = current.base.pinned(profile['previous_P2P_finite_execution'], 'Actual finite scanner-return execution evidence')
    require(runtime['source_archive_closure']['passed'] and runtime['runtime_metadata_closure_passed'], 'Actual predecessor source/runtime required')
    require(review['finite_execution_observed_passed'] is True
            and review['finite_execution_evidence'] == profile['previous_P2P_finite_execution']
            and finite['finite_execution_return_observed'] is True
            and all(finite['source_contract_gates_returned'].values())
            and finite['successful_exported_tensor_evidence_closure'] is False,
            'Root reviews observed gate-return evidence; incomplete export is no tensor-hash or quality promotion')
    require(profile['new_CUDA_synchronizations'] == 0 and profile['total_productive_Adam_updates'] == 1,
            'One complete Adam1, no new barriers')
    return plan


_source = ANCESTOR.read_text()
_tree = ast.parse(_source)
_admission = next(n for n in _tree.body if isinstance(n, ast.FunctionDef) and n.name == 'admission')
_before_admission = ast.get_source_segment(_source, _admission)
_after_admission = inspect.getsource(profile_admission).replace('def profile_admission(', 'def admission(', 1)
SOURCE_SEAMS = (
    ('PREFIX = "sft31-current-attention-centered-BF16-training-resume-20261010-"', 'PREFIX = "' + PREFIX + '"'),
    ('current = load(HERE / (PREFIX + "worker-original6-v1.py"), "frozen_centered_original6_runtime")',
     'current = load(HERE / (PREFIX + "worker-v1.py"), "frozen_P2P_Adam1_runtime")'),
    ('BINDING, INSTALLER = current.BINDING2, current.INSTALLER',
     'BINDING = HERE / "sft31-current-P2P-layer-sharded-owner-resume-20261010-training-binding-v2.py"\nINSTALLER = current.base.INSTALLER'),
    ('active = current.worker.worker.ACTIVE', 'active = current.base.worker.worker.ACTIVE'),
    ('strict_scopes = current.raw.STRICT_SCOPES', 'strict_scopes = current.base.raw.STRICT_SCOPES'),
    ('current.worker.load(BINDING,', 'current.load(BINDING,'),
    ('        require(helpers()["install"](policy, torch, arithmetic, repetition, rank, shared_registry=registry) is registry,',
     '        install_prefetch_observers(registry, owner, torch)\n        require(helpers()["install"](policy, torch, arithmetic, repetition, rank, shared_registry=registry) is registry,'),
    ("'deterministic_fill_uninitialized_scope':registry['fill_policy'],", "'deterministic_fill_uninitialized_scope':registry['fill_policy'],'P2P_prefetch_profile_calls':registry['prefetch_profile_calls'],"),
    (_before_admission, _after_admission.rstrip()),
)
for _before, _after in SOURCE_SEAMS:
    assert _source.count(_before) == (2 if _before == 'current.worker.load(BINDING,' else 1)
    _source = _source.replace(_before, _after)
_inverse = _source
for _before, _after in reversed(SOURCE_SEAMS):
    _inverse = _inverse.replace(_after, _before)
assert _inverse == ANCESTOR.read_text()
_filename = str(Path(__file__).resolve()) + ':private_complete_inverse'
linecache.cache[_filename] = (len(_source), None, _source.splitlines(keepends=True), _filename)
exec(compile(_source, _filename, 'exec'), globals())
