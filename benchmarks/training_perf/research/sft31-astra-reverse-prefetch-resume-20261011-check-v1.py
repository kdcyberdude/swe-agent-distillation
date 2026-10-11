"""Focused source/schedule check; metadata collaborators are not CUDA evidence."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
from types import SimpleNamespace as NS

resource.setrlimit(resource.RLIMIT_AS, (1024**3, 1024**3))
HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-astra-reverse-prefetch-resume-20261011-'
path = HERE / (PREFIX + 'candidate-v1.py')
spec = importlib.util.spec_from_file_location('reverse_source_packet', path)
candidate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(candidate)
base = candidate.source_definition()
assert candidate.render_build_binding(base) == base
rendered = candidate.render_build_binding(base, enabled=True)
rejected = []
try:
    candidate.render_build_binding(base + '\n', enabled=True)
except ValueError:
    rejected.append('changed_current_builder')
else:
    raise AssertionError('Changed builder accepted')


def change(source, edits):
    for old, new in edits:
        assert source.count(old) == 1
        source = source.replace(old, new, 1)
    return source


log = []


class CurrentProtocol:
    def drain_FSDP(self):
        log.append('prior_FSDP_join')

    def enter(self, layer):
        log.append(('original_protocol_enter', layer))


factory_ns = {'load': lambda *args: None}
exec('def make_scope_module(): pass', factory_ns)
binding = NS(LayerProtocol=CurrentProtocol, make_scope_module=factory_ns['make_scope_module'])


def compile_module(source, path, name, namespace):
    if name == 'private_continuous_original_binding':
        return NS()
    if name == 'private_continuous_P2_binding':
        return binding
    assert name == 'private_continuous_P2_owner'
    return NS(source=source)


owner_path = HERE / 'sft31-current-P2P-two-buffer-prefetch-resume-20261010-candidate-v1.py'
binding_path = HERE / 'sft31-current-P2P-two-buffer-prefetch-resume-20261010-binding-v1.py'
namespace = dict(compile_module=compile_module, seams=NS(change=change, binding_source=lambda x: x),
                 BINDING1=binding_path, BINDING=binding_path, OWNER=owner_path, Path=Path)
exec(compile(rendered, str(path) + ':generated_current_builder', 'exec'), namespace)
result = namespace['build_binding'](NS(completed_updates=6))
assert result is binding and factory_ns['load'](owner_path, 'owner') is result.continuous_owner
protocol = factory_ns['LayerProtocol']()
protocol.current_phase, protocol.owner = 'backward', NS(visit_index=0)
protocol.enter(59)
assert log == ['prior_FSDP_join', ('original_protocol_enter', 59)]
log.clear()
protocol.owner.visit_index = 1
protocol.enter(58)
assert log == [('original_protocol_enter', 58)]
owner_source = result.continuous_owner.source
assert '119 + 118 * _sustained_runtime.completed_updates' in owner_source
assert 'if self.phase != "forward" or self.visit_index == 60:' not in owner_source
assert '"forward_only": False, "backward_prefetch": True' in owner_source
method = next(n for n in ast.walk(ast.parse(owner_source))
              if isinstance(n, ast.FunctionDef) and n.name == 'prefetch_next')


def require(condition, message):
    if not condition:
        raise ValueError(message)


methods = {'require': require}
exec(compile(ast.Module(body=[method], type_ignores=[]), str(owner_path), 'exec'), methods)


class Stream:
    def __init__(self):
        self.waited = []

    def wait_event(self, event):
        self.waited.append(event)


caller, prefetch = Stream(), Stream()
streams = [Stream() for _ in range(4)]
event = object()
issues = []
owner = NS(phase='backward', visit_index=1, phase_order=list(range(59, -1, -1)),
           slots=[], current_slot={'checked': True}, device=0, prefetch_stream=prefetch,
           torch=NS(cuda=NS(current_stream=lambda device: caller)), _fresh=lambda: None,
           _issue=lambda layer, asynchronous: (issues.append((layer, asynchronous)) or {'ready': event}),
           poison=lambda *args: None)
methods['prefetch_next'](owner, streams)
assert issues == [(58, True)] and all(s.waited == [event] for s in streams)
assert caller.waited == []
owner.current_slot['checked'] = False
try:
    methods['prefetch_next'](owner, streams)
except ValueError:
    rejected.append('unchecked_raw_before_prefetch')
else:
    raise AssertionError('Unchecked raw accepted')

# Partial-order contract for the same two slots. Removal of any mandatory edge
# must fail; this deliberately does not pretend to simulate CUDA/NCCL progress.
edges = {('prior_fsdp', 'raw_next'), ('raw_next', 'ready_next'),
         ('ready_next', 'consume_next'), ('ready_next', 'future_fsdp'),
         ('raw_vjp', 'retire_current'), ('shared_consumer', 'retire_current'),
         ('retire_current', 'overwrite_current_slot'), ('full_gradient_fanin', 'adam')}


def validate(schedule, orders):
    for before, after in edges:
        reached, frontier = {before}, [before]
        while frontier:
            current = frontier.pop()
            for left, right in schedule:
                if left == current and right not in reached:
                    reached.add(right)
                    frontier.append(right)
        assert after in reached, (before, after)
    assert all(order == orders[0] for order in orders)


order = ['FSDP59', 'FSDP58', 'RAW58', 'FSDP57', 'RAW57']
validate(edges, [order] * 6)
for name, edge in (
    ('consume_before_ready', ('ready_next', 'consume_next')),
    ('overwrite_before_retired', ('retire_current', 'overwrite_current_slot')),
    ('shared_consumer_not_retired', ('shared_consumer', 'retire_current')),
    ('gradient_fanin_incomplete', ('full_gradient_fanin', 'adam')),
):
    try:
        validate(edges - {edge}, [order] * 6)
    except AssertionError:
        rejected.append(name)
    else:
        raise AssertionError(name)
try:
    validate(edges, [order] * 5 + [list(reversed(order))])
except AssertionError:
    rejected.append('rank_collective_order_mismatch')
else:
    raise AssertionError('Collective mismatch accepted')

files = [path, Path(__file__), candidate.BASE, owner_path, binding_path]
receipt = dict(passed=True, CPU_affinity=sorted(os.sched_getaffinity(0)),
               GPU_calls=0, framework_imports=0, payload_reads=0,
               qualified=False, dispatch_allowed=False,
               check_scope='actual builder/source methods with metadata collaborators plus explicit DAG contract',
               not_proven=['actual complete combined route installation', 'CUDA/NCCL order and progress',
                           'runtime fit', 'numerical accuracy', 'training quality', 'performance'],
               rejected=rejected,
               source_pins={str(p): dict(bytes=p.stat().st_size,
                                        sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files})
(HERE / (PREFIX + 'check-v1.json')).write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps({'passed': True, 'rejected': rejected, 'GPU_calls': 0}))
