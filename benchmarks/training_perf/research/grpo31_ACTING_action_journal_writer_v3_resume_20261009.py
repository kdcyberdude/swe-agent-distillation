"""Create the original complete-action writer only for an actual action."""
import ast
import copy
from pathlib import Path
from types import FunctionType

import grpo31_ACTING_action_journal_writer_resume_20261009 as old


class DeferredWriter:
    def __init__(self, head, plan, authority):
        self.head, self.plan, self.authority = head, plan, authority
        self.original_write = head.ordinary._write
        self.writer = None

    @property
    def pending(self):
        return [] if self.writer is None else self.writer.pending

    def write(self, kind, native, position, receipt):
        if self.writer is None:
            if kind not in old.codec.KINDS:
                return self.original_write(kind, native, position, receipt)
            # No API, registry or model-inspection process creates a journal.
            # The original callback reaches this branch in the actual worker.
            self.writer = ActionWriter(self.head, self.plan, self.authority)
            # The native hook was already replaced by this deferred delegate.
            self.writer.original_write = self.original_write
        return self.writer.write(kind, native, position, receipt)

    def finish(self, native):
        if self.writer is not None:
            return self.writer.finish(native)


namespace = dict(old.__dict__, __file__=str(Path(__file__).resolve()),
    PREP=Path(__file__).with_name('grpo31-ACTING-action-journal-runtime-preparation-v3.json'),
    DeferredWriter=DeferredWriter)
for name, value in old.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is old.__dict__:
        namespace[name] = FunctionType(value.__code__, namespace, value.__name__, value.__defaults__, value.__closure__)
methods = {}
for name, value in old.ActionWriter.__dict__.items():
    if isinstance(value, FunctionType):
        methods[name] = FunctionType(value.__code__, namespace, value.__name__, value.__defaults__, value.__closure__)
namespace['ActionWriter'] = type('ActionWriter', (object,), methods)

node = copy.deepcopy(next(node for node in ast.parse(Path(old.__file__).read_text()).body
    if isinstance(node, ast.FunctionDef) and node.name == 'install'))
original = copy.deepcopy(node)
changes = []
for item in ast.walk(node):
    if isinstance(item, ast.Call) and isinstance(item.func, ast.Name) and item.func.id == 'ActionWriter':
        changes.append(item); item.func.id = 'DeferredWriter'
routed = copy.deepcopy(node)
for item in changes:
    item.func.id = 'ActionWriter'
old.require(len(changes) == 1 and ast.dump(node, include_attributes=False) == ast.dump(original, include_attributes=False),
    'Only defer writer construction; original installation and synchronous native callbacks unchanged')
exec(compile(ast.fix_missing_locations(ast.Module(body=[routed], type_ignores=[])), __file__, 'exec'), namespace)
globals().update({name: value for name, value in namespace.items() if not name.startswith('__')})
