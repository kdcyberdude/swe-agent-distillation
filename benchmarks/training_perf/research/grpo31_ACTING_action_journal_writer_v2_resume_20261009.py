"""Frozen writer behavior; append-only v2 preparation/source identity routes."""
from pathlib import Path
from types import FunctionType
import grpo31_ACTING_action_journal_writer_resume_20261009 as old

namespace = dict(old.__dict__, __file__=str(Path(__file__).resolve()),
    PREP=Path(__file__).with_name('grpo31-ACTING-action-journal-runtime-preparation-v2.json'))
for name, value in old.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is old.__dict__:
        namespace[name] = FunctionType(value.__code__, namespace, value.__name__, value.__defaults__, value.__closure__)
methods = {}
for name, value in old.ActionWriter.__dict__.items():
    if isinstance(value, FunctionType):
        methods[name] = FunctionType(value.__code__, namespace, value.__name__, value.__defaults__, value.__closure__)
namespace['ActionWriter'] = type('ActionWriter', (object,), methods)
globals().update({name:value for name,value in namespace.items() if not name.startswith('__')})
