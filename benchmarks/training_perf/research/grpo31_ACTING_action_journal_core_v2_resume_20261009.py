"""Original core; new v2 packet and journal installer source routing only."""
from pathlib import Path
from types import FunctionType
import grpo31_ACTING_action_journal_core_resume_20261009 as old

namespace = dict(old.__dict__, __file__=str(Path(__file__).resolve()),
    PLAN=Path(__file__).with_name('grpo31-ACTING-action-journal-source-packet-v2.json'))
for name, value in old.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ in (old.namespace, old.__dict__):
        code = value.__code__
        constants = tuple('grpo31_ACTING_action_journal_writer_v2_resume_20261009'
            if item == 'grpo31_ACTING_action_journal_writer_resume_20261009' else item for item in code.co_consts)
        namespace[name] = FunctionType(code.replace(co_consts=constants), namespace, value.__name__, value.__defaults__, value.__closure__)
globals().update({name:value for name,value in namespace.items() if not name.startswith('__')})
