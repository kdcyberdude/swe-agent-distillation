"""Actual v2 builders; retain first local namespace failure and original files."""
from pathlib import Path
from types import FunctionType
import grpo31_ACTING_action_journal_prepare_resume_20261009 as old
import grpo31_ACTING_action_journal_service_v2_resume_20261009 as actor
import grpo31_ACTING_action_journal_controller_v2_resume_20261009 as controller

routes = {
    'runtime-preparation-v1.json':'runtime-preparation-v2.json',
    'source-packet-v1.json':'source-packet-v2.json',
    'grpo31_ACTING_action_journal_core_resume_20261009.py':'grpo31_ACTING_action_journal_core_v2_resume_20261009.py',
    'grpo31_ACTING_action_journal_writer_resume_20261009.py':'grpo31_ACTING_action_journal_writer_v2_resume_20261009.py',
    'grpo31-ACTING-action-journal-site-v1/sitecustomize.py':'grpo31-ACTING-action-journal-site-v2/sitecustomize.py'}
namespace = dict(old.__dict__, __file__=str(Path(__file__).resolve()), actor=actor, controller=controller)
for name, value in old.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is old.__dict__:
        code = value.__code__.replace(co_consts=tuple(routes.get(item,item) if isinstance(item,str) else item for item in value.__code__.co_consts))
        namespace[name] = FunctionType(code, namespace, value.__name__, value.__defaults__, value.__closure__)
if __name__ == '__main__': namespace['main']()
