"""Append-only correction: require both one frame and one executed ack."""
import ast
import copy
from pathlib import Path
import grpo31_TRAIN7_action_journal_requests_CPU_fixture_resume_20261009_v1 as old

tree=ast.parse(Path(old.__file__).read_text())
node=copy.deepcopy(next(item for item in tree.body if isinstance(item,ast.FunctionDef) and item.name=='main'))
matches=[]
for item in ast.walk(node):
    if isinstance(item,ast.If) and ast.unparse(item.test)=="tail is not None or len(actions) != complete['successful_action_fsync_ack_count'] != 1":
        item.test=ast.parse("tail is not None or len(actions) != 1 or complete['successful_action_fsync_ack_count'] != 1",mode='eval').body
        matches.append(item)
old.writer.require(len(matches)==1,'One corrected fixture count predicate')
routes={'grpo31-TRAIN7-action-journal-request-source-fixture-v1':'grpo31-TRAIN7-action-journal-request-source-fixture-v2',
    'grpo31-TRAIN7-action-journal-request-source-fixture-result-v1.json':'grpo31-TRAIN7-action-journal-request-source-fixture-result-v2.json'}
for item in ast.walk(node):
    if isinstance(item,ast.Constant) and isinstance(item.value,str):item.value=routes.get(item.value,item.value)
namespace=dict(old.__dict__,__file__=str(Path(__file__).resolve()))
exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),__file__,'exec'),namespace)

if __name__=='__main__':namespace['main']()
