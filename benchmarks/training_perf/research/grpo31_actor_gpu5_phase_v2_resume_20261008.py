"""Append-only lifetime correction for the default-off GPU5 actor phase."""
import ast
import copy
import hashlib
from pathlib import Path

ORIGINAL_PATH = Path(__file__).with_name('grpo31_actor_gpu5_phase_resume_20261008.py')
ORIGINAL_SHA = '19d32527dca6629c714afa5fc188c21e908f788818f0f433bce83e2ca169f459'
raw = ORIGINAL_PATH.read_bytes()
if hashlib.sha256(raw).hexdigest() != ORIGINAL_SHA:
    raise ValueError('Frozen actor phase v1 changed')
_tree = ast.parse(raw)
SEAMS = dict(preparation=0, admission=0, prelaunch=0, failed_cleanup_drain=0, drain_inspection=0)
for node in ast.walk(_tree):
    if isinstance(node, ast.Constant):
        if node.value == 'grpo31-actor-gpu5-resume-20261008-preparation-v1.json':
            node.value = 'grpo31-actor-gpu5-resume-20261008-preparation-v2.json'; SEAMS['preparation'] += 1
        elif node.value == 'grpo31-actor-gpu5-resume-20261008-admitted-plan-v2.json':
            node.value = 'grpo31-actor-gpu5-resume-20261008-admitted-plan-v3.json'; SEAMS['admission'] += 1
_execute = next(node for node in _tree.body if isinstance(node, ast.FunctionDef) and node.name == 'execute')
_try = next(node for node in _execute.body if isinstance(node, ast.Try))
for index, node in enumerate(_try.body):
    if ast.unparse(node) == 'launch_attempted = True':
        _try.body[index:index] = ast.parse("prelaunch_elapsed = time.monotonic() - began\nd.require(0 <= prelaunch_elapsed <= 5, 'Prelaunch too late: reserve15s launch plus840s child plus20s stop through880s')").body
        SEAMS['prelaunch'] += 1; break
_owner = _try.finalbody[0]
if not isinstance(_owner, ast.If) or len(_owner.orelse) != 1 or ast.unparse(_owner.orelse[0].test) != 'launch_attempted':
    raise ValueError('Exact known/unknown cleanup source boundary changed')
_fallback = _owner.orelse.pop()
_fallback.test = ast.parse('launch_attempted and closed is None', mode='eval').body
_try.finalbody.insert(1, _fallback); SEAMS['failed_cleanup_drain'] += 1
_loop = next(node for node in _fallback.body if isinstance(node, ast.While))
_old_loop_body = copy.deepcopy(_loop.body)
_loop.body = [ast.Try(body=_old_loop_body, handlers=[ast.ExceptHandler(type=ast.Name(id='Exception',ctx=ast.Load()),
    name='drain_error',body=ast.parse("observed = dict(inspection_error=repr(drain_error))\ntime.sleep(.2)").body)],orelse=[],finalbody=[])]
SEAMS['drain_inspection'] += 1
if any(count != 1 for count in SEAMS.values()):
    raise ValueError('Exact five lifetime/admission source seams changed')
exec(compile(ast.fix_missing_locations(_tree), str(ORIGINAL_PATH), 'exec'), globals())
