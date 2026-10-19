"""Source-guarded native singleton admission, trying queued work before running work."""
import ast
import hashlib
import inspect
import textwrap

from vllm.v1.core.sched.scheduler import Scheduler
from inference_31b_request_pipeline import NATIVE_SCHEDULE_SHA256


def waiting_first_schedule(native):
    source = inspect.getsource(native)
    if hashlib.sha256(source.encode()).hexdigest() != NATIVE_SCHEDULE_SHA256:
        raise ValueError('Native scheduler changed; refuse an unreviewed admission reorder')
    tree = ast.parse(textwrap.dedent(source))
    guards = {'req_index < len(self.running) and token_budget > 0',
        '(self.waiting or self.skipped_waiting) and token_budget > 0'}
    changed = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.While) and ast.unparse(node.test) in guards:
            changed.add(ast.unparse(node.test))
            node.test = ast.BoolOp(op=ast.And(), values=[node.test,
                ast.UnaryOp(op=ast.Not(), operand=ast.Name(id='num_scheduled_tokens', ctx=ast.Load()))])
    if changed != guards:
        raise ValueError('Require both original native admission loops')
    body = tree.body[0].body
    index, = [i for i, node in enumerate(body) if isinstance(node, ast.While)]
    preamble = body[index+1:index+4]
    if (len(preamble) != 3 or not isinstance(preamble[0], ast.AnnAssign)
            or ast.unparse(preamble[0].target) != 'scheduled_loras'
            or not isinstance(preamble[1], ast.If) or ast.unparse(preamble[1].test) != 'self.lora_config'
            or not isinstance(preamble[2], ast.If)
            or ast.unparse(preamble[2].test) != 'not preempted_reqs and self._pause_state == PauseState.UNPAUSED'):
        raise ValueError('Require the reviewed native waiting-admission block and its local preamble')
    body[index:index+4] = preamble+[body[index]]
    namespace = native.__globals__.copy()
    exec(compile(ast.fix_missing_locations(tree), '<native_PP6_waiting_first_singleton>', 'exec'), namespace)
    return namespace['schedule']


WAITING_FIRST_SCHEDULE = waiting_first_schedule(Scheduler.schedule)
