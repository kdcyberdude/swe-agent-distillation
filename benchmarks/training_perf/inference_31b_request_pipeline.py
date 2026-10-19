"""Experimental one-request model batches through native PP6; no arithmetic patch."""
import ast
import hashlib
import inspect
import json
from pathlib import Path
import textwrap
import time

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler


NATIVE_SCHEDULE_SHA256 = 'a04a9c05b0193d474c7ae6c85618c5fc6dcc35f5a302cde55d1e38abe7917906'
MODE = Path('/kaggle/working/request_pipeline_mode.json')
STEPS = Path('/kaggle/working/request_pipeline_steps.jsonl')


def capped_schedule(native):
    source = inspect.getsource(native)
    if hashlib.sha256(source.encode()).hexdigest() != NATIVE_SCHEDULE_SHA256:
        raise ValueError('Native scheduler source changed; refuse an unreviewed admission patch')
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
        raise ValueError('Require exactly the native running/waiting admission loops')
    namespace = native.__globals__.copy()
    exec(compile(ast.fix_missing_locations(tree), '<native_PP6_one_request_admission>', 'exec'), namespace)
    return namespace['schedule']


ISOLATED_SCHEDULE = capped_schedule(Scheduler.schedule)


def rotate_after_scheduled(running, request_ids):
    if len(request_ids) > 1:
        raise ValueError('Request-isolated model batch contains multiple requests')
    if request_ids:
        selected = next(iter(request_ids))
        index = next(i for i, request in enumerate(running) if request.request_id == selected)
        running[:] = running[index+1:] + running[:index+1]


def validate_runner(config):
    if not config.use_v2_model_runner or config.max_concurrent_batches != 7:
        raise ValueError('Preserve the qualified native V2 runner and six forward plus one result batch slots')


class RequestPipelineScheduler(AsyncScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (self.parallel_config.tensor_parallel_size != 1 or self.parallel_config.pipeline_parallel_size != 6
                or self.parallel_config.data_parallel_size != 1 or not self.scheduler_config.async_scheduling
                or self.max_num_running_reqs != 6 or self.max_num_scheduled_tokens != 2048
                or self.cache_config.enable_prefix_caching or self.vllm_config.speculative_config is not None
                or self.max_model_len != 32768):
            raise ValueError('Require original native PP6/TP1/DP1/async/maxseq6/chunk2048/APCoff/32K')
        validate_runner(self.vllm_config)

    def schedule(self, throttle_prefills=False):
        mode = json.loads(MODE.read_text())
        if type(mode['isolated']) is not bool:
            raise ValueError('Require an explicit native or request-isolated selector')
        isolated = mode['isolated']
        output = ISOLATED_SCHEDULE(self, throttle_prefills) if isolated else super().schedule(throttle_prefills)
        if isolated:
            rotate_after_scheduled(self.running, output.num_scheduled_tokens)
        with STEPS.open('a') as stream:
            stream.write(json.dumps(dict(monotonic_ns=time.monotonic_ns(), phase=mode['phase'],
                isolated=isolated, scheduled=dict(output.num_scheduled_tokens),
                total_tokens=output.total_num_scheduled_tokens, running=len(self.running),
                waiting=len(self.waiting), pipeline_batches=self.vllm_config.max_concurrent_batches))+'\n')
        return output
