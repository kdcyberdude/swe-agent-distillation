"""Coalesce at most two native MTP decodes; keep every prefill singleton."""
import ast
import copy
import hashlib
import inspect
import json
import textwrap
import time

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from inference_31b_mtp4_lanes12 import TwelveLaneScheduler
from inference_31b_request_pipeline import MODE,STEPS,NATIVE_SCHEDULE_SHA256


def paired_schedule(native):
    source = inspect.getsource(native)
    if hashlib.sha256(source.encode()).hexdigest() != NATIVE_SCHEDULE_SHA256:
        raise ValueError('Native scheduler changed; refuse unreviewed decode admission')
    original = ast.parse(textwrap.dedent(source)); tree = copy.deepcopy(original)
    tests = {}
    for node in ast.walk(tree):
        if not isinstance(node,ast.While): continue
        text = ast.unparse(node.test)
        if text == 'req_index < len(self.running) and token_budget > 0':
            extra = ast.parse('not num_scheduled_tokens or (len(num_scheduled_tokens) < 2 '
                'and all(k in self._paired_decode_ids for k in num_scheduled_tokens) '
                'and self.running[req_index].request_id in self._paired_decode_ids)',mode='eval').body
        elif text == '(self.waiting or self.skipped_waiting) and token_budget > 0':
            extra = ast.parse('not num_scheduled_tokens',mode='eval').body
        else: continue
        tests[text] = (node,node.test)
        node.test = ast.BoolOp(op=ast.And(),values=[node.test,extra])
    if len(tests) != 2: raise ValueError('Native running/waiting loops changed')
    body = tree.body[0].body
    index, = [i for i,node in enumerate(body) if isinstance(node,ast.While)]
    preamble = body[index+1:index+4]
    if (len(preamble) != 3 or not isinstance(preamble[0],ast.AnnAssign)
            or ast.unparse(preamble[0].target) != 'scheduled_loras'
            or not isinstance(preamble[1],ast.If) or ast.unparse(preamble[1].test) != 'self.lora_config'
            or not isinstance(preamble[2],ast.If)
            or ast.unparse(preamble[2].test) != 'not preempted_reqs and self._pause_state == PauseState.UNPAUSED'):
        raise ValueError('Native waiting block/preamble changed')
    running = body[index]
    body[index:index+4] = preamble+[running]
    candidate = copy.deepcopy(ast.fix_missing_locations(tree))
    body[index:index+4] = [running]+preamble
    for node,test in tests.values(): node.test = test
    assert ast.dump(tree,include_attributes=False) == ast.dump(original,include_attributes=False)
    namespace = native.__globals__.copy()
    exec(compile(candidate,'<native-MTP4-singleton-prefill-paired-decode>','exec'),namespace)
    return namespace['schedule']


PAIRED_SCHEDULE = paired_schedule(Scheduler.schedule)


def decode_readiness(running,next_step):
    ready,later,pure = [],[],set()
    for request in running:
        if request.num_computed_tokens < request.num_prompt_tokens: continue
        new = request.num_tokens_with_spec+request.num_output_placeholders-request.num_computed_tokens
        if not 0 < new <= 5: continue
        pure.add(request.request_id)
        if (request.num_output_placeholders > 0 and request.num_computed_tokens+2-request.num_output_placeholders
                >= request.num_prompt_tokens+request.max_tokens): continue
        (ready if next_step >= request.next_decode_eligible_step else later).append(request.request_id)
    return ready,later,pure


class DecodePairsScheduler(TwelveLaneScheduler):
    def schedule(self,throttle_prefills=False):
        mode = json.loads(MODE.read_text()); isolated = mode['isolated']
        if type(isolated) is not bool or mode.get('token_budget',1024) != 1024:
            raise ValueError('Require original1K admission selector')
        step = self.current_step+1
        ready,later,pure = decode_readiness(self.running,step)
        ticks = getattr(self,'_paired_empty_ticks',0)
        defer = bool(isolated and len(ready) == 1 and later and not self.waiting and not self.skipped_waiting
            and all(r.num_computed_tokens >= r.num_prompt_tokens for r in self.running) and ticks < 5)
        before = {r.request_id:r.next_decode_eligible_step for r in self.running}
        self._paired_decode_ids = pure
        try:
            if defer:
                assert self.max_num_scheduled_tokens == 1024
                self.max_num_scheduled_tokens = 0
                try: output = AsyncScheduler.schedule(self,throttle_prefills)
                finally: self.max_num_scheduled_tokens = 1024
            else:
                output = PAIRED_SCHEDULE(self,throttle_prefills) if isolated else AsyncScheduler.schedule(self,throttle_prefills)
        finally: del self._paired_decode_ids
        assert self.current_step == step and output.total_num_scheduled_tokens <= 1024
        if defer:
            assert not output.num_scheduled_tokens and before == {r.request_id:r.next_decode_eligible_step for r in self.running}
        if isolated:
            assert len(output.num_scheduled_tokens) <= 2
            if len(output.num_scheduled_tokens) == 2:
                assert set(output.num_scheduled_tokens) <= pure and all(0 < n <= 5 for n in output.num_scheduled_tokens.values())
            if output.num_scheduled_tokens:
                last = max(i for i,r in enumerate(self.running) if r.request_id in output.num_scheduled_tokens)
                self.running[:] = self.running[last+1:]+self.running[:last+1]
        self._paired_empty_ticks = ticks+1 if defer else 0
        with STEPS.open('a') as stream:
            stream.write(json.dumps(dict(monotonic_ns=time.monotonic_ns(),phase=mode['phase'],isolated=isolated,
                speculative=True,step=step,scheduled=dict(output.num_scheduled_tokens),total_tokens=output.total_num_scheduled_tokens,
                running=len(self.running),waiting=len(self.waiting),pipeline_batches=7,token_budget=1024,
                engine_capacity=2048,native_scheduled_token_capacity=1024,max_requests=12,
                coalesced_empty=defer,consecutive_coalesced_empty_steps=self._paired_empty_ticks,
                ready_request_ids=ready,later_request_ids=later,pure_decode_request_ids=sorted(pure)))+'\n')
        return output
