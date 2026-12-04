"""Fourteen resident requests; preserve the qualified scheduling and work observer."""
import ast
import hashlib
import inspect
from pathlib import Path
import textwrap

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from inference_31b_mtp4_lanes12 import TwelveLaneScheduler
from inference_31b_mtp4_decode_pairs import DecodePairsScheduler
from inference_31b_progress_scheduler import ProgressObservedScheduler,EVENTS
from inference_31b_step_progress import StepProgress

assert hashlib.sha256(Path(inspect.getfile(DecodePairsScheduler)).read_bytes()).hexdigest() == 'f2c70858ef3695440e001be8c61e8f15a3dbea40032ec9986b6deb2b02549bd5'
# The parent records a literal12. Change only that observer keyword in this
# private engine process; admission, rotation and native callbacks are intact.
source=textwrap.dedent(inspect.getsource(DecodePairsScheduler.schedule))
assert source.count('max_requests=12')==1
changed=source.replace('max_requests=12','max_requests=self.max_num_running_reqs')
assert ast.dump(ast.parse(changed.replace('max_requests=self.max_num_running_reqs','max_requests=12')))==ast.dump(ast.parse(source))
namespace=DecodePairsScheduler.schedule.__globals__.copy()
exec(compile(changed,'<fourteen-request-dispatch-metadata>','exec'),namespace)
DecodePairsScheduler.schedule=namespace['schedule']


class FourteenProgressScheduler(ProgressObservedScheduler):
    def __init__(self,*args,**kwargs):
        AsyncScheduler.__init__(self,*args,**kwargs)
        parallel,spec=self.parallel_config,self.vllm_config.speculative_config
        if ((parallel.tensor_parallel_size,parallel.pipeline_parallel_size,parallel.data_parallel_size)!=(1,6,1)
                or not self.scheduler_config.async_scheduling or self.max_num_running_reqs!=14
                or self.max_num_scheduled_tokens!=1024 or self.cache_config.enable_prefix_caching
                or self.scheduler_config.max_num_batched_tokens!=2048
                or self.max_model_len!=32768 or not self.vllm_config.use_v2_model_runner
                or self.lora_config is not None or self.is_encoder_decoder
                or self.vllm_config.max_concurrent_batches!=7 or self.vllm_config.max_in_flight_tokens!=14336
                or spec is None or spec.method!='mtp' or spec.num_speculative_tokens!=4):
            raise ValueError('Require TP1PP6DP1/MTP4/14requests/2Kbuffers/native1K/seven slots/native KV admission')
        self._mfu_progress=StepProgress(EVENTS)


assert FourteenProgressScheduler._update_after_schedule is AsyncScheduler._update_after_schedule
assert FourteenProgressScheduler._update_request_with_output is AsyncScheduler._update_request_with_output
# Reviewable inverse AST proof: the guard and direct constructor call are the
# only constructor changes, followed by the existing observer initialization.
original=ast.parse(textwrap.dedent(inspect.getsource(TwelveLaneScheduler.__init__)))
candidate=ast.parse(textwrap.dedent(inspect.getsource(FourteenProgressScheduler.__init__)))
candidate.body[0].body.pop()
candidate.body[0].body[0]=original.body[0].body[0]
guards=0
for node in ast.walk(candidate):
    if isinstance(node,ast.Compare) and ast.unparse(node.left)=='self.max_num_running_reqs':
        assert ast.literal_eval(node.comparators[0])==14;node.comparators[0]=ast.Constant(12);guards+=1
    if isinstance(node,ast.Constant) and isinstance(node.value,str):node.value=node.value.replace('14requests','12requests')
assert guards==1 and ast.dump(candidate)==ast.dump(original)
