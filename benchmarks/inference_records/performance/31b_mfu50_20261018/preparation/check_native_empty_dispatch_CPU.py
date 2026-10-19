"""Execute the real native EngineCore empty-output path with bounded CPU fakes."""
from collections import deque
from contextlib import nullcontext
import inspect
import json
from types import SimpleNamespace

import torch
from vllm.v1.engine.core import EngineCore

rows=[]
for old_count in (0,6):
    calls=[];updates=[];output=SimpleNamespace(total_num_scheduled_tokens=0)
    class Future:
        def result(self):return object()
    scheduler=SimpleNamespace(has_requests=lambda:True,schedule=lambda throttle:output,
        update_from_output=lambda scheduled,model:updates.append(scheduled) or {})
    executor=SimpleNamespace(execute_model=lambda scheduled,non_block:calls.append((scheduled,non_block)) or Future())
    queue=deque((Future(),SimpleNamespace(total_num_scheduled_tokens=1),Future()) for _ in range(old_count))
    core=SimpleNamespace(batch_queue=queue,batch_queue_size=7,scheduler=scheduler,model_executor=executor,
        is_ec_consumer=True,is_pooling_model=False,_should_throttle_prefills=lambda:False,
        log_error_detail=lambda _:nullcontext(),capture_iteration_details=lambda _:nullcontext(None),
        _process_aborts_queue=lambda:None,_attach_iteration_details=lambda *a:None)
    result=EngineCore.step_with_batch_queue(core)
    assert calls==[(output,True)] and result[1] is False
    assert len(queue)==(old_count+1 if old_count==0 else old_count)
    assert len(updates)==(0 if old_count==0 else 1)
    rows.append(dict(prior_queue_length=old_count,empty_model_dispatch_seen=True,final_queue_length=len(queue),older_results_consumed=len(updates)))
assert not torch.cuda.is_initialized()
print(json.dumps(dict(CPU_only=True,GPU_devices=0,model_startups=0,actual_native_empty_dispatch_cases=rows,
    native_EngineCore_method_source=inspect.getsource(EngineCore.step_with_batch_queue),
    scope='Real EngineCore method with CPU-only fake scheduler/executor/futures. Verifies empty dispatch and older-result consumption; actual GPU feedback/cadence correctness still requires the frozen long-history gate.')))
