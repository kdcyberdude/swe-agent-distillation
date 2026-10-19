"""Installed native empty-schedule return and stage hook source identity on CPU."""
import hashlib
import inspect
import json
from types import SimpleNamespace
from pathlib import Path

import torch
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from inference_31b_pipeline_capture import PipelineCaptureWitness,finish,install
from inference_31b_first_sample_capture import FirstSampleCaptureWitness


def run():
    assert issubclass(PipelineCaptureWitness,FirstSampleCaptureWitness)
    runner=GPUModelRunner.__new__(GPUModelRunner);sentinel=object();calls=[]
    for name in ('update_pp_decode_requests','finish_requests','free_states','add_requests','update_requests'):
        setattr(runner,name,lambda *a,name=name:calls.append(name))
    runner.block_tables=SimpleNamespace(apply_staged_writes=lambda:calls.append('blocks'))
    runner.kv_connector=SimpleNamespace(no_forward=lambda output:sentinel)
    runner._merge_ec_connector_no_forward=lambda schedule,value:value
    native=runner.execute_model;assert hashlib.sha256(Path(inspect.getfile(GPUModelRunner)).read_bytes()).hexdigest()=='174c93db921c23cf0396eee4764be25b2bd2d4b6a06e9fa41ce3598b884ce8ce'
    metadata=install(runner,0,'/tmp/pipeline_empty',phase_reader=lambda:'serial_before')
    assert runner.execute_model(SimpleNamespace(total_num_scheduled_tokens=0)) is sentinel
    result=finish(runner)
    assert result['counts']==dict(serial_before=0,isolated6=0) and runner.execute_model==native
    assert calls==['update_pp_decode_requests','finish_requests','free_states','add_requests','update_requests','blocks']
    assert not torch.cuda.is_initialized()
    return dict(CPU_only=True,GPU_devices=0,model_startups=0,actual_native_empty_schedule_executed=True,
        native_empty_return_object_unchanged=True,stale_execute_state_not_read=True,native_methods_restored=True,
        native_execute_source_sha256=metadata['native_execute_source_sha256'],
        scope='Actual installed execute_model empty branch plus source identity; positive stage forward geometry uses CPU fake outputs in unit tests. No GPU/distributed/model-quality or performance result.')


if __name__=='__main__':print(json.dumps(run()))
