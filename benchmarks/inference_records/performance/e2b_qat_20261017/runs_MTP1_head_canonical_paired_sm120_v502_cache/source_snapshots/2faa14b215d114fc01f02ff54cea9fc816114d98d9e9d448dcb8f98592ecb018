"""One-draft runtime rejection and exact normalization of real observer bytes."""
import hashlib
import json
from pathlib import Path

import pytest

from inference_adk_qat_mtp1_runtime import DERIVATIONS, active_view, validate_runtime
from inference_adk_qat_mtp_compatibility import validate_runtime as original_validate
from test_inference_adk_qat_mtp1_scheduler import one, mtp, observed, storage
from test_inference_adk_qat_spec_scheduler import request, schedule, update


def valid_runtime():
    return dict(runner_module='vllm.v1.worker.gpu.model_runner', speculator='Gemma4Speculator',
        method='mtp', drafts=1, rejection_method='standard', target_quantization='compressed-tensors',
        target_dtype='torch.bfloat16', draft_dtype='torch.bfloat16', draft_quantization=None,
        shared_embeddings=True, observer_installed=True, successful_native_calls=dict(propose=1, verify=1),
        kv_sharing_targets=[f'model.layers.{i}.self_attn.attn' for i in (13,13,13,14)])


def test_native_one_runtime_and_exact_source_inverse():
    validate_runtime(valid_runtime(), draft_tokens=1)
    assert all(p['exact_original_AST_inverse'] for p in DERIVATIONS.values())
    with pytest.raises(ValueError): original_validate(valid_runtime(), draft_tokens=1)


@pytest.mark.parametrize('change', ['two','four','V1','synthetic','quantized','FP16','sharing','calls','observer'])
def test_reject_wrong_runtime(change):
    row=valid_runtime()
    if change=='two': row['drafts']=2
    elif change=='four': row['drafts']=4
    elif change=='V1': row['runner_module']='vllm.v1.worker.gpu_model_runner'
    elif change=='synthetic': row['rejection_method']='synthetic'
    elif change=='quantized': row['draft_quantization']='fp8'
    elif change=='FP16': row['target_dtype']='torch.float16'
    elif change=='sharing': row['kv_sharing_targets'][-1]='model.layers.15.self_attn.attn'
    elif change=='calls': row['successful_native_calls']['verify']=0
    else: row['observer_installed']=False
    with pytest.raises(ValueError):validate_runtime(row, draft_tokens=1)


def test_actual_mmap_ledger_is_normalized_without_changing_active_bytes(one, tmp_path):
    module,legacy,config,_=one
    scheduler=module.Mtp1ObservedScheduler(config)
    scheduler.requests['r']=request(cached=4,limit=3)
    update(scheduler,schedule(scheduler,3),[])
    update(scheduler,schedule(scheduler,3),[11])
    update(scheduler,schedule(scheduler,2,drafts=1),[12,13])
    scheduler._spec_log.close()
    sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
    original=next(legacy.WORK.glob('*.jsonl')).read_bytes()
    proof=active_view(legacy.WORK,tmp_path/'normalized',sha(module.__file__),sha(legacy.__file__),draft_tokens=1)
    assert proof['active_steps']==3 and proof['unused_zero_interval_records']>0
    assert proof['raw_sha256']==hashlib.sha256(original).hexdigest()
    expected=b''.join(line for line in original.splitlines(keepends=True)
        if (row:=json.loads(line))['type']=='metadata' or row['end_ns']>0)
    assert Path(proof['active_path']).read_bytes()==expected
    assert next(legacy.WORK.glob('*.jsonl')).read_bytes()==original
    with pytest.raises(ValueError):
        active_view(legacy.WORK,tmp_path/'wrong_depth',sha(module.__file__),sha(legacy.__file__),draft_tokens=2)
