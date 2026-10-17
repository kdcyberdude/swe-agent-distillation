import copy
import json
from pathlib import Path

import pytest

import inference_adk_qwen_quality_mode_matched as screen


def fixture():
    path=Path(__file__).parent/'research/inference_mirage_qwen_functional_20261016_v2.json'
    quality=json.loads(path.read_text());engine=quality['engine_config']
    flags=['--seed','42','--no-enable-prefix-caching','--async-scheduling','--enforce-eager','--language-model-only']
    for flag,key in {'--dtype':'dtype','--max-num-seqs':'max_num_seqs','--max-num-batched-tokens':'max_num_batched_tokens',
                     '--kv-cache-dtype':'kv_cache_dtype','--mamba-ssm-cache-dtype':'mamba_ssm_cache_dtype',
                     '--mamba-cache-mode':'mamba_cache_mode','--worker-cls':'worker_cls'}.items():
        flags.extend([flag,str(engine[key])])
    for flag,key in {'--compilation-config':'compilation_config','--speculative-config':'speculative_config',
                     '--kernel-config':'kernel_config','--additional-config':'additional_config'}.items():
        flags.extend([flag,json.dumps(engine[key])])
    return dict(quality_spec=str(path),quality_spec_sha256=screen.sha(path),image_id=quality['image_id'],
        serving_gpu_uuids=quality['serving_gpu_uuids'],mirage=dict(bundle=quality['bundle'],files_sha256=quality['bundle_sha256']),
        overrides=dict(model_dir=engine['model'],tensor_parallel=1,pipeline_parallel=6,data_parallel=1,
                       context_length=32768,gpu_memory_utilization=.8,vllm_extra_args=flags))


def test_exact_actual_frozen_quality_configuration_dispatches_unchanged_controller(monkeypatch):
    spec=fixture();before=copy.deepcopy(spec);seen=[];token=object()
    monkeypatch.setattr(screen.original,'run',lambda args,settings:seen.append((args,settings)))
    screen.run(token,spec)
    assert seen==[(token,spec)] and spec==before


@pytest.mark.parametrize('fault',['seed','APC','async','SSM','MTP','dtype','chunk','bundle','UUID','topology','eager','source'])
def test_mode_guard_rejects_drift_from_original_quality_before_any_startup(fault,monkeypatch):
    spec=fixture();flags=spec['overrides']['vllm_extra_args'];started=[]
    if fault=='seed':flags[flags.index('--seed')+1]='0'
    elif fault=='APC':flags[flags.index('--no-enable-prefix-caching')]='--enable-prefix-caching'
    elif fault=='async':flags.remove('--async-scheduling')
    elif fault=='SSM':flags[flags.index('--mamba-ssm-cache-dtype')+1]='bfloat16'
    elif fault=='MTP':flags[flags.index('--speculative-config')+1]=json.dumps(dict(method='mtp',num_speculative_tokens=3))
    elif fault=='dtype':flags[flags.index('--dtype')+1]='float16'
    elif fault=='chunk':flags[flags.index('--max-num-batched-tokens')+1]='4096'
    elif fault=='bundle':spec['mirage']['bundle']+='changed'
    elif fault=='UUID':spec['serving_gpu_uuids']=list(reversed(spec['serving_gpu_uuids']))
    elif fault=='topology':spec['overrides']['pipeline_parallel']=3
    elif fault=='eager':flags.remove('--enforce-eager')
    else:spec['quality_spec_sha256']='0'*64
    monkeypatch.setattr(screen.original,'run',lambda *args:started.append(args))
    with pytest.raises(ValueError):screen.run(None,spec)
    assert not started
