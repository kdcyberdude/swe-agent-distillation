"""Reuse the eager API comparison with the frozen Qwen quality engine settings."""
import argparse
import json
from pathlib import Path

import inference_adk_qwen_eager_matched as original
from inference_adk_request_screen import sha


def contract(spec):
    path=Path(spec['quality_spec'])
    if sha(path)!=spec['quality_spec_sha256']:raise ValueError('Frozen Qwen quality configuration changed')
    quality=json.loads(path.read_text());engine=quality['engine_config'];c=spec['overrides'];flags=c['vllm_extra_args']
    def value(flag):
        if flags.count(flag)!=1:raise ValueError('Require one original quality setting: '+flag)
        return flags[flags.index(flag)+1]
    expected={'model_dir':'model','tensor_parallel':'tensor_parallel_size','pipeline_parallel':'pipeline_parallel_size',
              'context_length':'max_model_len','gpu_memory_utilization':'gpu_memory_utilization'}
    if any(c[k]!=engine[v] for k,v in expected.items()) or c['data_parallel']!=1:
        raise ValueError('Preserve original quality checkpoint/topology/context/memory')
    if (spec['serving_gpu_uuids']!=quality['serving_gpu_uuids'] or spec['image_id']!=quality['image_id'] or
            spec['mirage']['bundle']!=quality['bundle'] or spec['mirage']['files_sha256']!=quality['bundle_sha256']):
        raise ValueError('Preserve original quality runtime and physical GPU order')
    if (engine['seed']!=42 or value('--seed')!='42' or engine['enable_prefix_caching'] is not False or
            '--no-enable-prefix-caching' not in flags or '--enable-prefix-caching' in flags or
            engine['async_scheduling'] is not True or '--async-scheduling' not in flags or
            engine['enforce_eager'] is not True or '--enforce-eager' not in flags or
            engine['language_model_only'] is not True or '--language-model-only' not in flags):
        raise ValueError('Require original quality eager/seed42/APCoff/async/language-only settings')
    scalars={'--dtype':'dtype','--max-num-seqs':'max_num_seqs','--max-num-batched-tokens':'max_num_batched_tokens',
             '--kv-cache-dtype':'kv_cache_dtype','--mamba-ssm-cache-dtype':'mamba_ssm_cache_dtype',
             '--mamba-cache-mode':'mamba_cache_mode','--worker-cls':'worker_cls'}
    structured={'--compilation-config':'compilation_config','--speculative-config':'speculative_config',
                '--kernel-config':'kernel_config','--additional-config':'additional_config'}
    if (any(value(k)!=str(engine[v]) for k,v in scalars.items()) or
            any(json.loads(value(k))!=engine[v] for k,v in structured.items())):
        raise ValueError('Preserve all frozen quality kernel/cache/MTP/compilation settings')
    return quality


def run(args,spec):
    contract(spec)
    original.run(args,spec)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
