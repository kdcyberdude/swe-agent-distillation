"""Bounded GPU2 word/release proof before using compact frozen input rows."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

try:
    from . import large_sft_run as base
    from . import large_sft_token_pipeline_diagnostics as diagnostics
    from . import large_sft_frozen_embedding_rows as rows
except ImportError:
    import large_sft_run as base
    import large_sft_token_pipeline_diagnostics as diagnostics
    import large_sft_frozen_embedding_rows as rows


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();plan=json.loads(args.plan.read_text())
    assert plan['physical_gpu']==2 and plan['GPU_GiB']==8 and plan['host_GiB']==8 and plan['worker_seconds']==120
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==plan['GPU_UUIDs']
    for name,digest in plan['source_sha256'].items():
        with Path(name).open('rb') as file:assert hashlib.file_digest(file,'sha256').hexdigest()==digest,name
    checkpoint=diagnostics.verify_checkpoint(plan['checkpoint_identity'])
    fixture=base.read(plan['inputs']);selected=rows.tokens(fixture['examples'])
    assert [len(x['input_ids']) for x in fixture['examples']]==[32140,32101,32212,32142,32078,32157]
    assert len(selected)==4531 and fixture['global_target_tokens']==2027
    os.environ['CUDA_DEVICE_MAX_CONNECTIONS']='8'
    import torch
    from safetensors import safe_open
    assert not torch.cuda.is_initialized();torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.cuda.set_device(2)
    torch.use_deterministic_algorithms(True);torch.utils.deterministic.fill_uninitialized_memory=False
    flags=torch.backends.cuda.matmul
    flags.allow_tf32=flags.allow_bf16_reduced_precision_reduction=flags.allow_fp16_reduced_precision_reduction=False
    props=torch.cuda.get_device_properties(2)
    assert str(props.uuid).lower().removeprefix('gpu-')==plan['GPU_UUIDs'][2].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(8*2**30/props.total_memory,2)
    args.output.mkdir(parents=True,exist_ok=False);began=time.monotonic()
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('120s frozen-row proof')));signal.alarm(120)
    report=dict(passed=False,source_sha256=plan['source_sha256'],checkpoint=checkpoint,physical_gpu=2,
        MFU_qualified=False,training_quality_qualified=False,actual_model_memory_qualified=False,actual_SFT_FLOPs_credited=0)
    try:
        sys.path.insert(0,str(base.ROOT/'grpo_workstation_lab/adapters'))
        import qat_bf16_recomputed_policy_v25 as factory
        import qat_actor_native_marlin_linear_v4 as native
        import qat_full_update as old
        assert (native.BASE/'model.safetensors').resolve()==Path(plan['checkpoint_identity']['path']).resolve()
        native.disable_native_marlin_cpu_mirror();policy=factory.make_policy(native.BASE)
        with safe_open(str(native.BASE/'model.safetensors'),framework='pt',device='cpu') as reader:
            policy.text_model.embed_tokens.weight=policy.lm_head.weight=torch.nn.Parameter(
                reader.get_tensor('model.language_model.embed_tokens.weight').to(device=2,dtype=torch.bfloat16),requires_grad=False)
        old.resum.materialize_nonpersistent_buffers(policy,torch.device('cuda',2))
        report['native_embedding_class']=type(policy.text_model.embed_tokens).__module__+'.'+type(policy.text_model.embed_tokens).__name__
        proof=rows.install(torch,policy.text_model.embed_tokens,policy.lm_head,selected)
        assert proof['measured_requested_byte_decrease_after_CUDA_join']==proof['freed_logical_bytes']>0
        assert proof['selected_scaled_embedding_words_exact']==4531*5376 and proof['original_parameter_object_released']
        torch.cuda.empty_cache();assert torch.cuda.max_memory_reserved(2)<=8*2**30
        assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=8*2**30
        assert diagnostics.verify_checkpoint(plan['checkpoint_identity'])==checkpoint
        report.update(passed=True,frozen_rows=proof,
            scope='Actual factory25 scaled embedding onGPU2; all4531 selected rows/24,358,656 BF16 words match original full table. No new arithmetic, frozen-model export, training update, LM-head pruning or model fit/performance claim.')
    except BaseException as error:report['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:
        signal.alarm(0);report.update(seconds=time.monotonic()-began,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(2),
            peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(2),peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        (args.output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
