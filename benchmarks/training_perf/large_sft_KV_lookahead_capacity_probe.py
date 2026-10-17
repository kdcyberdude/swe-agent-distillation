"""Bounded full-stage capacity screen after the separate native byte proofs.

Run the real9/12-layer stage twice, retaining full natural32212 token caches.
The represented input is an embedding-row proxy and incoming gradients are
synthetic. There is no model loss, optimizer update, NCCL or MFU admission.
A live1GiB CUDA allocation reserves space for omitted pipeline state; the
full input/incoming tensors also make this a conservative component screen.
"""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import signal
import sys
import time

try:
    from . import large_sft_KV_lookahead_stage as candidate
    from . import large_sft_token_pipeline_diagnostics as original
    from . import large_sft_softmax_stats_cache as statistics
except ImportError:
    import large_sft_KV_lookahead_stage as candidate
    import large_sft_token_pipeline_diagnostics as original
    import large_sft_softmax_stats_cache as statistics

base=original.base
CASES={2:(tuple(range(9)),(6,7,8)),5:(tuple(range(48,60)),(55,56,57,58))}


def validate_plan(plan):
    assert plan['physical_gpu'] in CASES and plan['capacity_only'] is True
    assert plan['worker_seconds']==390 and plan['CUDA_guard_bytes']==2**30
    reference=plan['capacity_operation_admission']
    assert reference and reference.get('sha256'),'Close all6 native operation proofs before this capacity screen'
    assert base.sha(reference['path'])==reference['sha256']
    admission=base.read(reference['path'])
    assert admission['admitted'] and admission['all6_ring_decoder_stage_jobs_closed']
    assert plan['inputs'] in plan['source_sha256']
    for name,digest in admission['source_sha256'].items():assert plan['source_sha256'][name]==digest
    for name,digest in plan['source_sha256'].items():assert base.sha(name)==digest,name
    expected=base.ROOT/'models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors'
    assert Path(plan['checkpoint_identity']['path']).resolve()==expected.resolve()
    return original.verify_checkpoint(plan['checkpoint_identity'])


def validate_execution(report,card,debug):
    indices,cached=CASES[card]
    assert [row['index'] for row in report['layers']]==list(indices)
    for row in report['layers']:
        assert row['attention_calls']==row['replay_calls']==row['skipped_attention_replays']==32
        assert row['native_projection_checks']==dict.fromkeys(('O','gate','up','down'),0)
        assert row['projection_reuses']==dict.fromkeys(('O','gate','up','down'),32)
        cache=row['value_cache'];gpu=row['index'] in cached
        assert cache['closed'] and cache['raw_BF16'] and cache['copy_events']==64
        assert cache['total_tokens']==cache['capacity_tokens']==32212
        assert cache['puts']==cache['prefetches']==cache['takes']==32
        assert cache['host_capacity_bytes']==cache['host_useful_bytes']==32212*(10752 if gpu else 59136)*2
        assert cache['GPU_MLP_capacity_bytes']==(32212*48384*2 if gpu else 0)
        if row['index']%6!=5:
            lookahead=row['native_QKV_lookahead']
            assert lookahead['prepares']==lookahead['discarded_O_stubs']==31
            assert lookahead['base_captures']==lookahead['base_hits']==93
            assert lookahead['base_debug_native_checks']==(93 if debug else 0)
            assert lookahead['fresh_base_outputs']==3 and lookahead['extra_root_events_joined']
            assert lookahead['KV_ring_bytes']==2*16*2048*256*2
        else:
            control,stream=row['global_statistics']
            assert control['stored']==control['consumed']==0
            planes=statistics.planes(32212)*4
            assert stream['stored']==stream['consumed']==planes and stream['warm_duplicates']==0
            assert stream['remaining_entries']==stream['remaining_bytes']==0


def run(plan,output):
    checkpoint=validate_plan(plan)
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[UUIDS[i] for i in range(6)]
    card=plan['physical_gpu'];indices,cached=CASES[card]
    os.environ['CUDA_VISIBLE_DEVICES']=UUIDS[card]
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('390second full-stage capacity bound')))
    signal.alarm(390);began=time.monotonic()
    sys.path.insert(0,str(base.ROOT/'grpo_workstation_lab/adapters'))
    import torch
    from safetensors.torch import save_file
    import qat_bf16_recomputed_policy_v25 as factory
    import qat_actor_native_marlin_linear_v4 as native
    import qat_actor_eager_native_norm_forward_v2 as native_norm
    import qat_full_update as old
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);torch.utils.deterministic.fill_uninitialized_memory=False
    flags=torch.backends.cuda.matmul
    flags.allow_tf32=flags.allow_bf16_reduced_precision_reduction=flags.allow_fp16_reduced_precision_reduction=False
    props=torch.cuda.get_device_properties(0)
    assert str(props.uuid).lower().removeprefix('gpu-')==UUIDS[card].lower().removeprefix('gpu-')
    cap=(28 if card==5 else 23)*2**30;torch.cuda.set_per_process_memory_fraction(cap/props.total_memory)
    output.mkdir(parents=True,exist_ok=False)
    report=dict(schema='large_sft_KV_lookahead_capacity_v1',physical_gpu=card,scope=__doc__,attempts=[],
        source_sha256=plan['source_sha256'],checkpoint_identity_verified=checkpoint,passed=False,complete=False,
        MFU_qualified=False,training_quality_qualified=False,full_pipeline_capacity_admitted=False)
    def publish():
        report.update(seconds=time.monotonic()-began,allocator_cap_bytes=cap,
            peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved())
        base.write(output/'result.json',report)
    try:
        guard=torch.empty(plan['CUDA_guard_bytes'],device='cuda',dtype=torch.uint8)
        report['live_CUDA_guard_bytes']=guard.numel()
        native.disable_native_marlin_cpu_mirror();policy=factory.make_policy(native.BASE)
        assert policy.text_model.config.num_kv_shared_layers==0
        owned=base.load(base.RESEARCH/'sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py','capacity_raw_owner')
        decode=base.load(base.RESEARCH/'sft31_w4_input_vjp_v1.py','capacity_native_decode')
        owner=owned.RawOwner(torch,native,decode.decode_weight,owned.checkpoint_raw_loader,torch.device('cuda',0),4*2**30,root_admitted=True)
        owned.install_into_meta_policy(policy,owner)
        original.parent.materialize(torch,policy,native,old,0,0 if card==2 else 5)
        fixture=base.read(plan['inputs']);ids=torch.tensor(fixture['examples'][2]['input_ids'],device='cuda')
        total=ids.numel();assert total==32212
        with torch.no_grad():root=policy.text_model.embed_tokens(ids[None,:])
        incoming=(torch.randn(root.shape,generator=torch.Generator(device='cpu').manual_seed(731),dtype=torch.bfloat16)*.001).cuda()
        report['full_proxy_input_and_incoming_GPU_bytes']=(root.numel()+incoming.numel())*2
        inputs=output/'represented_inputs.safetensors';save_file(dict(root=root.cpu(),incoming=incoming.cpu()),str(inputs))
        report['inputs']=dict(path=str(inputs),sha256=base.sha(inputs))
        positions={global_attention:policy.text_model.rotary_emb(root,torch.arange(total,device='cuda')[None,:],
            'full_attention' if global_attention else 'sliding_attention') for global_attention in (False,True)}
        execution=candidate.Stage(torch,policy,indices,native,total,positions,GPU_MLP=cached,verify_native_base=True)
        parameters=[p for rows in execution.rows for p in rows]
        unused=base.load(base.RESEARCH/'baseline32k-large-unused-kv-v1.py','capacity_unused_KV')
        with ExitStack() as scopes:
            scopes.enter_context(unused.binding(policy,enabled=True))
            scopes.enter_context(original.parent.fused_norm.binding(policy,torch,native_norm,enabled=True))
            weights=scopes.enter_context(original.parent.prepared.binding(owner,indices,4*2**30,enabled=True))
            scopes.enter_context(execution.binding())
            for attempt in range(2):
                if attempt:
                    execution.reset(total,positions)
                    for layer in execution.layers:
                        if layer.index%6!=5:layer.verify_native_base=False
                gradients=[torch.zeros_like(p) for p in parameters]
                with torch.no_grad():
                    for start in range(0,total,1024):
                        value=execution.forward(root[:,start:min(start+1024,total)],start)
                        assert bool(torch.isfinite(value).all());del value
                execution.begin_backward()
                for start in reversed(range(0,total,1024)):
                    gx,*gp=execution.backward(start,incoming[:,start:min(start+1024,total)],parameters)
                    assert bool(torch.isfinite(gx).all())
                    for target,value in zip(gradients,gp):target.add_(value)
                    del gx,gp
                assert all(bool(torch.isfinite(value).all()) for value in gradients)
                result=execution.finish();validate_execution(result,card,attempt==0)
                report['attempts'].append(dict(attempt=attempt,execution=result,finite_parameter_gradients=len(gradients)))
                publish();del gradients
        report['prepared_weights_after_close']=weights.report()
        assert weights.closed and not weights.values and weights.bytes==0
        assert native._native_prepared==owner.prepared
        owner.close();assert not owner.active and owner.raw_bytes==0 and not owner.raw_items
        assert guard.numel()==2**30 and torch.cuda.max_memory_reserved()<=cap
        report.update(passed=True,complete=True,raw_owner_closed=True);publish();signal.alarm(0)
    except BaseException as error:
        report.update(error=f'{type(error).__name__}: {error}',retained_until_process_teardown=True);publish();raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
