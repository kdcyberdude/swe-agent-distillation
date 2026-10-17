"""Actual native Doc2 forward boundaries through the first pipeline stage.

Same4090/seed/B0/checkpoint, original layers0..8 and GPU MLP cache8. Forward
only: no head, loss, backward, optimizer, distributed update or MFU admission.
"""
import argparse
from contextlib import ExitStack,contextmanager
import os
from pathlib import Path
import signal
import sys
import time

try:
    from . import large_sft_actual_local_layer_probe as actual
    from . import large_sft_actual_local_layer_diagnostic as retained
except ImportError:
    import large_sft_actual_local_layer_probe as actual
    import large_sft_actual_local_layer_diagnostic as retained

base=actual.base


class Compare:
    def __init__(self,torch,output,references):
        self.torch,self.output,self.references=torch,output,references
        self.rows=[];self.saved=set()

    def observe(self,point,start,value):
        end=start+value.shape[1];expected=self.references[point][:,start:end]
        cpu=value.detach().cpu().contiguous()
        assert cpu.shape==expected.shape and cpu.dtype==expected.dtype==self.torch.bfloat16
        bits=self.torch.equal(cpu.view(self.torch.int16),expected.view(self.torch.int16))
        record=dict(point=point,start=start,end=end,all_bytes=bits)
        if not bits and point not in self.saved:
            retained.retain(self.torch,self.output,f'point{point}_start{start}',dict(actual=cpu,expected=expected))
            record['difference']=actual.metrics(self.torch,cpu,expected);self.saved.add(point)
        self.rows.append(record)
        return bits


@contextmanager
def input_hook(module,callback):
    def observe(module,args):
        callback(args[0])
    handle=module.register_forward_pre_hook(observe)
    try:yield
    finally:handle.remove()


def run(plan,output):
    actual.verify_case(plan);identity=actual.diagnostics.verify_checkpoint(plan['checkpoint_identity'])
    for path,digest in plan['source_sha256'].items():assert base.sha(path)==digest,path
    acceptance=base.read(actual.case(plan)['native_chain_acceptance']['path'])
    points={row['layer']:row for row in acceptance['actual_tensor_records'] if row['kind']=='root' and row['layer'] in (0,5,9)}
    assert set(points)=={0,5,9}
    for record in points.values():assert base.sha(record['path'])==record['sha256']
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[UUIDS[i] for i in range(6)]
    assert plan['physical_gpu']==2 and plan['worker_seconds']==240
    os.environ['CUDA_VISIBLE_DEVICES']=UUIDS[2]
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('240second first-stage forward bound')))
    signal.alarm(240);began=time.monotonic()
    sys.path.insert(0,str(base.ROOT/'grpo_workstation_lab/adapters'))
    import torch
    from safetensors.torch import load_file
    import qat_bf16_recomputed_policy_v25 as factory
    import qat_actor_native_marlin_linear_v4 as native
    import qat_actor_eager_native_norm_forward_v2 as native_norm
    import qat_full_update as old
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);torch.utils.deterministic.fill_uninitialized_memory=False
    flags=torch.backends.cuda.matmul
    flags.allow_tf32=flags.allow_bf16_reduced_precision_reduction=flags.allow_fp16_reduced_precision_reduction=False
    props=torch.cuda.get_device_properties(0)
    assert str(props.uuid).lower().removeprefix('gpu-')==UUIDS[2].lower().removeprefix('gpu-')
    cap=23*2**30;torch.cuda.set_per_process_memory_fraction(cap/props.total_memory)
    output.mkdir(parents=True,exist_ok=False)
    reference={index:load_file(record['path'])['root'] for index,record in points.items()}
    assert all(tuple(value.shape)==(1,32212,5376) for value in reference.values())
    compare=Compare(torch,output,reference)
    report=dict(schema='large_sft_actual_first_stage_forward_v1',scope=__doc__,source_sha256=plan['source_sha256'],
        checkpoint_identity_verified=identity,represented_native_roots=points,checks=compare.rows,complete=False,passed=False,
        MFU_qualified=False,training_quality_qualified=False,backward_executed=False,optimizer_steps=0)
    def publish():
        report.update(seconds=time.monotonic()-began,allocator_cap_bytes=cap,
            peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved())
        base.write(output/'result.json',report)
    try:
        native.disable_native_marlin_cpu_mirror();policy=factory.make_policy(native.BASE)
        owned=base.load(base.RESEARCH/'sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py','actual_forward_owner')
        decode=base.load(base.RESEARCH/'sft31_w4_input_vjp_v1.py','actual_forward_decode')
        owner=owned.RawOwner(torch,native,decode.decode_weight,owned.checkpoint_raw_loader,torch.device('cuda',0),4*2**30,root_admitted=True)
        owned.install_into_meta_policy(policy,owner)
        report['checkpoint_layer_scalars']=actual.canonical.materialize(torch,policy,native,old,0,0)
        assert report['checkpoint_layer_scalars']['sha256']==plan['expected_checkpoint_layer_scalar_sha256']
        report['initial_adapter_sha256']=actual.adapter_digest(torch,policy,plan)
        fixture=base.read(plan['inputs']);ids=torch.tensor(fixture['examples'][2]['input_ids'],device='cuda')
        total=ids.numel();assert total==32212
        with torch.no_grad():root=policy.text_model.embed_tokens(ids[None,:])
        positions={global_attention:policy.text_model.rotary_emb(root,torch.arange(total,device='cuda')[None,:],
            'full_attention' if global_attention else 'sliding_attention') for global_attention in (False,True)}
        execution=actual.production.Stage(torch,policy,list(range(9)),native,total,positions,GPU_MLP=[8])
        unused=base.load(base.RESEARCH/'baseline32k-large-unused-kv-v1.py','actual_forward_unused_KV')
        with ExitStack() as scopes:
            scopes.enter_context(unused.binding(policy,enabled=True))
            scopes.enter_context(actual.canonical.parent.fused_norm.binding(policy,torch,native_norm,enabled=True))
            weights=scopes.enter_context(actual.canonical.parent.prepared.binding(owner,list(range(9)),4*2**30,enabled=True))
            scopes.enter_context(execution.binding())
            scopes.enter_context(input_hook(policy.text_model.layers[5],lambda value:compare.observe(5,execution.layers[5].start,value)))
            with torch.no_grad():
                for start in range(0,total,1024):
                    end=min(start+1024,total)
                    assert compare.observe(0,start,root[:,start:end]),'Initial native embedding bytes differ'
                    value=execution.forward(root[:,start:end],start)
                    compare.observe(9,start,value);publish();del value
            forward=[]
            for layer in execution.layers:
                layer.frame.forward_cursor.finish();layer.values.forward_cursor.finish();layer.values.stream.synchronize()
                assert layer.values.puts==32 and layer.values.prefetches==layer.values.takes==0
                forward.append(dict(index=layer.index,cache=layer.values.report(),all_D2H_events_joined=all(event.query() for event in layer.values.events)))
            report['forward_caches']=forward
        report['prepared_weights_after_close']=weights.report();owner.close()
        assert weights.closed and not owner.active and not owner.raw_items
        assert len(compare.rows)==96 and torch.cuda.max_memory_reserved()<=cap
        report.update(complete=True,passed=all(row['all_bytes'] for row in compare.rows),raw_owner_closed=True,
            forward_only_caches_unconsumed=True,hook_restored=True)
        publish();signal.alarm(0)
        assert report['passed'],'First-stage pipeline forward differs from actual native boundaries'
    except BaseException as error:
        report.update(error=f'{type(error).__name__}: {error}');publish();raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
