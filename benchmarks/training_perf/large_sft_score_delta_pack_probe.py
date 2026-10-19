"""Full native-byte/FP64 screen of score-derived delta and joint P/dS pack.

Native QK and dP contractions are held fixed. Reference softmax, delta and dS
use FP64 on those same represented FP32 operands. Include actual, dense and
zero incoming gradients; proxy speed excludes the unchanged GEMMs.
"""
import argparse
import inspect
import itertools
import os
from pathlib import Path
import signal
import time

try:
    from . import large_sft_score_delta_pack as candidate
    from . import large_sft_native_softmax_stats as exporter
    from . import large_sft_native_softmax_probe as shared
    from . import large_sft_joined_pack256_attention as packed
    from . import large_sft_dense_linear_probe as timing
except ImportError:
    import large_sft_score_delta_pack as candidate
    import large_sft_native_softmax_stats as exporter
    import large_sft_native_softmax_probe as shared
    import large_sft_joined_pack256_attention as packed
    import large_sft_dense_linear_probe as timing

base = timing.base


def run(plan,output):
    for path,digest in plan['source_sha256'].items():assert base.sha(path) == digest
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == [UUIDS[i] for i in range(6)]
    card = plan['physical_gpu']
    assert card in (2,5)
    os.environ['CUDA_VISIBLE_DEVICES'] = UUIDS[card]
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('280second score-PDS screen')))
    signal.alarm(280)
    began = time.monotonic()
    import torch
    from safetensors.torch import load_file
    import large_sft_rmsnorm_oracle as metrics
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    flags = torch.backends.cuda.matmul
    flags.allow_tf32 = flags.allow_bf16_reduced_precision_reduction = flags.allow_fp16_reduced_precision_reduction = False
    props = torch.cuda.get_device_properties(0)
    assert str(props.uuid).lower().removeprefix('gpu-') == UUIDS[card].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(12*2**30/props.total_memory)
    manifest,(window,total,heads),evidence,_ = shared.raw.load_diagnostic_metadata(Path(plan['diagnostic_job']),59)
    assert (window,total,heads) == (None,32212,4)
    operands = []
    for name in ('Q','K','V','gO'):
        metadata = manifest['tensors'][name]
        cpu = load_file(metadata['path'])[name]
        operands.append(shared.raw.rebuild(torch,cpu,metadata,'cuda'))
        del cpu
    q,k,v,incoming = operands
    native = shared.fused.bind(torch,plan['upstream'],plan['license'],plan['native_build_directory'])
    exported = exporter.bind(torch,plan['upstream'],plan['license'],plan['stats_build_directory'])
    delta_backend = candidate.parent.bind(torch,plan['delta_build_directory'])
    backend = candidate.bind(torch,plan['build_directory'])
    operation = inspect.getclosurevars(packed.create(torch,enabled=True).vjp).globals['_compute']
    native_ds_pack4D = operation.__globals__['_fused_pack']
    def native_ds_pack(torch,p,dp,delta,first,ledger):
        dh,dl = native_ds_pack4D(torch,p.unsqueeze(0),dp.unsqueeze(0),delta.unsqueeze(0),first,ledger)
        return dh.squeeze(0),dl.squeeze(0)
    output.mkdir(parents=True,exist_ok=False)
    report = dict(schema='large_sft_score_delta_pack_screen_v1',physical_gpu=card,
        runtime_uuid=str(props.uuid),source_sha256=plan['source_sha256'],evidence_sha256=evidence,
        binary_path=backend.__file__,binary_sha256=base.sha(backend.__file__),
        policy=metrics.POLICY,cases=[],complete=False,MFU_qualified=False,
        training_quality_qualified=False,scope=__doc__)
    def publish():
        report.update(seconds=time.monotonic()-began,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated())
        base.write(output/'result.json',report)
    def equal(a,b):
        dtype = torch.int32 if a.dtype == torch.float32 else torch.int16
        return torch.equal(a.view(dtype),b.view(dtype))
    cases = [(head,end,kind,False) for head,end,kind in itertools.product(
        range(4),(12288,16384,24576,32212),('actual','dense'))]
    cases.extend([(0,32212,'dense',True),(0,32212,'zero',False)])
    for head,end,kind,zero_logits in cases:
        start = (end-1)//256*256
        length = end-start
        left = q[0,head*8:head*8+8,start:end].reshape(8*length,512)
        right = k[0,head,:end].T
        logits = torch.zeros((8,length,end),device='cuda',dtype=torch.float32) if zero_logits else torch.mm(
            left,right,out_dtype=torch.float32).reshape(8,length,end)
        if kind == 'actual':go = incoming[0,start:end,head*8:head*8+8].transpose(0,1).reshape(1,8*length,512)
        else:
            generator = torch.Generator(device='cpu').manual_seed(19+head+end)
            go = (torch.randn((1,8*length,512),generator=generator,dtype=torch.bfloat16)*.001).cuda()
            if kind == 'zero':go.zero_()
        dp = torch.bmm(go,v[0,head,:end].T.unsqueeze(0),out_dtype=torch.float32).reshape(8,length,end)
        ph,pl,p = native.pack(logits,start,length,True)
        stats_output = exported.pack(logits,start,length,True)
        statistics = stats_output[3]
        assert all(equal(a,b) for a,b in zip(stats_output[:3],(ph,pl,p)))
        delta = delta_backend.delta(p,dp)
        dh,dl = native_ds_pack(torch,p,dp,delta,False,None)
        ds = p*(dp-delta)
        proposed_delta = backend.delta(logits,dp,statistics,start,length)
        proposed = backend.pack(logits,dp,statistics,proposed_delta,start,length,True)
        bits = [equal(a,b) for a,b in zip(proposed,(ph,pl,dh,dl,p,ds))]
        delta_bits = equal(delta,proposed_delta)
        mask = torch.arange(end,device='cuda')[None,:] <= torch.arange(start,end,device='cuda')[:,None]
        probability_reference = logits.double().masked_fill_(~mask,-float('inf')).softmax(-1)
        delta_reference = (probability_reference*dp.double()).sum(-1,keepdim=True)
        derivative_reference = probability_reference*(dp.double()-delta_reference)
        checks = {name:metrics.metric(torch,actual,reference) for name,actual,reference in (
            ('probability',proposed[4],probability_reference),('delta',proposed_delta,delta_reference),
            ('derivative',proposed[5],derivative_reference))}
        passed = all(bits) and delta_bits and all(m['finite'] and m['relative_L2'] <= .005
            and m['max_representation_excess_over_RMS'] <= .02 and m['significant_outlier_count'] == 0
            for m in checks.values())
        row = dict(KV_head=head,query_start=start,query_length=length,classes=end,incoming=kind,
            zero_logits=zero_logits,nonzero_dP_elements=int(dp.count_nonzero()),
            all_PH_PL_DH_DL_P_DS_bytes_equal=bits,all_delta_FP32_bytes_equal=delta_bits,
            comparisons_FP64=checks,passed=passed)
        report['cases'].append(row)
        publish()
        assert passed,'Fixed native-byte or FP64 score/delta/PDS gate failed'
        del proposed,ph,pl,p,delta,dh,dl,ds,stats_output,proposed_delta
        del probability_reference,delta_reference,derivative_reference,mask
        def control():
            ph,pl,p = native.pack(logits,start,length,True)
            delta = delta_backend.delta(p,dp)
            dh,dl = native_ds_pack(torch,p,dp,delta,False,None)
            return ph,pl,dh,dl
        def proposed():
            delta = backend.delta(logits,dp,statistics,start,length)
            return backend.pack(logits,dp,statistics,delta,start,length,False)
        control_time = timing.timed(torch,control)
        candidate_time = timing.timed(torch,proposed)
        row.update(timing=dict(native=control_time,candidate=candidate_time),
            pipeline_speedup=control_time['median_seconds']/candidate_time['median_seconds'])
        publish()
        del logits,go,dp,statistics
    report.update(complete=True,passed=True)
    assert len(report['cases']) == 34
    publish()
    signal.alarm(0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    run(base.read(args.plan),args.output)
