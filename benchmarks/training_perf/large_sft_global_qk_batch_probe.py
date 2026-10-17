"""Bounded global-QK batching screen before any model integration.

Compare every FP32 score bit with the four original 2D GEMMs first. Only
byte-identical cases proceed to full-coordinate same-input FP64 checks.
This changes no softmax, PV or gradient accumulation in a training worker.
"""
import argparse
import os
from pathlib import Path
import signal
import time

try:
    from . import large_sft_native_softmax_probe as shared
    from . import large_sft_dense_linear_probe as timing
except ImportError:
    import large_sft_native_softmax_probe as shared
    import large_sft_dense_linear_probe as timing

base = timing.base


def run(plan,output):
    for path,digest in plan['source_sha256'].items():assert base.sha(path) == digest
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == [UUIDS[i] for i in range(6)]
    card = plan['physical_gpu']
    assert card in (2,5)
    os.environ['CUDA_VISIBLE_DEVICES'] = UUIDS[card]
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('180second global-QK bound')))
    signal.alarm(180)
    began = time.monotonic()
    import torch
    from safetensors.torch import load_file
    import large_sft_rmsnorm_oracle as metrics
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    flags = torch.backends.cuda.matmul
    flags.allow_tf32 = flags.allow_bf16_reduced_precision_reduction = flags.allow_fp16_reduced_precision_reduction = False
    props = torch.cuda.get_device_properties(0)
    assert str(props.uuid).lower().removeprefix('gpu-') == UUIDS[card].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(12*2**30/props.total_memory)
    manifest,(window,total,heads),evidence,_ = shared.raw.load_diagnostic_metadata(Path(plan['diagnostic_job']),59)
    assert (window,total,heads) == (None,32212,4)
    tensors = []
    for name in ('Q','K'):
        metadata = manifest['tensors'][name]
        cpu = load_file(metadata['path'])[name]
        tensors.append(shared.raw.rebuild(torch,cpu,metadata,'cuda'))
        del cpu
    q,k = tensors
    output.mkdir(parents=True,exist_ok=False)
    report = dict(schema='large_sft_global_QK_batch_screen_v1',physical_gpu=card,
        runtime_uuid=str(props.uuid),source_sha256=plan['source_sha256'],evidence_sha256=evidence,
        policy=metrics.POLICY,cases=[],complete=False,MFU_qualified=False,training_quality_qualified=False)
    def publish():
        report.update(seconds=time.monotonic()-began,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated())
        base.write(output/'result.json',report)
    for end in (12288,16384,24576,32000,32212):
        start = (end-1)//256*256
        length = end-start
        def control():
            return torch.stack([torch.mm(q[0,8*head:8*(head+1),start:end].reshape(8*length,512),
                k[0,head,:end].T,out_dtype=torch.float32) for head in range(4)])
        def candidate():
            left = q[0,:,start:end].reshape(4,8*length,512)
            return torch.bmm(left,k[0,:,:end].transpose(1,2),out_dtype=torch.float32)
        original,actual = control(),candidate()
        equal = torch.equal(original.view(torch.int32),actual.view(torch.int32))
        row = dict(query_start=start,query_length=length,keys=end,all_FP32_score_bytes_equal=equal,
            differing_FP32_scores=int((original.view(torch.int32) != actual.view(torch.int32)).sum()),
            accuracy_chunks=[],passed=False)
        report['cases'].append(row);publish()
        if not equal:
            report.update(complete=True,passed=False,decision='Reject strict-score batching before model; FP32 scores differ.')
            publish();signal.alarm(0);return
        del original
        for head in range(4):
            left = q[0,8*head:8*(head+1),start:end].reshape(8*length,512)
            right = k[0,head,:end].T.double()
            for first in range(0,8*length,128):
                expected = left[first:first+128].double()@right
                check = metrics.metric(torch,actual[head,first:first+128],expected)
                passed = check['finite'] and check['relative_L2'] <= .005 and check['max_representation_excess_over_RMS'] <= .02 and check['significant_outlier_count'] == 0
                row['accuracy_chunks'].append(dict(head=head,first=first,rows=expected.shape[0],comparison=check,passed=passed))
                if not passed:publish()
                assert passed,'Fixed complete-coordinate global QK FP64 gate failed'
                del expected
            del right
        del actual,left
        original_time = timing.timed(torch,control)
        candidate_time = timing.timed(torch,candidate)
        row.update(passed=True,timing=dict(native=original_time,candidate=candidate_time),
            speedup=original_time['median_seconds']/candidate_time['median_seconds'],
            FP64_coordinates_checked=4*8*length*end)
        publish()
    report.update(complete=True,passed=True,decision='Primitive only; require useful speed gain and original per-head downstream operations before any model pilot.')
    publish();signal.alarm(0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    run(base.read(args.plan),args.output)
