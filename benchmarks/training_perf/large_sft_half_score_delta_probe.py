"""Native-query256 global backward pack/products with scaled FP16 operands.

Native forward, QK, dP, softmax, delta and dS stay fixed. Validate original
FP32 P/dS and BF16 right operands against FP64, including conversion error.
Timing includes derivative-scale generation, packing, three matrix products,
right-operand conversion and output unscaling. No model/MFU qualification.
"""
import argparse
import inspect
from pathlib import Path

try:
    from . import large_sft_global_qk_batch_probe as setup
    from . import large_sft_half_score_delta as candidate
    from . import large_sft_native_softmax_stats as statistics
    from . import large_sft_native_kv_product as native_kv
except ImportError:
    import large_sft_global_qk_batch_probe as setup
    import large_sft_half_score_delta as candidate
    import large_sft_native_softmax_stats as statistics
    import large_sft_native_kv_product as native_kv

base = setup.base


def operations(torch,q,k,v,go,plan,output,card,props,evidence,began,metrics):
    output.mkdir(parents=True,exist_ok=False)
    native = candidate.parent.bind(torch,plan['control_build_directory'])
    backend = candidate.bind(torch,plan['build_directory'])
    exporter = statistics.bind(torch,plan['upstream'],plan['license'],plan['stats_build_directory'])
    report = dict(schema='large_sft_half_score_delta_operation_v1',physical_gpu=card,
        runtime_uuid=str(props.uuid),source_sha256=plan['source_sha256'],evidence_sha256=evidence,
        cases=[],complete=False,policy=metrics.POLICY,scope=__doc__,
        binary_path=backend.__file__,binary_sha256=base.sha(backend.__file__),
        MFU_qualified=False,training_quality_qualified=False)
    def publish():
        report.update(seconds=setup.time.monotonic()-began,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated())
        base.write(output/'result.json',report)
    def mm(a,b):return torch.bmm(a,b,out_dtype=torch.float32)
    def equal(a,b):return torch.equal(a.view(torch.int32),b.view(torch.int32))
    for head in range(4):
        for end in (16384,32212):
            start = (end-1)//256*256
            length = end-start
            query = q[0,head*8:head*8+8,start:end].reshape(1,8*length,512)
            key,value = k[:,head,:end],v[:,head,:end]
            scores = mm(query,key.transpose(1,2)).reshape(8,length,end)
            stats = exporter.pack(scores,start,length,False)[3]
            for kind in ('actual','dense','zero'):
                if kind == 'actual':incoming = go[0,start:end,head*8:head*8+8].transpose(0,1).reshape(1,8*length,512)
                else:
                    generator = torch.Generator(device='cpu').manual_seed(43+head+end)
                    incoming = torch.randn((1,8*length,512),generator=generator,dtype=torch.bfloat16).cuda()
                    if kind == 'zero':incoming.zero_()
                dp = mm(incoming,value.transpose(1,2)).reshape_as(scores)
                def control(debug=False):
                    delta,ph,pl,dh,dl,p,ds = native.fused(scores,dp,stats,start,length,debug)
                    ph,pl,dh,dl = [a.reshape(1,8*length,end) for a in (ph,pl,dh,dl)]
                    dq = mm(dh,key)+mm(dl,key)
                    dk = native_kv.product(torch,dh.transpose(1,2),dl.transpose(1,2),query)
                    dv = native_kv.product(torch,ph.transpose(1,2),pl.transpose(1,2),incoming)
                    return (dq,dk,dv),(delta,p,ds)
                def proposed(debug=False):
                    shift = candidate.derivative_shift(torch,dp)
                    delta,ph,pl,dh,dl,p,ds = backend.fused(scores,dp,stats,shift,start,length,debug)
                    assert ph.data_ptr() == pl.data_ptr() and dh.data_ptr() == dl.data_ptr()
                    ph,dh = [a.reshape(1,8*length,end) for a in (ph,dh)]
                    dq = candidate.product(torch,dh,key,shift)
                    dk = candidate.product(torch,dh.transpose(1,2),query,shift)
                    dv = candidate.product(torch,ph.transpose(1,2),incoming,14)
                    return (dq,dk,dv),(delta,p,ds)
                versions = [x._version for x in (scores,dp,stats,query,key,value,incoming)]
                expected,original = control(True)
                actual,debug = proposed(True)
                row = dict(KV_head=head,classes=end,query_start=start,query_length=length,incoming=kind,
                    all_native_delta_P_DS_FP32_bits=[equal(a,b) for a,b in zip(original,debug)],
                    comparisons=[],passed=False)
                report['cases'].append(row);publish()
                assert all(row['all_native_delta_P_DS_FP32_bits']), 'FP32 native reduction/probability/derivative changed'
                del debug
                p,ds = original[1:]
                operands = [(ds.reshape(8*length,end),key[0]),
                    (ds.reshape(8*length,end).T,query[0]),(p.reshape(8*length,end).T,incoming[0])]
                for name,a,b,native_output,actual_output in zip(('DQ','DK','DV'),
                        (x[0] for x in operands),(x[1] for x in operands),expected,actual):
                    reference = a.double()@b.double()
                    checks = {name:metrics.metric(torch,result[0],reference) for name,result in (
                        ('native',native_output),('candidate',actual_output))}
                    passed = all(c['finite'] and c['relative_L2']<=.005
                        and c['max_representation_excess_over_RMS']<=.02
                        and c['significant_outlier_count']==0 for c in checks.values())
                    row['comparisons'].append(dict(operation=name,full_FP64_coordinates=reference.numel(),checks=checks,passed=passed))
                    publish()
                    assert passed, 'Fixed original-represented-input full FP64 contraction gate failed'
                    del reference
                row['operands_unmutated'] = versions == [x._version for x in (scores,dp,stats,query,key,value,incoming)]
                assert row['operands_unmutated']
                if kind == 'zero':assert all(not result.count_nonzero() for result in actual)
                del expected,actual,original,p,ds,operands,native_output,actual_output,a,b,checks
                original_time = setup.timing.timed(torch,control)
                candidate_time = setup.timing.timed(torch,proposed)
                row.update(passed=True,timing=dict(native=original_time,candidate=candidate_time),
                    whole_pack_and_three_products_speedup=original_time['median_seconds']/candidate_time['median_seconds'])
                publish()
                del dp,incoming
            del query,key,value,scores,stats
    assert len(report['cases']) == 24
    report.update(complete=True,passed=all(r['passed'] for r in report['cases']))
    publish();setup.signal.alarm(0)


def run(plan,output):
    original = inspect.getsource(setup.run)
    prefix = original[:original.index('    output.mkdir(parents=True,exist_ok=False)\n')]
    seams = [("    for name in ('Q','K'):\n","    for name in ('Q','K','V','gO'):\n"),
        ('    q,k = tensors\n','    q,k,v,go = tensors\n'),
        ('signal.alarm(180)','signal.alarm(300)'),
        ('180second global-QK bound','300second scaled-half global products bound')]
    changed = prefix
    for before,after in seams:
        assert changed.count(before) == 1
        changed = changed.replace(before,after,1)
    inverse = changed
    for before,after in reversed(seams):inverse = inverse.replace(after,before,1)
    assert inverse == prefix
    changed += '    return _operations(torch,q,k,v,go,plan,output,card,props,evidence,began,metrics)\n'
    namespace = {**vars(setup),'_operations':operations}
    exec(compile(changed,__file__+':retained_setup_inverse','exec'),namespace)
    return namespace['run'](plan,output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    run(base.read(args.plan),args.output)
