"""Isolate exact FP32 global attention GEMMs for three/four KV-head batches."""
import argparse
import inspect
from pathlib import Path

try:
    from . import large_sft_global_qk_batch_probe as setup
    from . import large_sft_score_delta_pack as joint
    from . import large_sft_native_softmax_stats as statistics
    from . import large_sft_native_kv_product as native_kv
except ImportError:
    import large_sft_global_qk_batch_probe as setup
    import large_sft_score_delta_pack as joint
    import large_sft_native_softmax_stats as statistics
    import large_sft_native_kv_product as native_kv

base = setup.base


def operations(torch,q,k,v,go,plan,output,card,props,evidence,began,metrics):
    output.mkdir(parents=True,exist_ok=False)
    report = dict(schema='large_sft_global_VJP_batch_screen_v1',physical_gpu=card,
        runtime_uuid=str(props.uuid),source_sha256=plan['source_sha256'],evidence_sha256=evidence,
        cases=[],complete=False,MFU_qualified=False,training_quality_qualified=False,
        policy=metrics.POLICY,timing_scope='Prepared BF16 matrix operands. Timed native calls produce and discard each per-head result separately; no reference stacking copy. Excludes input reshapes and probability/derivative packing for both variants.')
    exported = statistics.bind(torch,plan['upstream'],plan['license'],plan['stats_build_directory'])
    backend = joint.bind(torch,plan['build_directory'])
    def publish():
        report.update(seconds=setup.time.monotonic()-began,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated())
        base.write(output/'result.json',report)
    def mm(a,b):return torch.bmm(a,b,out_dtype=torch.float32)
    def dual(high,low,value):return mm(high,value)+mm(low,value)
    for heads in (3,4):
        first = 4-heads
        for end in (16384,32212):
            start = (end-1)//256*256;length = end-start
            query = q[0,first*8:,start:end].reshape(heads,8*length,512)
            key,value = k[0,first:,:end],v[0,first:,:end]
            incoming = go[0,start:end,first*8:].transpose(0,1).reshape(heads,8*length,512)
            scores = torch.stack([mm(query[h:h+1],key[h:h+1].transpose(1,2))[0] for h in range(heads)])
            dp = torch.stack([mm(incoming[h:h+1],value[h:h+1].transpose(1,2))[0] for h in range(heads)])
            parts = [[] for _ in range(4)]
            for head in range(heads):
                local_scores = scores[head].reshape(8,length,end)
                local_dp = dp[head].reshape(8,length,end)
                stats = exported.pack(local_scores,start,length,False)[3]
                delta = backend.delta(local_scores,local_dp,stats,start,length)
                packed = backend.pack(local_scores,local_dp,stats,delta,start,length,False)
                for rows,item in zip(parts,packed[:4]):rows.append(item.reshape(8*length,end))
            ph,pl,dh,dl = [torch.stack(rows) for rows in parts]
            del parts,scores,dp,stats,delta,packed,local_scores,local_dp
            selections = [('QK',query,None,key.transpose(1,2)),('DP',incoming,None,value.transpose(1,2)),
                ('PV',ph,pl,value),('DQ',dh,dl,key),('DK',dh.transpose(1,2),dl.transpose(1,2),query),
                ('DV',ph.transpose(1,2),pl.transpose(1,2),incoming)]
            for name,high,low,right in selections:
                def control():
                    return torch.stack([(mm(high[h:h+1],right[h:h+1]) if low is None else
                        native_kv.product(torch,high[h:h+1],low[h:h+1],right[h:h+1]))[0] for h in range(heads)])
                def candidate():return mm(high,right) if low is None else dual(high,low,right)
                original,actual = control(),candidate()
                equal = torch.equal(original.view(torch.int32),actual.view(torch.int32))
                row = dict(heads=heads,query_start=start,query_length=length,keys=end,operation=name,
                    all_FP32_bytes_equal=equal,differing_FP32_elements=int((original.view(torch.int32)!=actual.view(torch.int32)).sum()),
                    accuracy_chunks=[],passed=False)
                report['cases'].append(row);publish()
                del original
                if equal:
                    for head in range(heads):
                        operand = right[head].double()
                        for first_row in range(0,high.shape[1],128):
                            left = high[head,first_row:first_row+128].double()
                            expected = left@operand
                            if low is not None:expected += low[head,first_row:first_row+128].double()@operand
                            check = metrics.metric(torch,actual[head,first_row:first_row+128],expected)
                            passed = check['finite'] and check['relative_L2']<=.005 and check['max_representation_excess_over_RMS']<=.02 and check['significant_outlier_count']==0
                            row['accuracy_chunks'].append(dict(head=head,first_row=first_row,comparison=check,passed=passed))
                            if not passed:publish()
                            assert passed,'Fixed same-represented-input FP64 batch GEMM gate failed'
                            del expected,left
                        del operand
                    row['passed'] = True
                del actual
                def native_timing():
                    for h in range(heads):
                        result = mm(high[h:h+1],right[h:h+1]) if low is None else native_kv.product(
                            torch,high[h:h+1],low[h:h+1],right[h:h+1])
                        del result
                def candidate_timing():
                    result = candidate()
                    del result
                baseline = setup.timing.timed(torch,native_timing);proposed = setup.timing.timed(torch,candidate_timing)
                row.update(timing=dict(native=baseline,candidate=proposed),speedup=baseline['median_seconds']/proposed['median_seconds'])
                publish()
            del selections,query,key,value,incoming,ph,pl,dh,dl
    report.update(complete=True,passed=all(c['passed'] for c in report['cases']),
        decision='Each primitive needs exact FP32 bits and fixed full FP64 gates before integration; partial passing operators do not admit batching other contractions.')
    publish();setup.signal.alarm(0)


def run(plan,output):
    original = inspect.getsource(setup.run)
    prefix = original[:original.index('    output.mkdir(parents=True,exist_ok=False)\n')]
    assert prefix.count("    for name in ('Q','K'):\n") == 1
    assert prefix.count('    q,k = tensors\n') == 1
    prefix = prefix.replace("    for name in ('Q','K'):\n","    for name in ('Q','K','V','gO'):\n").replace(
        '    q,k = tensors\n','    q,k,v,go = tensors\n')
    changed = prefix+'    return _operations(torch,q,k,v,go,plan,output,card,props,evidence,began,metrics)\n'
    namespace = {**vars(setup),'_operations':operations}
    exec(compile(changed,__file__+':retained_setup','exec'),namespace)
    return namespace['run'](plan,output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    run(base.read(args.plan),args.output)
