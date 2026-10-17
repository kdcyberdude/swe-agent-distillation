"""Exact intermediate row-subtiling: score/dP working set versus launch cost."""
import argparse
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_half_score_delta_probe as parent
    from . import large_sft_subtile_score_delta as candidate
except ImportError:
    import large_sft_half_score_delta_probe as parent
    import large_sft_subtile_score_delta as candidate

base = parent.base


def operations(torch,q,k,v,go,plan,output,card,props,evidence,began,metrics):
    output.mkdir(parents=True,exist_ok=False)
    native = candidate.parent.bind(torch,plan['control_build_directory'])
    backend = candidate.bind(torch,plan['build_directory'])
    exporter = parent.statistics.bind(torch,plan['upstream'],plan['license'],plan['stats_build_directory'])
    report = dict(schema='large_sft_subtile_score_delta_operation_v1',physical_gpu=card,
        runtime_uuid=str(props.uuid),source_sha256=plan['source_sha256'],evidence_sha256=evidence,
        candidates={str(t):dict(cases=[],stopped=False) for t in (16,32,64,128)},complete=False,
        binary_path=backend.__file__,binary_sha256=base.sha(backend.__file__),
        accuracy='All new QK/dP FP32 bits and seven full delta/PH/PL/DH/DL/P/DS buffers must equal unchanged qualified native primitives; all final native gradient GEMM shapes/order unchanged. Reuses pinned native FP64 evidence only for byte-identical operators.',
        MFU_qualified=False,training_quality_qualified=False)
    def publish():
        report.update(seconds=parent.setup.time.monotonic()-began,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated())
        base.write(output/'result.json',report)
    def mm(a,b):return torch.bmm(a,b,out_dtype=torch.float32)
    def equal(a,b):return torch.equal(a.view(torch.int32 if a.dtype==torch.float32 else torch.int16),
        b.view(torch.int32 if b.dtype==torch.float32 else torch.int16))
    for head in range(4):
        for end in (16384,32212):
            start = (end-1)//256*256;length = end-start
            query = q[0,head*8:head*8+8,start:end].reshape(1,8*length,512)
            key,value = k[:,head,:end],v[:,head,:end]
            scores = mm(query,key.transpose(1,2)).reshape(8,length,end)
            stats = exporter.pack(scores,start,length,False)[3]
            del scores
            for kind in ('dense','actual','zero'):
                if kind == 'actual':incoming = go[0,start:end,head*8:head*8+8].transpose(0,1).reshape(1,8*length,512)
                else:
                    generator = torch.Generator(device='cpu').manual_seed(47+head+end)
                    incoming = torch.randn((1,8*length,512),generator=generator,dtype=torch.bfloat16).cuda()
                    if kind == 'zero':incoming.zero_()
                def products(outputs):
                    _,ph,pl,dh,dl,_,_ = outputs
                    ph,pl,dh,dl = [a.reshape(1,8*length,end) for a in (ph,pl,dh,dl)]
                    return (mm(dh,key)+mm(dl,key),
                        parent.native_kv.product(torch,dh.transpose(1,2),dl.transpose(1,2),query),
                        parent.native_kv.product(torch,ph.transpose(1,2),pl.transpose(1,2),incoming))
                def control(debug=False):
                    scores = mm(query,key.transpose(1,2)).reshape(8,length,end)
                    dp = mm(incoming,value.transpose(1,2)).reshape_as(scores)
                    outputs = native.fused(scores,dp,stats,start,length,debug)
                    return outputs,products(outputs)
                def proposed(tile,debug=False,verify=False):
                    shape = (8,length,end)
                    outputs = [torch.empty((8,length,1),device=q.device,dtype=torch.float32)]
                    outputs += [torch.empty(shape,device=q.device,dtype=torch.bfloat16) for _ in range(4)]
                    outputs += [torch.empty(shape if debug else (0,),device=q.device,dtype=torch.float32) for _ in range(2)]
                    for offset in range(0,length,tile):
                        count = min(tile,length-offset)
                        selected = query.reshape(8,length,512)[:,offset:offset+count].reshape(1,8*count,512)
                        incoming_part = incoming.reshape(8,length,512)[:,offset:offset+count].reshape(1,8*count,512)
                        scores = mm(selected,key.transpose(1,2)).reshape(8,count,end)
                        dp = mm(incoming_part,value.transpose(1,2)).reshape_as(scores)
                        if verify:
                            assert equal(scores,score_reference[:,offset:offset+count]),'QK FP32 bits differ'
                            assert equal(dp,dp_reference[:,offset:offset+count]),'dP FP32 bits differ'
                        backend.into(scores,dp,stats,*outputs,start,length,offset,count)
                    return outputs,products(outputs)
                for tile in (16,32,64,128):
                    section = report['candidates'][str(tile)]
                    if section['stopped']:continue
                    score_reference = mm(query,key.transpose(1,2)).reshape(8,length,end)
                    dp_reference = mm(incoming,value.transpose(1,2)).reshape_as(score_reference)
                    expected,expected_products = control(True)
                    row = dict(head=head,classes=end,query_length=length,incoming=kind,passed=False)
                    section['cases'].append(row);publish()
                    try:actual,actual_products = proposed(tile,True,True)
                    except AssertionError as error:
                        row.update(error=str(error));section.update(stopped=True,reason='native intermediate bytes differ')
                        del expected,expected_products,score_reference,dp_reference
                        publish();continue
                    row['native_all_seven_buffers'] = [equal(a,b) for a,b in zip(actual,expected)]
                    row['native_all_final_DQ_DK_DV'] = [equal(a,b) for a,b in zip(actual_products,expected_products)]
                    passed = all(row['native_all_seven_buffers']+row['native_all_final_DQ_DK_DV'])
                    del actual,expected,actual_products,expected_products,score_reference,dp_reference
                    row['passed'] = passed
                    if not passed:
                        section.update(stopped=True,reason='native PDS or final gradient bytes differ');publish();continue
                    baseline = parent.setup.timing.timed(torch,control)
                    proposed_time = parent.setup.timing.timed(torch,lambda:proposed(tile))
                    row.update(timing=dict(native=baseline,candidate=proposed_time),
                        speedup=baseline['median_seconds']/proposed_time['median_seconds'])
                    if kind == 'dense' and row['speedup'] < 1.02:
                        section.update(stopped=True,reason='under2percent first dense whole-pipeline gain; stop before more expensive screens')
                    publish()
                del incoming
                if all(s['stopped'] for s in report['candidates'].values()):break
            del query,key,value,stats
            if all(s['stopped'] for s in report['candidates'].values()):break
        if all(s['stopped'] for s in report['candidates'].values()):break
    report.update(complete=True,admitted=any(not s['stopped'] and len(s['cases'])==24
        and all(c['passed'] for c in s['cases']) for s in report['candidates'].values()))
    publish();parent.setup.signal.alarm(0)


run = FunctionType(parent.run.__code__,{**vars(parent),'operations':operations},'run')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    run(base.read(args.plan),args.output)
