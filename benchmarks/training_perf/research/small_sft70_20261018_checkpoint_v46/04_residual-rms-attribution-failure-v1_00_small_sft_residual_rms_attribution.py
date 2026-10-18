"""Read-only graph joins for residual RMS opportunities in the validated trace."""
import argparse
import ast
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re


def parse(name):
    name = name.lstrip(':')
    kind = name.split(',',1)[0]
    if kind not in ('RMS','RMSBackward','aten::add'):return None
    op = re.search(r', op_id = (\d+)',name)
    sizes = re.search(r', sizes = (\[.*?\]), input_op_ids = ',name)
    inputs = re.search(r', input_op_ids = (\[.*\])$',name)
    sequence = re.search(r', (?:stashed )?seq = (\d+)',name)
    assert op and sizes and inputs,name
    return dict(kind=kind,op=int(op[1]),sizes=ast.literal_eval(sizes[1]),
        inputs=ast.literal_eval(inputs[1]),sequence=int(sequence[1]) if sequence else None)


def classify(records):
    """Exact producer edges; repeated rematerializations share a weight identity."""
    norms = {r['op']:r for r in records if r['kind']=='RMS' and r['sizes'][0][-1]==1536}
    assert len(norms)==sum(r['kind']=='RMS' and r['sizes'][0][-1]==1536 for r in records)
    by_input = defaultdict(list)
    for r in norms.values():
        assert len(r['inputs'])==3 and len(r['sizes'])==3
        assert r['sizes'][1]==[1536]
        by_input[tuple(r['inputs'][0])].append(r)
    pairs,post_weights,pre_weights = [],set(),set()
    for add in records:
        if add['kind']!='aten::add' or len(add['sizes'])!=3:continue
        if not add['sizes'][0] or add['sizes'][0][-1]!=1536:continue
        assert len(add['inputs'])==3 and add['sizes'][0]==add['sizes'][1] and add['sizes'][2]==[]
        matching = [(i,norms[v[0]]) for i,v in enumerate(add['inputs'][:2]) if v[0] in norms and v[1]==0]
        if not matching:continue
        assert len(matching)==1,'Ambiguous two-normalization residual sum'
        at,norm = matching[0]
        assert norm['sizes'][0]==add['sizes'][at]
        skip = tuple(add['inputs'][1-at])
        # A pre-norm has the exact residual producer as input; graph replay may
        # repeat that norm, so classify by its original frozen weight identity.
        pre = {tuple(r['inputs'][1]) for r in by_input[skip]}
        assert len(pre)<=1,('Ambiguous pre-normalization weight',skip,pre)
        weight = tuple(norm['inputs'][1]);post_weights.add(weight);pre_weights.update(pre)
        pairs.append(dict(norm_op=norm['op'],add_op=add['op'],post_weight=weight,
            pre_weight=next(iter(pre)) if pre else None))
    assert post_weights.isdisjoint(pre_weights),'Weight serves both pre and post roles'
    return pairs,post_weights,pre_weights


def summarize(stats,summary):
    paths = [stats/('report_'+n+'.csv') for n in ('nvtx_gpu_proj_trace','cuda_kern_exec_trace_nvtx-name')]
    hashes = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    records = defaultdict(list)
    with paths[0].open() as handle:
        for row in csv.DictReader(handle):
            parsed = parse(row['Name'])
            if parsed is not None:records[int(row['PID'])].append(parsed)
    launches = defaultdict(lambda:defaultdict(list));devices = {}
    with paths[1].open() as handle:
        for row in csv.DictReader(handle):
            pid,device = int(row['PID']),int(row['DevId'])
            assert pid not in devices or devices[pid]==device
            devices[pid] = device
            prefix,separator,kernel = row['Kernel Name'].rpartition('/')
            if not separator:continue
            parsed = parse(prefix)
            if parsed is not None:
                launches[pid][parsed['op']].append(dict(start=int(row['Kernel Start (ns)']),
                    duration=int(row['Kernel Dur (ns)']),kernel=kernel))
    rows = []
    for pid,entries in records.items():
        device = devices[pid];window = summary['rows'][device]['window_ns']
        assert summary['rows'][device]['device']==device
        pairs,post_weights,pre_weights = classify(entries)
        assert len(post_weights)==105 and len(pre_weights)==70,(device,len(post_weights),len(pre_weights))
        forward = {}
        for r in entries:
            if r['kind']=='RMS' and r['sequence'] is not None:
                assert r['sequence'] not in forward,('Duplicate forward sequence',pid,r['sequence'])
                forward[r['sequence']] = r
        measured_pairs,measured_backward = [],[]
        def inside(kernel):return window[0]<=kernel['start'] and kernel['start']+kernel['duration']<=window[1]
        for pair in pairs:
            norm,add = launches[pid][pair['norm_op']],launches[pid][pair['add_op']]
            assert len(norm)==len(add)==1,('Expected exact single-launch pair',device,pair)
            assert norm[0]['kernel']=='forward' and norm[0]['start']+norm[0]['duration']<=add[0]['start']
            if inside(norm[0]) and inside(add[0]):measured_pairs.append(dict(pair,normalization=norm[0],addition=add[0]))
        for r in entries:
            if r['kind']!='RMSBackward':continue
            assert r['sequence'] in forward,('Missing actual forward sequence',device,r)
            original = forward[r['sequence']]
            if tuple(original['inputs'][1]) not in pre_weights:continue
            kernels = launches[pid][r['op']]
            assert len(kernels)==1 and kernels[0]['kernel']=='backward'
            if inside(kernels[0]):measured_backward.append(dict(op=r['op'],forward_op=original['op'],
                weight=original['inputs'][1],kernel=kernels[0]))
        assert measured_pairs and measured_backward
        rows.append(dict(device=device,pid=pid,window_ns=window,post_weight_identities=len(post_weights),
            pre_weight_identities=len(pre_weights),all_recorded_post_pairs=len(pairs),
            measured_post_pairs=len(measured_pairs),measured_pre_backward_calls=len(measured_backward),
            measured_post_norm_summed_ms=sum(p['normalization']['duration'] for p in measured_pairs)/1e6,
            measured_post_add_summed_ms=sum(p['addition']['duration'] for p in measured_pairs)/1e6,
            measured_pre_backward_summed_ms=sum(p['kernel']['duration'] for p in measured_backward)/1e6,
            post_pairs=measured_pairs,pre_backward=measured_backward))
    assert {r['device'] for r in rows}==set(range(6))
    assert hashes=={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    return dict(passed=True,rows=sorted(rows,key=lambda r:r['device']),evidence_sha256=hashes,
        scope='Current measured MLP-centered windows only; pairs require exact tensor producer edges, original 105 post/70 pre frozen-weight identities per rank, one original physical launch per operation, forward-before-add order and full window containment. Backward joins original forward sequence and pre-weight role. This establishes recorded fusion opportunities and kernel activity only, not recoverable critical-path time. Zero-GPU-op graph edges, outside-window calls, alias fanout, third-branch accumulation, actual fused operands, model performance/quality/MFU still require separate checks.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stats',type=Path,required=True)
    parser.add_argument('--summary',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    closed = json.loads((root/'benchmarks/results/training_perf/small_sft70_20261016/operator_shapes_costs_closed_v1.json').read_text())
    assert closed['passed'] and hashlib.sha256(args.summary.read_bytes()).hexdigest()==closed['summary_sha256']
    summary = json.loads(args.summary.read_text())
    assert summary['passed'] and len(summary['rows'])==6
    for p,digest in summary['evidence_sha256'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==digest
    result = summarize(args.stats,summary)
    with args.output.open('x') as stream:stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=True,rows=[{k:v for k,v in r.items() if k not in ('post_pairs','pre_backward')} for r in result['rows']])))
