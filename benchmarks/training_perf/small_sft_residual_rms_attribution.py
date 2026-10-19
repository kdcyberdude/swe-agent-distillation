"""Read-only graph joins for residual RMS opportunities in the validated trace."""
import argparse
import ast
from bisect import bisect_left,bisect_right
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import sqlite3


def parse(name):
    name = name.lstrip(':')
    kind = name.split(',',1)[0]
    if kind not in ('RMS','RMSBackward','aten::add','aten::empty_like'):return None
    op = re.search(r', op_id = (\d+)',name)
    sizes = re.search(r', sizes = (\[.*?\]), input_op_ids = ',name)
    inputs = re.search(r', input_op_ids = (\[.*\])$',name)
    sequence = re.search(r', (?:stashed )?seq = (\d+)',name)
    assert op and sizes and inputs,name
    return dict(kind=kind,op=int(op[1]),sizes=ast.literal_eval(sizes[1]),
        inputs=ast.literal_eval(inputs[1]),sequence=int(sequence[1]) if sequence else None)


def outermost(records):
    result = []
    for row in sorted(records,key=lambda r:(r['cpu_start'],-r['cpu_end'])):
        if result and row['cpu_start']<result[-1]['cpu_end']:
            assert row['cpu_end']<=result[-1]['cpu_end'],'Crossing operator scopes'
            assert all(row[k]==result[-1][k] for k in ('kind','sizes','inputs')),'Different nested operation'
        else:result.append(row)
    return result


def attach_outputs(norms,allocations):
    threads = defaultdict(list)
    for row in norms:threads[row['pid'],row['tid']].append(row)
    for values in threads.values():
        values.sort(key=lambda r:r['cpu_start'])
        assert all(a['cpu_end']<=b['cpu_start'] for a,b in zip(values,values[1:]))
    starts = {key:[r['cpu_start'] for r in values] for key,values in threads.items()}
    children = defaultdict(list)
    for row in allocations:
        key = row['pid'],row['tid']
        if key not in threads:continue
        at = bisect_right(starts[key],row['cpu_start'])-1
        if at<0:continue
        norm = threads[key][at]
        if row['cpu_end']<=norm['cpu_end'] and row['sizes'][0]==norm['sizes'][0]:
            assert row['inputs'][0]==norm['inputs'][0]
            children[row['pid'],row['tid'],norm['op']].append(row)
    for row in norms:
        candidates = outermost(children[row['pid'],row['tid'],row['op']])
        assert len(candidates)==1,('Expected one original output allocation',row['op'],len(candidates))
        row['output_producer'] = candidates[0]['op']


def allocations_from_sqlite(path,records):
    scopes = {(r['cpu_start'],r['cpu_end'],r['label']):(r['pid'],r['tid'])
        for entries in records.values() for r in entries if r['kind'] in ('RMS','RMSBackward')}
    assert len(scopes)==sum(r['kind'] in ('RMS','RMSBackward') for entries in records.values() for r in entries)
    connection = sqlite3.connect('file:'+str(path.resolve())+'?mode=ro&immutable=1',uri=True)
    connection.execute('PRAGMA query_only=ON')
    query = '''SELECT e.start,e.end,e.globalTid,COALESCE(e.text,s.value)
        FROM NVTX_EVENTS e LEFT JOIN StringIds s ON e.textId=s.id
        WHERE e.end IS NOT NULL AND (COALESCE(e.text,s.value) LIKE 'RMS,%'
        OR COALESCE(e.text,s.value) LIKE 'RMSBackward,%'
        OR COALESCE(e.text,s.value) LIKE 'aten::empty_like,%')'''
    tids,allocations = {},[]
    try:
        for start,end,global_tid,name in connection.execute(query):
            parsed = parse(name)
            if parsed['kind']!='aten::empty_like':
                key = start,end,name.lstrip(':')
                if key not in scopes:continue
                assert global_tid not in tids or tids[global_tid]==scopes[key]
                tids[global_tid] = scopes[key]
            elif parsed['sizes'][0] and parsed['sizes'][0][-1]==1536:
                allocations.append(dict(parsed,cpu_start=start,cpu_end=end,global_tid=global_tid))
    finally:connection.close()
    result = []
    for row in allocations:
        if row['global_tid'] in tids:
            pid,tid = tids[row['global_tid']]
            result.append(dict(row,pid=pid,tid=tid))
    return result


def classify(records):
    """Exact producer edges; repeated rematerializations share a weight identity."""
    norms = {r['output_producer']:r for r in records if r['kind']=='RMS' and r['sizes'][0][-1]==1536}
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


def original_forward(candidates,backward):
    # Sequence IDs recur on the autograd replay thread. Original forwards in
    # this worker run on the rank's main thread and must precede the backward.
    values = [r for r in candidates if r['tid']==r['pid']==backward['pid']
        and r['cpu_end']<=backward['cpu_start']]
    assert len(values)==1,('Missing or ambiguous original main-thread forward',backward)
    return values[0]


def summarize(stats,summary):
    paths = [stats/('report_'+n+'.csv') for n in ('nvtx_gpu_proj_trace','cuda_kern_exec_trace_nvtx-name')]
    sqlite = stats.parent/'operator-shapes-nsys-v1/trace.sqlite'
    expected = json.loads((stats.parent/'operator_shapes_nsys_inputs_v1.json').read_text())['files'][str(sqlite)]
    assert hashlib.sha256(sqlite.read_bytes()).hexdigest()==expected
    paths.append(sqlite)
    hashes = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    records = defaultdict(list)
    with paths[0].open() as handle:
        for row in csv.DictReader(handle):
            parsed = parse(row['Name'])
            if parsed is not None:
                pid,tid = int(row['PID']),int(row['TID'])
                start = int(row['Orig Start (ns)'])
                records[pid].append(dict(parsed,pid=pid,tid=tid,label=row['Name'].lstrip(':'),
                    cpu_start=start,cpu_end=start+int(row['Orig Duration (ns)'])))
    allocations = allocations_from_sqlite(sqlite,records)
    norms = [r for entries in records.values() for r in entries if r['kind']=='RMS' and r['sizes'][0][-1]==1536]
    attach_outputs(norms,allocations)
    # One logical ATen add has nested dispatcher ranges naming the same launch.
    for pid,entries in records.items():
        adds = defaultdict(list)
        for r in entries:
            if r['kind']=='aten::add':adds[r['tid']].append(r)
        records[pid] = [r for r in entries if r['kind']!='aten::add']+[r for values in adds.values() for r in outermost(values)]
    launches = defaultdict(list);devices = {};seen = set()
    with paths[1].open() as handle:
        for row in csv.DictReader(handle):
            pid,device = int(row['PID']),int(row['DevId'])
            assert pid not in devices or devices[pid]==device
            devices[pid] = device
            key = device,int(row['Kernel Start (ns)']),int(row['Kernel Dur (ns)']),row['Kernel Name']
            assert key not in seen;seen.add(key)
            start = int(row['API Start (ns)'])
            launches[pid,int(row['TID'])].append(dict(start=key[1],duration=key[2],
                kernel=row['Kernel Name'].rpartition('/')[2],api_start=start,api_end=start+int(row['API Dur (ns)']),
                original_vendor_name=row['Kernel Name']))
    for values in launches.values():values.sort(key=lambda r:r['api_start'])
    starts = {key:[r['api_start'] for r in values] for key,values in launches.items()}
    def enclosed(frame):
        key = frame['pid'],frame['tid'];values = launches[key]
        selected = values[bisect_left(starts[key],frame['cpu_start']):bisect_left(starts[key],frame['cpu_end'])]
        assert all(r['api_end']<=frame['cpu_end'] for r in selected)
        return selected
    rows = []
    for pid,entries in records.items():
        device = devices[pid];window = summary['rows'][device]['window_ns']
        assert summary['rows'][device]['device']==device
        pairs,post_weights,pre_weights = classify(entries)
        assert len(post_weights)==105 and len(pre_weights)==70,(device,len(post_weights),len(pre_weights))
        by_op = {r['op']:r for r in entries};assert len(by_op)==len(entries)
        forward = defaultdict(list)
        for r in entries:
            if r['kind']=='RMS' and r['sequence'] is not None:
                forward[r['sequence']].append(r)
        measured_pairs,measured_backward = [],[]
        def inside(kernel):return window[0]<=kernel['start'] and kernel['start']+kernel['duration']<=window[1]
        for pair in pairs:
            norm,add = enclosed(by_op[pair['norm_op']]),enclosed(by_op[pair['add_op']])
            assert len(norm)==len(add)==1,('Expected exact single-launch pair',device,pair)
            assert norm[0]['kernel']=='forward' and norm[0]['start']+norm[0]['duration']<=add[0]['start']
            if inside(norm[0]) and inside(add[0]):measured_pairs.append(dict(pair,normalization=norm[0],addition=add[0]))
        for r in entries:
            if r['kind']!='RMSBackward' or r['sizes'][0][-1]!=1536:continue
            original = original_forward(forward[r['sequence']],r)
            if tuple(original['inputs'][1]) not in pre_weights:continue
            kernels = enclosed(r)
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
        scope='Current measured MLP-centered windows only. Immutable raw SQLite supplies zero-GPU-op output allocations: require one outer empty_like with exact source/shape/PID/TID/CPU containment per D1536 RMS. Nested dispatcher add/allocation ranges collapse only with identical arguments; exact allocation-producer->Add edge and original 105 post/70 pre frozen-weight identities required per rank. Physical kernels join by exact PID/TID/API containment, one launch per operation, unique vendor identity, forward-before-add order and full GPU-window containment. Backward joins unique original forward sequence/pre-weight role. Recorded opportunities/activity only, not recoverable critical-path time. Outside-window calls, alias fanout, third-branch accumulation, actual fused operands, model performance/quality/MFU require separate checks.')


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
