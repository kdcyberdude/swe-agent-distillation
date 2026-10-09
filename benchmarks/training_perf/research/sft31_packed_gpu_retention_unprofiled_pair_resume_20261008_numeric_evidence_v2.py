"""Full retained BF16/F32 gradient/state diagnostics; no numerical pass threshold."""
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time

resource.setrlimit(resource.RLIMIT_AS, (2*2**30, 2*2**30))
signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU110s numeric evidence')))
signal.alarm(110)
import numpy as np

HERE = Path(__file__).resolve().parent
JOBS = HERE.parents[1]/'results/training_perf/gpu_queue/jobs'
SOURCE = HERE/'sft31-packed-gpu-retention-timeout-audit-resume-20261008-readout-result-v1.json'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def header(path):
    with path.open('rb') as stream:
        size = int.from_bytes(stream.read(8), 'little')
        assert 0 < size < 2**24
        result = json.loads(stream.read(size))
    result.pop('__metadata__', None)
    return 8+size, result


def tensor(path, offset, item):
    dtype = {'BF16':'<u2', 'F32':'<f4'}[item['dtype']]
    raw = np.memmap(path, dtype=dtype, mode='r', offset=offset+item['data_offsets'][0], shape=tuple(item['shape']))
    if item['dtype'] == 'BF16':
        return np.asarray(raw, dtype=np.uint32).__lshift__(16).view(np.float32).astype(np.float64)
    return np.asarray(raw, dtype=np.float64)


def metrics(aa, bb, ab, dd, maximum, changed, count):
    aa, bb, ab, dd = (float(v) for v in (aa, bb, ab, dd))
    return {'elements':count, 'changed_represented_values':changed, 'maximum_absolute_error':maximum,
            'control_l2':math.sqrt(aa), 'other_l2':math.sqrt(bb), 'difference_l2':math.sqrt(dd),
            'relative_l2_to_control':math.sqrt(dd/aa) if aa else (0. if dd == 0 else None),
            'cosine':max(-1.,min(1.,ab/math.sqrt(aa*bb))) if aa and bb else None,
            'zero_control_norm':aa == 0, 'zero_other_norm':bb == 0}


def compare(left, right, family, names):
    lo, li = header(left)
    ro, ri = header(right)
    wanted = sorted([k for k in li if (k.startswith('parameter_') if family in ('gradients','parameters')
                    else k.endswith('_'+family))], key=lambda k:int(k.split('_')[1]))
    assert len(wanted) == 220 and set(li) == set(ri)
    totals = np.zeros(4, dtype=np.float64)
    maximum = 0.
    changed = count = serial = 0
    worst_coordinates = []
    worst_rows = []
    tensors = []
    for key in wanted:
        assert li[key] == ri[key]
        a, b = tensor(left,lo,li[key]), tensor(right,ro,ri[key])
        assert np.isfinite(a).all() and np.isfinite(b).all()
        difference = b-a
        absolute = np.abs(difference)
        aa, bb, ab, dd = [float(np.sum(v, dtype=np.float64)) for v in (a*a,b*b,a*b,difference*difference)]
        mx = float(np.max(absolute)); ch = int(np.count_nonzero(difference)); n = a.size
        totals += (aa,bb,ab,dd); maximum=max(maximum,mx); changed+=ch; count+=n
        index = int(key.split('_')[1]); name = names[index]
        row = {'parameter_index':index,'parameter_name':name,'payload_key':key,'shape':li[key]['shape'],
               **metrics(aa,bb,ab,dd,mx,ch,n)}
        tensors.append(row)
        flat = absolute.ravel()
        if mx:
            selected = np.argpartition(flat, -min(10,n))[-min(10,n):]
            for coordinate in selected:
                value=float(flat[coordinate]); serial+=1
                record={'parameter_index':index,'parameter_name':name,'payload_key':key,
                        'coordinate':[int(v) for v in np.unravel_index(int(coordinate),a.shape)],
                        'control':float(a.ravel()[coordinate]),'other':float(b.ravel()[coordinate]),
                        'absolute_error':value}
                heapq.heappush(worst_coordinates,(value,serial,record))
                if len(worst_coordinates)>10:heapq.heappop(worst_coordinates)
        am = a.reshape((a.shape[0] if a.ndim else 1,-1)); bm=b.reshape(am.shape)
        dm=bm-am; maxima=np.max(np.abs(dm),axis=1)
        selected = np.argsort(maxima)[-min(10,len(maxima)):]
        for local in selected:
            value=float(maxima[local]); serial+=1
            ar,br,dr=am[local],bm[local],dm[local]
            sums=[float(np.sum(v,dtype=np.float64)) for v in (ar*ar,br*br,ar*br,dr*dr)]
            record={'parameter_index':index,'parameter_name':name,'payload_key':key,'local_row':int(local),
                    **metrics(*sums,value,int(np.count_nonzero(dr)),ar.size)}
            heapq.heappush(worst_rows,(value,serial,record))
            if len(worst_rows)>10:heapq.heappop(worst_rows)
    return {**metrics(*totals,maximum,changed,count),'all220_tensors':tensors,
            'worst10_coordinates': [v[2] for v in sorted(worst_coordinates,reverse=True)],
            'worst10_rows_by_absolute_error':[v[2] for v in sorted(worst_rows,reverse=True)],
            'all_values_finite':True, 'scope':'All220 complete local tensor payloads; every row included in global/tensor reductions. Worst10 rows ranked by absolute error; no accuracy tolerance or training qualification assigned.'}


def main():
    began=time.monotonic()
    assert sorted(os.sched_getaffinity(0)) == [47] and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
    assert sha(SOURCE)=='1b184d6569d7e5c294f2ee0d09334eef846c6718911b6c94c99558ff62b293d2'
    result=json.loads(SOURCE.read_text())
    control=Path(result['arms']['control']['job'])/'worker'
    candidate=Path(result['arms']['retain']['job'])/'worker'
    historical=JOBS/'sft31_six_varying_quality_cached_v1_r6/worker'
    records=[];sources={str(SOURCE):sha(SOURCE),str(Path(__file__)):sha(Path(__file__))}
    for rank in range(6):
        metadata=control/('rank'+str(rank)+'.training-state.json');meta=json.loads(metadata.read_text())
        sources[str(metadata)]=sha(metadata)
        cg=control/('rank'+str(rank)+'.gradients.safetensors');cs=control/('rank'+str(rank)+'.training-state.safetensors')
        rg=candidate/cg.name;rs=candidate/cs.name;hg=historical/cg.name
        for path in (cg,cs,rg,rs,hg):sources[str(path)]=sha(path)
        current={'comparison':'current_retain_vs_current_control','rank':rank,'update':1,
                 'gradients':compare(cg,rg,'gradients',meta['parameter_names'])}
        for family in ('parameters','exp_avg','exp_avg_sq','step'):
            current[family]=compare(cs,rs,family,meta['parameter_names'])
        records.append(current)
        records.append({'comparison':'historical_same_selected_recipe_gradient_vs_current_control','rank':rank,'update':1,
                        'gradients':compare(cg,hg,'gradients',meta['parameter_names']),
                        'scope':'Historical selected r6 uses the same63 pinned sources, represented first batch and initial adapter protocol. Different boot, optional pre-update heldout scoring, and no full historical23GB payload hash prevent treating this as an isolated same-process repeatability bound. Historical final update6 states are not compared against update1.'})
    repeat=JOBS/'sft31_actual_sdpa_repeatability_gpu3_v1/sdpa-repeatability-readout-v1.json'
    sources[str(repeat)]=sha(repeat)
    losses=[];norms=[]
    for rank in range(6):
        a=result['arms']['control']['ranks'][rank]['rows'];b=result['arms']['retain']['ranks'][rank]['rows']
        losses.append({'rank':rank,'warmup_loss_difference':b[0]['global_loss_contribution']-a[0]['global_loss_contribution'],
                       'update1_loss_difference':b[1]['global_loss_contribution']-a[1]['global_loss_contribution']})
        norms.append({'rank':rank,'control_warmup_norm':a[0]['adapter_grad_norm'],'control_reset_update1_norm':a[1]['adapter_grad_norm'],
                      'retain_warmup_norm':b[0]['adapter_grad_norm'],'retain_reset_update1_norm':b[1]['adapter_grad_norm'],
                      'scope':'Original identical adapter reset before warmup/update1; warmup raw gradient arrays were not exported, so this is a norm-only within-implementation diagnostic.'})
    assert not any(n in sys.modules for n in ('torch','triton','transformers','vllm'))
    output={'schema':'sft31_complete_retention_profiled_pair_numeric_diagnostics_v1','status':'FULL220_LOCAL_GRADIENT_AND_PARAMETER_ADAM_NUMERIC_DRIFT_RETAINED',
            'records':records,'loss_differences':losses,'within_arm_reset_gradient_norms':norms,'source_sha256':sources,
            'reused_actual_SDPA_repeatability':{'path':str(repeat),'sha256':sha(repeat),'scope':'Retained operation T2047 default gQ varies on common operands; T1024 default is exact. This does not prove a unique current full-model cause or establish a whole-model numerical tolerance.'},
            'decision':'Read metrics as drift diagnostics. Source-only retention keeps native arithmetic and qualified same-BF16 native gI operation; byte differences alone do not disqualify it. No sampled/full220 high-precision gradient accuracy or training-quality qualification is inferred.',
            'accuracy_tolerances_declared':False,'training_quality_qualified':False,'automatic_promotion':False,
            'resources':{'CPU':47,'threads':1,'seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                         'AS_limit_bytes':2*2**30,'numpy':np.__version__,'GPU_HTTP_Torch_calls':0}}
    destination=HERE/'sft31-packed-gpu-retention-unprofiled-pair-resume-20261008-numeric-evidence-v2.json'
    with destination.open('x') as stream:json.dump(output,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({'artifact':str(destination),'sha256':sha(destination),'resources':output['resources'],
                     'summary':[{'comparison':row['comparison'],'rank':row['rank'],**{k:row['gradients'][k] for k in ('maximum_absolute_error','relative_l2_to_control','cosine')}} for row in records],
                     'all_loss_differences_zero':all(v['warmup_loss_difference']==v['update1_loss_difference']==0 for v in losses)}))


if __name__=='__main__':main()
