"""Independently close native2D value-column operation gates and raw bytes."""
import ast
import hashlib
import json
from pathlib import Path
import runpy
import subprocess

from prepare_partition import ROOT,HERE,sha,save
from inference_31b_value_columns import kernel_tree
from gpu_queue import UUIDS


def raw_bytes(folders):
    code='''import json,hashlib,pathlib,torch
from safetensors.torch import load_file
reports={}
for folder in pathlib.Path('/evidence').iterdir():
 p=folder/'results/sampled_outputs.safetensors'
 if not p.exists():continue
 data=load_file(p);rows=[json.loads(x) for x in (p.parent/'cases.jsonl').read_text().splitlines()]
 parts=int(folder.name[0]);candidate='columns'+str(parts);result=[]
 for row in rows:
  label=row['label'];count=int(label.rsplit('q',1)[1])
  for mode in ('eager','cuda_graph'):
   a,b=[data[label+'.'+mode+'.'+name] for name in ('native',candidate)]
   assert a.shape==b.shape==(count,16384) and a.dtype==b.dtype==torch.bfloat16
   assert torch.isfinite(a).all() and torch.isfinite(b).all()
   delta=a.double()-b.double()
   result.append(dict(label=label,mode=mode,equal=bool(torch.equal(a,b)),
    differing_BF16_words=int((a.view(torch.int16)!=b.view(torch.int16)).sum()),
    max_absolute_error=float(delta.abs().max())))
 reports[folder.name]=dict(tensor_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
  cases=result,ALL_BF16_words_equal=all(x['equal'] for x in result))
print(json.dumps(reports))
'''
    command=['docker','run','--rm','--runtime=runc','--network','none','--read-only','--cpus','2','--memory','3g',
        '--tmpfs','/tmp:rw,size=64m','-e','NVIDIA_VISIBLE_DEVICES=void','-e','CUDA_VISIBLE_DEVICES=',
        '-e','OMP_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1']
    for key,folder in folders.items():command+=['-v',str(folder)+':/evidence/'+key+':ro']
    command+=['--entrypoint','/usr/bin/python3','sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399','-B','-c',code]
    result=subprocess.run(command,text=True,capture_output=True)
    receipt=dict(returncode=result.returncode,command=command,stdout=result.stdout,stderr=result.stderr)
    save(HERE/'value_columns_raw_bytes_CPU_v1.json',receipt)
    assert result.returncode==0,result.stderr[-1000:]
    return json.loads(result.stdout.splitlines()[-1])


def audit():
    jobs={};folders={}
    for parts in (2,4):
        for arch in ('sm120','sm89'):
            key=f'{parts}_{arch}'
            job=ROOT/f'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-value-columns{parts}-{arch}-20261019-v1'
            receipt=json.loads((job/'receipt.json').read_text());manifest=json.loads((job/'job.json').read_text())
            spec_path=HERE/f'value_columns{parts}_{arch}_spec_v1.json'
            assert sha(spec_path)==manifest['source_sha256'][str(spec_path)]
            for digest in manifest['source_sha256'].values():assert sha(job/'sources'/digest)==digest
            spec=json.loads(spec_path.read_text());folders[key]=Path(spec['work'])
            jobs[key]=(job,receipt,spec)
    independent=raw_bytes(folders);reports={}
    native=HERE/'native_unified_attention_exact_source_CPU_v1.py';source=native.read_text()
    original=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='kernel_unified_attention')
    labels=[f'L{length}_q{count}' for length,count in ((18,5),(32,5),(33,5),(257,5),(8193,5),*((31489,i) for i in range(1,6)))]
    retain=runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain']
    for key,(job,receipt,spec) in jobs.items():
        parts=spec['value_parts'];folder=folders[key]/'results';path=folder/'results.json'
        rows=list(map(json.loads,(folder/'cases.jsonl').read_text().splitlines())) if (folder/'cases.jsonl').exists() else []
        report=dict(receipt=receipt,observed_cases=len(rows),operation_numerical_qualified=False,
            operation_speed_qualified=False,model_quality_qualified=False,MFU_qualified=False)
        if (folder/'value_columns_route.json').exists():
            route=json.loads((folder/'value_columns_route.json').read_text());report['route']=route
            expected=hashlib.sha256(ast.unparse(kernel_tree(ast.get_source_segment(source,original),parts)).encode()).hexdigest()
            assert route['parts']==parts and len(route['routes'])==1
            assert route['routes'][0]['candidate_kernel_source_sha256']==expected
        if key in independent:
            report['independent_raw_bytes']=independent[key]
        report['observed_FP64_passed']=bool(rows) and all(e['normalized_RMS_error']<=.0078125
            and e['max_excess_over_reference_RMS']<=.0625 for r in rows for m in r['errors'].values() for e in m.values())
        if path.exists():
            result=json.loads(path.read_text());report['result_sha256']=sha(path)
            assert result['GPU_UUID']==UUIDS[spec['gpu']]
            assert result['capability']==([12,0] if spec['gpu']==0 else [8,9])
            assert result['capture_tensor_sha256']=='451f2720c36f012ec29ec4a3178945ada91d27bda572149b0d8aa4088c62fec1'
            assert result['sampled_outputs_sha256']==independent[key]['tensor_sha256']
            assert result['serving_KV_view_strides']==[131072,1024,32768,1] and result['native_BF16_KV_descale_views_supplied']
            assert [r['label'] for r in rows]==labels and rows==result['cases']
            assert report['route']['routes'][0]['selected']>0 and report['route']['routes'][0]['fallback']>0
            report['operation_numerical_qualified']=bool(receipt['exit_code']==0 and not receipt['timed_out']
                and result['passed'] and report['observed_FP64_passed'] and independent[key]['ALL_BF16_words_equal'])
            near=next(r for r in rows if r['label']=='L31489_q5')['median_GPU_ms']
            gains={mode:{state:values['native'][state]/values[f'columns{parts}'][state]
                for state in values['native']} for mode,values in near.items()}
            report.update(near32k_median_GPU_ms=near,near32k_gains=gains)
            report['operation_speed_qualified']=report['operation_numerical_qualified'] and all(g>=1.1 for m in gains.values() for g in m.values())
        else:
            report['failure_log_tail']=(job/'worker/operation.log').read_text(errors='replace')[-3500:]
            report['rejected_before_complete_operation']=True
        reports[key]=report
        retain(job,HERE.parent/f'value_columns{parts}_{"sm120" if spec["gpu"]==0 else "sm89"}_v1/queue')
        if folder.exists():retain(folder,HERE.parent/f'value_columns{parts}_{"sm120" if spec["gpu"]==0 else "sm89"}_v1/operation')
    qualified=[parts for parts in (2,4) if all(reports[f'{parts}_{arch}']['operation_speed_qualified'] for arch in ('sm120','sm89'))]
    report=dict(closed=True,architectures=reports,parts_qualified_for_bounded_model_proposal=qualified,
        full_quality_qualified=False,model_response_numerics_qualified=False,sustained_50pct_qualified=False,
        native_agent_SWE_final_goal_satisfied=False,promoted=False,auditor_sha256=sha(Path(__file__).resolve()))
    save(HERE/'value_columns_operation_closed_audit_v1.json',report)
    print(json.dumps(dict(closed=True,qualified_parts=qualified,results={k:dict(cases=v['observed_cases'],
        numerical=v['operation_numerical_qualified'],speed=v['operation_speed_qualified'],gains=v.get('near32k_gains')) for k,v in reports.items()})))


if __name__=='__main__':audit()
