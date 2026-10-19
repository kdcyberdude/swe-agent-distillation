"""Independent native-byte/FP64/paired geometry and short-speed closure."""
import json
from pathlib import Path
import runpy
import subprocess

from prepare_partition import ROOT,HERE,sha,save
from gpu_queue import UUIDS
from inference_31b_value_pairs_operation import CASES


def audit():
    jobs={};command=['docker','run','--rm','--runtime=runc','--network','none','--read-only','--cpus','2','--memory','3g',
        '--tmpfs','/tmp:rw,size=64m','-e','NVIDIA_VISIBLE_DEVICES=void','-e','CUDA_VISIBLE_DEVICES=',
        '-e','OMP_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1']
    for arch in ('sm120','sm89'):
        job=ROOT/f'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-value-pairs-{arch}-20261019-v1'
        receipt=json.loads((job/'receipt.json').read_text());manifest=json.loads((job/'job.json').read_text())
        spec_path=HERE/f'value_pairs_{arch}_spec_v1.json'
        assert sha(spec_path)==manifest['source_sha256'][str(spec_path)]
        for digest in manifest['source_sha256'].values():assert sha(job/'sources'/digest)==digest
        spec=json.loads(spec_path.read_text());folder=Path(spec['work'])/'results'
        jobs[arch]=(job,receipt,spec,folder)
        command+=['-v',str(folder)+':/evidence/'+arch+':ro']
    code='''import json,hashlib,pathlib,torch
from safetensors.torch import load_file
report={}
for folder in pathlib.Path('/evidence').iterdir():
 p=folder/'sampled_outputs.safetensors'
 if not p.exists():continue
 tensors=load_file(p);rows=[json.loads(s) for s in (folder/'cases.jsonl').read_text().splitlines()];results=[]
 for row in rows:
  for mode in ('eager','cuda_graph'):
   a,b=[tensors[row['label']+'.'+mode+'.'+n] for n in ('native','columns4')]
   assert a.shape==b.shape==(sum(row['counts']),16384) and a.dtype==b.dtype==torch.bfloat16
   assert torch.isfinite(a).all() and torch.isfinite(b).all()
   results.append(dict(label=row['label'],mode=mode,equal=bool(torch.equal(a,b)),differing_BF16_words=int((a.view(torch.int16)!=b.view(torch.int16)).sum())))
 report[folder.name]=dict(tensor_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),comparisons=results,ALL_BF16_words_equal=all(r['equal'] for r in results))
print(json.dumps(report))
'''
    command+=['--entrypoint','/usr/bin/python3','sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399','-B','-c',code]
    cpu=subprocess.run(command,text=True,capture_output=True)
    save(HERE/'value_pairs_raw_bytes_CPU_v1.json',dict(returncode=cpu.returncode,command=command,stdout=cpu.stdout,stderr=cpu.stderr))
    assert cpu.returncode==0,cpu.stderr[-1500:]
    raw=json.loads(cpu.stdout.splitlines()[-1]);reports={}
    retain=runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain']
    for arch,(job,receipt,spec,folder) in jobs.items():
        report=dict(receipt=receipt,paired_operation_numerical_qualified=False,paired_operation_speed_qualified=False)
        path=folder/'results.json'
        if path.exists():
            result=json.loads(path.read_text());rows=result['cases']
            assert [(tuple(r['lengths']),tuple(r['counts'])) for r in rows]==list(CASES)
            assert result['GPU_UUID']==UUIDS[spec['gpu']] and result['capability']==([12,0] if spec['gpu']==0 else [8,9])
            assert result['capture_tensor_sha256']=='451f2720c36f012ec29ec4a3178945ada91d27bda572149b0d8aa4088c62fec1'
            assert result['sampled_outputs_sha256']==raw[arch]['tensor_sha256'] and result['value_parts']==4
            assert all(r['selected']==(r['counts']==[5,5]) and r['output_bounds_intact'] and r['KV_strides']==[131072,1024,32768,1] for r in rows)
            FP64=all(e['normalized_RMS_error']<=.0078125 and e['max_excess_over_reference_RMS']<=.0625 for r in rows for m in r['errors'].values() for e in m.values())
            routing=result['router'];assert routing['selected']>0 and routing['kernel_fallback']>0 and routing['host_fallback']>0
            report['paired_operation_numerical_qualified']=bool(receipt['exit_code']==0 and not receipt['timed_out']
                and result['passed'] and FP64 and raw[arch]['ALL_BF16_words_equal'])
            tail=next(r for r in rows if r['lengths']==[31489,31489] and r['counts']==[5,5])
            medians=tail['median_GPU_ms']
            gains={mode:{state:values['native'][state]/values['columns4'][state] for state in values['native']}
                for mode,values in medians.items()}
            report.update(FP64_passed=FP64,independent_raw_bytes=raw[arch],router=routing,
                near32k_pair_median_GPU_ms=medians,near32k_pair_gains=gains,observed_cases=len(rows))
            report['paired_operation_speed_qualified']=report['paired_operation_numerical_qualified'] and all(g>=1.1 for m in gains.values() for g in m.values())
        else:
            report['failure_log_tail']=(job/'worker/operation.log').read_text(errors='replace')[-4000:]
            report['raw_bytes']=raw.get(arch)
        reports[arch]=report
        retain(job,HERE.parent/f'value_pairs_{arch}_v1/queue')
        if folder.exists():retain(folder,HERE.parent/f'value_pairs_{arch}_v1/operation')
    report=dict(closed=True,architectures=reports,
        qualified_for_bounded_model_proposal=all(r['paired_operation_speed_qualified'] for r in reports.values()),
        model_response_numerics_qualified=False,full_quality_qualified=False,sustained_50pct_qualified=False,
        native_agent_SWE_final_goal_satisfied=False,promoted=False,auditor_sha256=sha(Path(__file__).resolve()))
    save(HERE/'value_pairs_operation_closed_audit_v1.json',report)
    print(json.dumps(dict(closed=True,qualified=report['qualified_for_bounded_model_proposal'],
        results={a:dict(numerical=r['paired_operation_numerical_qualified'],speed=r['paired_operation_speed_qualified'],gains=r.get('near32k_pair_gains')) for a,r in reports.items()})))


if __name__=='__main__':audit()
