"""Independent scalar-FP64 closure and preservation of terminal operation evidence."""
import hashlib,json,math,os,shutil
from pathlib import Path
import torch
ROOT=Path('/home/kd/Desktop/proj/gemma_swe')
ART=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
REC=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016'
LABEL='adk-e2b-attention-warp-20261017-v63'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def reference(case):
    q,k,v=(case[name].double().tolist() for name in ('query','keys','values'))
    result=[]
    for head in q:
        scores=[math.fsum(a*b for a,b in zip(head,row))*case['native_contract']['scale'] for row in k]
        maximum=max(scores);weights=[math.exp(x-maximum) for x in scores];denom=math.fsum(weights)
        result.append([math.fsum(w*row[j] for w,row in zip(weights,v))/denom for j in range(len(head))])
    return torch.tensor(result,dtype=torch.float64)

def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES','')=='' and not torch.cuda.is_initialized()
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL
    receipt=load(job/'receipt.json');assert receipt['finished_utc'] and type(receipt['exit_code'])is int
    specpath=ART/'e2b_attention_warp_candidate_v63/spec.json'
    assert sha(specpath)=='b03b36485cd2dd37c88ebd9e539965fe397e7eb02741653496e8dcd17f0df342'
    spec=load(specpath);assert all(sha(p)==s for p,s in spec['source_sha256'].items())
    run=Path(spec['output']);reports={};complete=run/'screen/completion.json'
    report=dict(passed=False,terminal_exit_code=receipt['exit_code'],timed_out=receipt['timed_out'],wall_seconds=receipt['wall_seconds'],
        independent_reference='Python math.fsum dot products and stable softmax/value sum on represented BF16 inputs',
        full_model=False,full_quality=False,speed_qualified=False,final600s_pair=False)
    if complete.exists():
        claimed=load(complete);cases=torch.load(spec['payload'],map_location='cpu',weights_only=True)
        outputs=torch.load(run/'screen/actual_outputs.pt',map_location='cpu',weights_only=True)
        flags=(run/'screen/build/build.ninja').read_text();assert '-use_fast_math' not in flags and 'sm_120' in flags
        for layer,case in cases.items():
            expected=reference(case);metrics={}
            for name,value in outputs[layer].items():
                assert value.dtype==torch.bfloat16 and value.shape==expected.shape
                error=value.double()-expected;rms=expected.square().mean().sqrt()
                relative=(error.norm()/expected.norm()).item();maximum=(error.abs().max()/rms).item()
                finite=bool(torch.isfinite(value).all() and torch.isfinite(expected).all())
                c=claimed['cases'][layer]['FP64'][name]
                assert math.isclose(relative,c['relative_l2'],abs_tol=1e-12,rel_tol=1e-9)
                assert math.isclose(maximum,c['max_error_over_reference_rms'],abs_tol=1e-12,rel_tol=1e-9)
                metrics[name]=dict(passed=finite and relative<=.01 and maximum<=.1,finite=finite,relative_l2=relative,max_error_over_reference_rms=maximum)
            exact_control=torch.equal(outputs[layer]['control'].view(torch.int16),case['control_output'].view(torch.int16))
            exact_candidate=torch.equal(outputs[layer]['candidate'].view(torch.int16),outputs[layer]['control'].view(torch.int16))
            reports[layer]=dict(passed=exact_control and exact_candidate and all(m['passed'] for m in metrics.values()),
                exact_original_capture=exact_control,candidate_exact_control=exact_candidate,FP64=metrics,
                short_event_screen=claimed['cases'][layer].get('short_event_screen'),
                short_control_over_candidate=claimed['cases'][layer].get('control_over_candidate'))
        report.update(cases=reports,precise_SM120_compile_flags=True,passed=receipt['exit_code']==0 and not receipt['timed_out'] and claimed['passed'] and len(reports)==3 and all(r['passed'] for r in reports.values()))
    if (run/'failure.json').exists():report['failure']=load(run/'failure.json')
    out=REC/'e2b_attention_warp_v63';out.mkdir(exist_ok=False);files=[];external=[]
    copies=[(job/name,'queue/'+name) for name in ('job.json','launch.json','receipt.json','log.txt')]
    for directory,names,names_files in os.walk(run):
        names[:]=[n for n in names if n not in ('cache','__pycache__')]
        for name in names_files:
            p=Path(directory)/name
            if p.suffix in ('.pt','.so','.o'):external.append(dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size))
            elif p.suffix in ('.json','.jsonl','.cpp','.cu','.ninja','.d','.txt'):copies.append((p,str(p.relative_to(run))))
    for source,name in copies:
        target=out/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
        assert sha(source)==sha(target);files.append(dict(source_path=str(source),stored_path=name,sha256=sha(target),bytes=target.stat().st_size))
    report.update(auditor_sha256=sha(__file__),retained_files=len(files),external_payloads=len(external))
    (out/'retention.json').write_text(json.dumps(dict(files=files,external_payloads=external),indent=2)+'\n')
    (out/'closed_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    assert not torch.cuda.is_initialized()
    print(json.dumps(dict(passed=report['passed'],retained_files=len(files),external_payloads=len(external),short_ratios={k:r['short_control_over_candidate'] for k,r in reports.items()},full_model=False,speed_qualified=False)))

if __name__=='__main__':main()
