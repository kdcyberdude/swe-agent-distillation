"""Post-hoc error diagnosis; does not replace the failed byte-identity gate."""
import json
from pathlib import Path
import subprocess

from prepare_partition import ROOT,HERE,sha,save


def evaluate():
    import torch
    from safetensors.torch import load_file
    from inference_adk_qat_numeric import error_metrics
    spec=json.loads((HERE/'Marlin_grid_probe_spec_v1.json').read_text())
    old=json.loads((HERE/'projection_batch_gpu5_spec_v1.json').read_text());work=Path(spec['work'])
    assert old['inputs_sha256']['layer15.pt']==spec['input_sha256'] and old['weights']==spec['weights']
    assert old['model_config_sha256']==spec['model_config_sha256'] and sha(Path(old['inputs'])/'layer15.pt')==spec['input_sha256']
    folder=Path(old['work'])/'results';manifest=json.loads((folder/'result.json').read_text())
    assert manifest['completed'] and sha(folder/'samples.safetensors')==manifest['samples_sha256']
    reference=load_file(folder/'samples.safetensors',device='cpu')['15.FP64'].expand(1024,-1)
    control=load_file(work/'results/host_abi_M1024.safetensors',device='cpu')['native']
    candidate=load_file(work/'results/case15.safetensors',device='cpu')['output']
    assert reference.dtype==torch.float64 and control.dtype==candidate.dtype==torch.bfloat16
    native_error=(control.double()-reference).abs();candidate_error=(candidate.double()-reference).abs()
    changed=control!=candidate;worse=candidate_error>native_error;better=candidate_error<native_error
    outliers=[]
    for _,index in zip(*((candidate.double()-control.double()).abs().flatten().topk(16)),strict=True):
        row,column=divmod(int(index),5376)
        outliers.append(dict(row=row,column=column,FP64=float(reference[row,column]),native=float(control[row,column]),
            candidate=float(candidate[row,column]),native_absolute_error=float(native_error[row,column]),
            candidate_absolute_error=float(candidate_error[row,column])))
    return dict(posthoc_diagnostic_only=True,original_strict_gate_failed=True,arithmetic_qualified=False,
        model_quality_qualified=False,whole_model_performance_qualified=False,
        native_FP64_error=error_metrics(reference,control),candidate_FP64_error=error_metrics(reference,candidate),
        changed_values=int(changed.sum()),changed_values_closer_to_FP64=int((changed&better).sum()),
        changed_values_farther_from_FP64=int((changed&worse).sum()),changed_values_equal_error=int((changed&~better&~worse).sum()),
        largest_native_candidate_differences=outliers,
        reference_scope='Retained independently scalar-fsum-checked FP64 projection from same represented BF16 M1 input and original INT4/group32/BF16-scale weights, repeated identically for each row. Not actual SWE activations; no tolerance selected from this observation.',
        source_sha256={str(p):sha(p) for p in (folder/'samples.safetensors',work/'results/host_abi_M1024.safetensors',work/'results/case15.safetensors')})


def main():
    source=Path(__file__).resolve();archive=HERE/'audit_sources'/(sha(source)+'.py')
    if archive.exists():assert archive.read_bytes()==source.read_bytes()
    else:archive.write_bytes(source.read_bytes())
    plan=HERE/'Marlin_grid_FP64_diagnostic_plan_v1.json'
    save(plan,dict(posthoc_only=True,failed_gate_preserved=True,CPU_only=True,GPU_devices=0,
        maximum_seconds=60,maximum_host_GiB=2,read_only_original_evidence=True,
        purpose='Compare both first-attempt outputs to retained FP64, report whole distributions and outliers. No new tolerance, arithmetic/model quality admission, retry or promotion.'))
    code='import json,traceback;from analyze_Marlin_grid_FP64 import evaluate;print(json.dumps(evaluate()))'
    base='/alex/gemma_swe_artifacts/31b_mfu50_20261018'
    command=['docker','run','--rm','--network','none','--read-only','--cpus','1','--memory','2g','--tmpfs','/tmp:rw,size=128m',
        '-e','NVIDIA_VISIBLE_DEVICES=void','-e','CUDA_VISIBLE_DEVICES=','-e','OMP_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1',
        '-e','PYTHONPATH='+str(HERE)+':'+str(ROOT/'benchmarks/training_perf'),
        '--mount','type=bind,src='+str(ROOT)+',dst='+str(ROOT)+',readonly',
        '--mount','type=bind,src='+base+',dst='+base+',readonly',
        '--entrypoint','/usr/bin/python3','sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399','-B','-c',code]
    result=subprocess.run(command,capture_output=True,text=True,timeout=60)
    save(HERE/'Marlin_grid_FP64_readonly_CPU_v1.json',dict(returncode=result.returncode,command=command,
        stdout=result.stdout,stderr=result.stderr,source_sha256=sha(source),original_evidence_unchanged=True))
    assert result.returncode==0,result.stderr;report=json.loads(result.stdout.strip().splitlines()[-1])
    save(HERE/'Marlin_grid_FP64_diagnostic_v1.json',report)
    print(json.dumps({k:report[k] for k in ('changed_values','changed_values_closer_to_FP64','changed_values_farther_from_FP64','native_FP64_error','candidate_FP64_error')}))


if __name__=='__main__':main()
