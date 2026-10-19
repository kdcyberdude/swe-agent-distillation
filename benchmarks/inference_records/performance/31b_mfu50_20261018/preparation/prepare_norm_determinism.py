"""Freeze a forward numerical screen before changing full-model compiler policy."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from prepare_partition import ROOT,HERE,PERF,sha,save
from gpu_queue import UUIDS,validate
import inference_31b_norm_determinism as controller


def prepare(admit):
    old=json.loads((HERE/'projection_batch_gpu5_spec_v1.json').read_text());native=HERE/'native_IR_layernorm_v1.py'
    assert sha(native)==json.loads((HERE/'norm_synthetic_installed_CPU_v1.json').read_text())['result']['native_IR_sha256']
    bound=HERE/'normalization_numeric_contract_v1.json';save(bound,dict(prospective=True,inference_forward_only=True,widths=list(controller.WIDTHS),batches=list(controller.BATCHES),weighted_and_unweighted=True,
        inputs='Retained native down-projection output BF16 values: leading256/512 or all5376 values, repeated across rows; plus deterministic Gaussian stress rows with power-of-two scales. These are derived operation fixtures, not raw QKV/RMS captures, independent requests or useful32K context.',
        reference='FP64 normalization of the exact represented BF16 inputs and actual checkpoint BF16 norm weights, independently checked at three columns by CPU math.fsum per case.',
        gate='All finite; zero violations of a prospective interval propagated from positive FP32 summation and mean/eps, reciprocal-square-root/multiply errors, native weighted intermediate BF16 rounding and final BF16 storage. Bounds include a compiler-fused FP32 path as well; ideal FP64 error is reported separately. Input nonzero magnitude must lie within2^-32..2^32 so BF16 squares are exact normal FP32 products.',
        relative_FP32_bound='u=2^-24, gamma=(H+3)*u/(1-(H+3)*u), delta=(1+8u)*(1+u)/sqrt(1-gamma)-1. Eight units conservatively cover reciprocal-square-root error. Each normalized FP64 value z first lies in z±delta*abs(z); propagate monotonic BF16 rounding and weight multiplication with one FP32 multiply rounding.',
        relative_bounds={str(n):controller.reduction_relative_bound(n) for n in controller.WIDTHS},
        stable_gate='Every stable case passes the numerical/fixed-geometry repeat gate, both fresh stable processes have identical complete output hashes, and first rows are identical at M1/512/2048. Default-mode non-invariance is diagnostic. No model quality or MFU claim.',
        historical_projection_gates='The separate old0.01/0.1 projection failures remain unchanged. This is a different normalization primitive and an explicitly derived forward bound, not a relabeling of those results.'))
    prepared=Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/norm_determinism_prepared_v1');prepared.mkdir(exist_ok=True);bundle=prepared/'bundle';bundle.mkdir(exist_ok=True)
    for path in (PERF/'inference_31b_norm_determinism.py',PERF/'inference_adk_qat_attention_probe.py'):
        target=bundle/path.name
        if target.exists():assert sha(target)==sha(path)
        else:shutil.copyfile(path,target)
    image='gemma-swe-adk-perf:0.30.0-split-v1';image_id=subprocess.check_output(['docker','image','inspect','-f','{{.Id}}',image],text=True).strip();assert image_id=='sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'
    # Actual image, native IR source, represented weights and input-range check;
    # no GPU device, torch.compile invocation or serving/model startup.
    cpu=HERE/'norm_determinism_installed_CPU_v1.json'
    if not cpu.exists():
        code=('import hashlib,importlib.util,json,pathlib,torch; from safetensors import safe_open; '
            'from inference_31b_norm_determinism import native_function,reference_and_interval,numerical_report,WEIGHTS; '
            'p=pathlib.Path(importlib.util.find_spec("vllm").origin).parent/"ir/ops/layernorm.py"; '
            'fn=native_function(p.read_text()); x=torch.load("/inputs/layer15.pt",map_location="cpu",weights_only=True)["native"]; '
            'rows=[]; f=safe_open("/model/model.safetensors",framework="pt",device="cpu"); '
            '\nfor width in (256,512,5376):\n'
            ' w=f.get_tensor(WEIGHTS[width]); assert w.dtype==torch.bfloat16 and w.shape==(width,); '
            'g=torch.Generator().manual_seed(42+width); stress=(torch.randn(2048,width,generator=g)*torch.pow(2.,torch.randint(-6,7,(2048,1),generator=g))).to(torch.bfloat16); '
            'a=stress[stress!=0].float().abs(); assert float(a.min())>=2**-32 and float(a.max())<=2**32; '
            '\n for weight in (None,w):\n'
            '  v=x[:,:width]; ideal,low,high=reference_and_interval(v,weight,1e-6); r=numerical_report(fn(v,weight,1e-6),ideal,low,high); assert r["passed"]; rows.append(dict(width=width,weighted=weight is not None,interval_violations=r["interval_violations"])); '
            '\nprint(json.dumps(dict(passed=True,torch_version=torch.__version__,native_IR_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),CPU_cases=rows,model_startups=0,GPU_devices=0)))')
        command=['docker','run','--rm','--network','none','--cpus','1','--memory','768m','--mount','type=bind,src='+str(bundle)+',dst=/code,readonly',
            '--mount','type=bind,src='+old['inputs']+',dst=/inputs,readonly','--mount','type=bind,src='+old['model']+',dst=/model,readonly',
            '-e','NVIDIA_VISIBLE_DEVICES=void','-e','CUDA_VISIBLE_DEVICES=','-e','PYTHONPATH=/code','-e','OMP_NUM_THREADS=1','--entrypoint','/usr/bin/python3',image,'-c',code]
        r=subprocess.run(command,capture_output=True,text=True,timeout=45);assert r.returncode==0,r.stderr;value=json.loads(r.stdout.strip().splitlines()[-1]);assert value['native_IR_sha256']==sha(native);save(cpu,value)
    manifests=[]
    for gpu in (5,2):
        name='sm120' if gpu==5 else 'sm89';spec=dict(gpu=gpu,gpu_uuid=UUIDS[gpu],image=image,image_id=image_id,bundle=str(bundle),model=old['model'],model_config_sha256=old['model_config_sha256'],weights=old['weights'],
            inputs=old['inputs'],input_sha256={'layer15.pt':old['inputs_sha256']['layer15.pt']},native_IR_sha256=sha(native),epsilon=1e-6,
            work=str(Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018')/('norm_determinism_'+name+'_v1')),container='gemma31b-norm-'+name+'-v1',
            source_sha256={str(p):sha(p) for p in sorted(bundle.glob('*.py'))},
            scope='Forward-only native vLLM RMSNorm IR, same representedBF16 fixtures/actual learned weights, widths256/512/5376, weighted/unweighted, M1/512/2048. Two default and two stable fresh processes, each private cold cache. Stable enables native TORCHINDUCTOR_DETERMINISTIC and TORCHINDUCTOR_BATCH_INVARIANT, no kernel source or precision edits. Derived retained projection fixtures and deterministic stress rows are not actual QKV captures, independent requests or32K work. Prospective FP64/FP32/BF16 interval and independent math.fsum checks, exact fixed-geometry/cold-process/batch-first-row stability. Complete warm microcall timing is diagnostic; no MFU/model quality/600s claim. Original old projection/functional failures remain binding. Expected160-360s perGPU,900shardbound,2CPU8GiBhost/Docker2CPU6GiB/atmost6GiBGPU, one specificUUID, GPU6excluded. No automatic model successor.')
        path=HERE/('norm_determinism_'+name+'_spec_v1.json');save(path,spec);sources=[PERF/'inference_31b_norm_determinism.py',PERF/'inference_adk_qat_attention_probe.py',PERF/'test_inference_31b_norm_determinism.py',path,native,bound,cpu,HERE/'norm_synthetic_installed_CPU_v1.json',Path(__file__).resolve()]
        job=dict(label='adk-31b-norm-determinism-'+name+'-20261018-v1',kind='diagnostic',gpus=[gpu],cpu_threads=2,worker_threads=1,max_ram_gib=8,timeout_seconds=900,
            command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_31b_norm_determinism.py'),'--spec',str(path),'--output','{output}'],source_sha256={str(p):sha(p) for p in sources},decision=spec['scope'])
        validate(job);manifest=HERE/('norm_determinism_'+name+'_job_v1.json');save(manifest,job);manifests.append(manifest)
    if admit:
        state=json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True));assert not state['paused'] and not state['sensing_error']
        for path in manifests:subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(path)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,CPU_tests=3,installed_CPU_checked=True,jobs=list(map(str,manifests)))))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true');prepare(parser.parse_args().admit)
