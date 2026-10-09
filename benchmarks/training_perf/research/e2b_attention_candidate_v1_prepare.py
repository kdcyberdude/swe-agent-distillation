"""Create-only represented-input references, policy and bounded queue recipes."""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path, value):
    with path.open('x') as stream: json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')


def main():
    os.sched_setaffinity(0, [36, 37]); start = time.monotonic()
    files = [HERE / ('e2b_attention_candidate_v1' + suffix) for suffix in ('.py', '_math.py', '_test.py', '_prepare.py')]
    for path in files: ast.parse(path.read_text())
    cpu = HERE / 'e2b_attention_candidate_v1_cpu_r2'; cpu.mkdir()
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONPATH': str(HERE),
        'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2'}
    command = [str(ROOT / 'benchmarks/.venv/bin/python'), '-m', 'unittest', '-v', 'e2b_attention_candidate_v1_test']
    result = subprocess.run(command, env=env, text=True, capture_output=True, timeout=120)
    receipt = {'status': 'PASS' if result.returncode == 0 else 'FAIL', 'tests': 3, 'exit_code': result.returncode,
        'command': command, 'stdout': result.stdout, 'stderr': result.stderr, 'CPU_affinity': sorted(os.sched_getaffinity(0)),
        'wall_seconds': time.monotonic()-start, 'peak_child_RSS_bytes': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*1024,
        'full_model_loaded': False, 'GPU_execution': False}
    write(cpu / 'receipt.json', receipt); assert result.returncode == 0 and receipt['peak_child_RSS_bytes'] <= 2*2**30
    import torch
    from safetensors.torch import load_file, save_file
    from e2b_attention_candidate_v1_math import reference
    torch.set_num_threads(2)
    job = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_actual_layer0_attention_inputs_v1'
    operands = job / 'worker/attention-inputs.safetensors'; arrays = load_file(str(operands), device='cpu')
    q, k, v = [arrays[n].permute(1, 0, 2).contiguous() for n in ('Q16', 'K16', 'V16')]
    upstream = (torch.randn(q.shape, generator=torch.Generator().manual_seed(7)) / 16).to(torch.bfloat16)
    refs, magnitudes, bounds = reference(q, k, v, upstream)
    values = {'upstream16': upstream, **{'reference.'+n: t for n,t in refs.items()},
        **{'magnitude.'+n: t for n,t in magnitudes.items()}, **{'bound.'+n: t for n,t in bounds.items()}}
    proof = HERE / 'e2b_attention_candidate_v1_reference.safetensors'; assert not proof.exists(); save_file(values, str(proof))
    package = ROOT / 'benchmarks/.venv/lib/python3.12/site-packages'
    sources = {str(path): sha(path) for path in [*files, cpu/'receipt.json', operands, proof,
        job/'job.json', job/'receipt.json', job/'worker/body-witness.json', job/'layer0-attention-readout-v1.json',
        job/'layer0-attention-boundary-attribution-v1.json', HERE/'e2b_actor_density_v1.py', ROOT/'benchmarks/training_perf/gpu_queue.py',
        ROOT/'benchmarks/gpu_setup/run.py', ROOT/'benchmarks/training_perf/contraction_accuracy_probe.py',
        ROOT/'benchmarks/training_perf/contraction_probe.py', package/'torch/version.py', package/'torch/nn/functional.py',
        package/'torch/nn/attention/__init__.py', package/'torch/backends/cuda/__init__.py',
        package/'transformers/models/gemma4/modeling_gemma4.py']}
    plan = {'schema': 'e2b_attention_candidate_plan_v1', 'prepared_before_GPU_assessment': True,
        'operands': str(operands), 'reference': str(proof), 'reference_sha256': sha(proof),
        'torch_git_version': torch.version.git_version, 'source_sha256': sources,
        'geometry': {'query':[8,1,256], 'KV':[1,122,256], 'GQA':8, 'scale':1., 'dropout':0.,
            'query_global_position':121, 'eligible_keys':list(range(122)), 'is_causal_API':False,
            'explanation':'Explicit all-eligible mask; querylength1 top-left causal mask would wrongly admit only key0',
            'sliding_window':512, 'attention_softcap':None},
        'native_precision_flags':[False, True, True, True],
        'candidate_operation_precision_flags':[False]*4,
        'upstream':{'seed':7, 'generation':'CPU float32 randn([8,1,256])/16 then BF16',
            'tensor_sha256': hashlib.sha256(upstream.view(torch.uint8).numpy().tobytes()).hexdigest(),
            'scope':'Prespecified common nonzero operation-test gradient; no claim actual learner incoming gradient'},
        'branches':['native BF16 QK/normalizedP eager', 'FP32 QK/softmax/AV finalBF16',
            'forced optimized SDPA FLASH/EFFICIENT, unavailable retained; no silent math fallback'],
        'reference_contract':'CPU FP64 SAME represented BF16 Q/K/V/gO; stable analytic softmax Jacobian and explicit eight-head sharedK/V sum; all Y/dQ/dK/dV entries',
        'original_strict_policy_retained':{'element':'1.5BF16ULP+1e-6 signal globalRMS', 'row':'.0045 rowRMS+1e-6 signal globalRMS'},
        'prospective_cancellation_policy':{'element':'1.5BF16ULP+max(propagated_FP32_bound,1e-6 signal globalRMS)',
            'row':'Unchanged .0045 rowRMS+1e-6 signal globalRMS; EVERY row/coordinate checked',
            'derivation':'u=2^-24; gamma_n=nu/(1-nu). QK bound gamma256*sumabs; softmax ratio bound p*expm1(eS+maxeS) plus (gamma122+8u)*p; propagate through AV and analytic dP/mean/dS/dQ/dK/dV, including gamma8 GQA sum. Bounds computed/hash-frozen from operands/reference before GPU outputs.',
            'assumptions':'Standard FP32 multiply/add model plus conservative8u exp/subtract/div relative allowance; an engineering rounding model, not a proved bound for undocumented CUDA transcendental implementations. FTZ/subnormal impact reported via all nearzero coordinates. No candidate-specific refitting.',
            'outliers':'Retain ALL original strict and aware violations, worst ratios, magnitudes, percentiles, BF16 steps and nearzero counts; raw bytes diagnostic. Aggregate row gate cannot override one aware coordinate failure.',
            'decision':'A branch is operation-supported only if ALL four signals pass the predeclared cancellation-aware element AND row bounds. Strict failures remain separately failed; wholebody density/quality never follows automatically.'},
        'architecture':'Two separately admitted optional diagnostics: physicalGPU0 SM120 andGPU2 SM89; captureGPU0. Cloned compact layouts, architecture-specific dispatch recorded, no universal arithmetic claim.',
        'limits_per_job':{'outer_seconds':45,'inner_seconds':40,'CPU_threads':4,'RAM_GiB':2,'VRAM_MiB':2048,'GPU6_excluded':True},
        'density_gates_unchanged':[.02,.10], 'full_model_loaded':False, 'training_quality':'UNMEASURED'}
    plan_path = HERE/'e2b_attention_candidate_v1_plan.json'; write(plan_path, plan)
    sys.path.insert(0,str(HERE.parent)); from gpu_queue import validate
    manifests=[]
    for gpu in (0,2):
        manifest={'label':f'e2b_attention_candidate_v1_gpu{gpu}','kind':'diagnostic','gpus':[gpu],
            'cpu_threads':4,'worker_threads':4,'max_ram_gib':2,'max_gpu_memory_mib':{str(gpu):2048},'timeout_seconds':45,
            'command':[str(ROOT/'benchmarks/.venv/bin/python'),str(HERE/'e2b_attention_candidate_v1.py'),
                '--plan',str(plan_path),'--physical-gpu',str(gpu),'--output','{output}'],
            'source_sha256':{**sources,str(plan_path):sha(plan_path)},
            'decision':'Model-free commonQKV/gO attention forward/backward FP64 comparison: retain strict failures; independently assess declared cancellation-aware bounds; no density/quality promotion.'}
        validate(manifest); path=HERE/f'e2b_attention_candidate_v1_gpu{gpu}_manifest.json'; write(path,manifest)
        manifests.append({'path':str(path),'sha256':sha(path),'source_pins':len(manifest['source_sha256'])})
    write(HERE/'e2b_attention_candidate_v1_preparation.json',{'status':'QUEUE_READY_ROOT_REVIEW','manifests':manifests,
        'plan_sha256':sha(plan_path),'CPU_receipt':str(cpu/'receipt.json'),'GPU_jobs_launched':0})
    print(json.dumps({'manifests':manifests,'plan_sha256':sha(plan_path)}))


if __name__ == '__main__': main()
