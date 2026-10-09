"""Source-only predeclaration/sealing of exactly two geometry diagnostics."""
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    with path.open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def main():
    os.sched_setaffinity(0,[36,37])
    files=[HERE/('e2b_attention_geometry_v1'+suffix) for suffix in ('.py','_math.py','_prepare.py')]
    for path in files:ast.parse(path.read_text())
    package=ROOT/'benchmarks/.venv/lib/python3.12/site-packages'
    version=package/'torch/version.py'
    commit=re.search(r"git_version: Optional\[str\] = ['\"]([^'\"]+)",version.read_text())
    if commit is None:commit=re.search(r"git_version = ['\"]([^'\"]+)",version.read_text())
    assert commit is not None
    sources={str(p):sha(p) for p in [*files,HERE/'e2b_attention_candidate_v1_math.py',
        HERE/'e2b_attention_candidate_v1_integration.py',HERE/'e2b_actor_density_v1.py',
        HERE/'e2b_attention_candidate_v1_plan.json',ROOT/'benchmarks/training_perf/contraction_accuracy_probe.py',
        ROOT/'benchmarks/training_perf/contraction_probe.py',ROOT/'benchmarks/training_perf/gpu_queue.py',
        ROOT/'benchmarks/gpu_setup/run.py',version,package/'torch/backends/cuda/__init__.py',
        package/'torch/nn/functional.py',package/'transformers/models/gemma4/modeling_gemma4.py']}
    geometries=[{'name':'local256_window512','head_dim':256,'window':512,'layer_idx':0,
        'Q':[8,64,256],'KV':[1,624,256],'query_positions':[560,623],
        'eligible_first_query':[49,560],'eligible_last_query':[112,623],'keys_per_query':512},
        {'name':'global512_fullcausal','head_dim':512,'window':None,'layer_idx':4,
        'Q':[8,64,512],'KV':[1,624,512],'query_positions':[560,623],
        'eligible_first_query':[0,560],'eligible_last_query':[0,623],'keys_per_query':[561,624]}]
    plan={'schema':'e2b_attention_geometry_predeclared_plan_v1','prepared_before_GPU_assessment':True,
        'source_sha256':sources,'torch_git_version':commit.group(1),'geometries':geometries,
        'synthetic_not_captured':True,'operand_generation':{'seed':'CPU Torch Generator seed7317+head_dim, same fixed successive draws',
            'Q_K':'randn/4 then BF16','V':'randn/2 then BF16','identical_gO':'randn/16 then BF16',
            'purpose':'Finite nontrivial unsaturated attention and GQA reductions at previously uncovered shapes; not actual learner hidden states or incoming gradient.'},
        'mask':'BF16 additive0/finfomin; key<=query_position, local also key>query_position-512; no top-left is_causal shortcut',
        'scale':1.,'dropout':0.,'attention_softcap':None,'GQA':8,'precision_flags':[False,True,True,True],
        'candidate':'EXACT current e2b_attention_candidate_v1_integration.attention_forward with original BF16 body flags and TF32False spanning whole component FW/BW; no new precision route',
        'reference':'CPU FP64 same represented BF16 Q/K/V/gO, explicit masked softmax and analytic softmax VJP, all Y/gQ/gK/gV, eight-head shared-KV sum. References/operands/hash written before GPU outputs.',
        'original_strict_policy_retained':{'element':'1.5BF16ULP+1e-6 signal globalRMS','row':'.0045 rowRMS+1e-6 signal globalRMS'},
        'cancellation_aware_policy':{'element':'1.5BF16ULP+max(propagated_FP32_bound,1e-6 signal globalRMS)',
            'row':'Unchanged .0045 rowRMS+1e-6 signal globalRMS; every coordinate/row assessed',
            'dimension_generalization':'Borrow V1 formulas and assess unchanged. gammaD for QK/dP; gamma624 for softmax denominator/AV/dQ; gamma64 for dK/dV query reduction; gamma8 for GQA sum. Score bound masked to eligible keys. No outcome-specific adjustment.',
            'assumptions':'FP32 gamma rounding model plus eight unit-roundoff exp/div/subtract allowance is an engineering model, not a proof for CUDA transcendental libraries. BF16 cast/nearzero effects, all strict/aware violations retained.',
            'decision':'Current FP32 branch operation-supported for these synthetic geometries only if all4 signals pass aware element AND row budgets in BOTH cases; original strict failures remain separately failed.'},
        'branches':['installed HF native BF16 eager','unchanged current FP32 attention'],
        'execution':'physicalGPU2 SM89, compact contiguous BF16 operands, no model/actor/sample/optimizer/quality or performance claim',
        'limits':{'outer_seconds':60,'inner_seconds':50,'CPU_threads':4,'RAM_GiB':8,'GPU_MiB':4096,'GPU6_excluded':True},
        'wholecycle_admission':False,'existing_density_gates_unchanged':[.02,.10]}
    target=HERE/'e2b_attention_geometry_v1_plan.json';write(target,plan)
    label='e2b_attention_geometry_v1_gpu2'
    manifest={'label':label,'kind':'diagnostic','gpus':[2],'cpu_threads':4,'worker_threads':4,
        'max_ram_gib':8,'max_gpu_memory_mib':{'2':4096},'timeout_seconds':60,
        'command':[str(ROOT/'benchmarks/.venv/bin/python'),str(files[0]),'--plan',str(target),'--output','{output}'],
        'source_sha256':{**sources,str(target):sha(target)},
        'decision':'Exactly two model-free synthetic same-input attention FW/VJP checks: local256/window512 and global512/causal, M64 tail560:624 K624 GQA8. Original metrics/tolerances reused; no arithmetic changes or fullmodel/density promotion.'}
    sys.path.insert(0,str(HERE.parent));from gpu_queue import validate
    validate(manifest);assert not (ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label).exists()
    path=HERE/'e2b_attention_geometry_v1_manifest.json';write(path,manifest)
    assert 'torch' not in sys.modules
    write(HERE/'e2b_attention_geometry_v1_preparation.json',{'status':'QUEUE_READY_SOURCE_REVIEW',
        'manifest':str(path),'manifest_sha256':sha(path),'plan_sha256':sha(target),'source_pins':len(manifest['source_sha256']),
        'CPU_affinity':sorted(os.sched_getaffinity(0)),'Torch_imported':False,'GPU_jobs_launched':0,
        'new_reference_code_validation':'AST and source review only before dispatch; no numeric qualification claimed.'})
    print(json.dumps({'manifest':str(path),'sha256':sha(path),'plan_sha256':sha(target),'source_pins':len(manifest['source_sha256'])}))


if __name__=='__main__':main()
