"""Tiny prospective statistics-score reader contract proof; no actual outputs."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
import time

import sft31_probability_path_stats_readout_resume_20261008 as reader


def main():
    began=time.monotonic();checks=[]
    def passed(name,function):function();checks.append(name)
    def rejects(name,function):
        try:function()
        except ValueError:checks.append(name);return
        raise AssertionError('Accepted unsafe contract: '+name)
    def require(value):assert value
    def edit(value,key,replacement):result=copy.deepcopy(value);result[key]=replacement;return result
    prep=dict(default_off=True,dispatch_allowed=False,source_sha256={'worker.py':'a'*64},policy={'margin':.01})
    plan={**prep,'default_off':False,'dispatch_allowed':True,'source_sha256':{'worker.py':'a'*64,'review.json':'b'*64},
        'root_source_admission':dict(path='review.json',sha256='b'*64)}
    passed('exact original root source contract reused',lambda:reader.root_plan_contract(prep,plan))
    rejects('unknown root field rejected',lambda:reader.root_plan_contract(prep,{**plan,'unknown':True}))
    rejects('protected policy rejected',lambda:reader.root_plan_contract(prep,edit(plan,'policy',{})))
    rejects('source replacement rejected',lambda:reader.root_plan_contract(prep,edit(plan,'source_sha256',{'worker.py':'c'*64,'review.json':'b'*64})))
    command=[str(reader.ROOT/'benchmarks/.venv/bin/python'),str(reader.HERE/'sft31_probability_path_stats_operation_resume_20261008.py'),
        '--run','--plan',str(reader.ADMITTED),'--output','{output}']
    expanded=[x.replace('{output}',str(reader.JOB/'worker')) for x in command]
    manifest=dict(label=reader.JOB.name,command=command,kind='diagnostic',diagnostic_timing=True,gpus=[1],cpu_threads=1,
        worker_threads=1,max_ram_gib=8,timeout_seconds=180,max_gpu_memory_mib={'1':4096},environment={'CUBLAS_WORKSPACE_CONFIG':':4096:8'})
    launch=dict(command=expanded,gpus=[1],cores=[23],environment={'CUDA_VISIBLE_DEVICES':reader.TARGET['UUID'],'CUBLAS_WORKSPACE_CONFIG':':4096:8'})
    receipt=dict(label=reader.JOB.name,command=expanded,gpus=[1],reason='completed',exit_code=0,timed_out=False,wall_seconds=12.)
    passed('complete synthetic manifest launch receipt accepted',lambda:reader.manifest_contract(manifest,launch,receipt))
    rejects('wrong GPU rejected',lambda:reader.manifest_contract(edit(manifest,'gpus',[2]),launch,receipt))
    rejects('failed receipt rejected',lambda:reader.manifest_contract(manifest,launch,edit(receipt,'exit_code',1)))
    rejects('strict original time limit rejected',lambda:reader.manifest_contract(manifest,launch,edit(receipt,'wall_seconds',180.0001)))
    rejects('training argv rejected',lambda:reader.manifest_contract(edit(manifest,'command',command+['--train']),launch,receipt))
    rejects('non diagnostic scope rejected',lambda:reader.manifest_contract(edit(manifest,'diagnostic_timing',False),launch,receipt))
    op=dict(scope='frozen',source_sha256={},fixture_sha256={},reference_sha256={},previous_failed_bridge={'retained':True},control_reuse={'exact':True},
        case=dict(actual_operand_layouts={x:dict(shape=[1,2],stride=[2,1]) for x in ('Q','K','V','gO')}))
    runtime=dict(schema='sft31_statistics_vs_gradient_score_operation_v1',plan_sha256='d'*64,scope='frozen',source_sha256={},fixture_sha256={},reference_sha256={},
        training_calls=0,optimizer_calls=0,hybrids_executed=False,complete_VJP_qualified=False,quality_qualified=False,performance_comparison=False,
        automatic_promotion=False,original_same_score_bridge_qualification_failed=True,original_gradient_score_loaded_bridge_failure_retained={'retained':True},
        control_original_baseline_and_bridge_reused={'exact':True},wall_seconds=12.,resources=dict(CPU_affinity=[23],Torch_threads=1,Torch_interop_threads=1,
        GPU_capability=reader.TARGET['GPU_capability'],visible_UUID=reader.TARGET['UUID'],peak_RSS_bytes=2**20,peak_allocated_GPU_bytes=2**20,peak_reserved_GPU_bytes=2**21),
        input_witness={x:dict(shape=[1,2],stride=[2,1],restored_bytes_exact=True,represented_bytes_sha256='a'*64) for x in ('Q','K','V','gO')})
    passed('complete source scope runtime accepted',lambda:reader.runtime_contract(runtime,op,launch,'d'*64))
    rejects('old bridge failure cannot promote',lambda:reader.runtime_contract(edit(runtime,'original_same_score_bridge_qualification_failed',False),op,launch,'d'*64))
    rejects('hybrid execution rejected',lambda:reader.runtime_contract(edit(runtime,'hybrids_executed',True),op,launch,'d'*64))
    bad=copy.deepcopy(runtime);bad['resources']['GPU_capability']=[8,9]
    rejects('architecture inheritance rejected',lambda:reader.runtime_contract(bad,op,launch,'d'*64))
    bad=copy.deepcopy(runtime);bad['input_witness']['Q']['stride']=[1,2]
    rejects('changed represented layout rejected',lambda:reader.runtime_contract(bad,op,launch,'d'*64))
    passed('baseline failure exports only native branch',lambda:require('statisticsScore_P_F32' not in reader.expected_shapes(False) and 'gang0_statistics_scores_F32' in reader.expected_shapes(False)))
    passed('complete bridge has all stats and full512 outputs',lambda:require(reader.expected_shapes(True)['statisticsScore_gV_per_head_F32']==('F32',[8,4,512]) and reader.expected_shapes(True)['gang1_statisticsScore_denominator_F32']==('F32',[4,2047])))
    expected={'a':('F32',[2,3]),'b':('BF16',[2])};entries={'a':dict(dtype='F32',shape=[2,3],data_offsets=[0,24]),'b':dict(dtype='BF16',shape=[2],data_offsets=[24,28])}
    passed('reused exact header full payload coverage',lambda:reader.header_contract(entries,32,60,expected))
    rejects('trailing tensor bytes rejected',lambda:reader.header_contract(entries,32,61,expected))
    text=Path(reader.__file__).read_text();tree=ast.parse(text)
    passed('no framework model GPU import in reader',lambda:require(all(not any(x in ast.unparse(n) for x in ('import torch','from torch','safetensors','transformers','import triton')) for n in ast.walk(tree) if isinstance(n,(ast.Import,ast.ImportFrom)))))
    functions={n.name:ast.unparse(n) for n in tree.body if isinstance(n,ast.FunctionDef)}
    passed('no score comparison until original baseline and finite gates',lambda:require(functions['assess'].index("if not baseline['passed'] or not finite:") < functions['assess'].index('score_metrics(')))
    passed('all causal rows raw bit signed zero differences retained',lambda:require('range(statistics.shape[1])' in functions['score_metrics'] and ':row + 1' in functions['score_metrics'] and '.view(np.uint32)' in functions['score_metrics']))
    passed('independent full original and gradient score baseline before metric',lambda:require('full_gradient_scores_exact' in functions['independent_baselines'] and 'selected_gradient_scores_exact' in functions['independent_baselines'] and 'gV_tile_partials_F32' in functions['independent_baselines']))
    passed('every original bridge output participates',lambda:require(all(x in functions['bridge_checks'] for x in ('P_F32','gV_per_head_F32','gV_tile_partials_F32','row_max','denominator','centered_delta'))))
    observed=json.loads(subprocess.run([sys.executable,str(Path(reader.__file__))],check=True,capture_output=True,text=True,timeout=5).stdout)
    passed('actual default off no fixtures frameworks GPU',lambda:require(observed==dict(status='DEFAULT_OFF',framework_imports=0,GPU_calls=0,fixture_reads=0)))
    require(not any(x.startswith(('numpy','torch','triton','transformers','safetensors')) for x in sys.modules))
    result=dict(schema='sft31_statistics_score_readout_CPU_proof_v1',status='PASS',check_count=len(checks),checks=checks,
        seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(reader.__file__),Path(__file__))},
        framework_imports=0,GPU_calls=0,actual_new_results_read=False,actual_fixture_payloads_read=False,
        complete_actual_archive_admission_executed=False,
        coverage_limit='Synthetic pure admission/header/source/control-flow tests. Actual NumPy all-row score math, full archive and resource checks remain for admitted CPU execution; unchanged original passive-kernel inverse proof reused.')
    output=reader.HERE/'sft31_probability_path_stats_readout_CPU_proof_v1.json'
    with output.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(status='PASS',checks=len(checks),seconds=result['seconds'],sha256=hashlib.sha256(output.read_bytes()).hexdigest())))


if __name__=='__main__':main()
