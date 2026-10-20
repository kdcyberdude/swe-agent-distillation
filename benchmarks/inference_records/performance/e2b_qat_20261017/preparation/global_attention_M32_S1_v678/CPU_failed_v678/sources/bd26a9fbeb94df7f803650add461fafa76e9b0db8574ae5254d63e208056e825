"""Prepare a GPU-hidden native M32/one-stage compilation, without a serving change."""
import ast
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys

ROOT=Path(__file__).resolve().parents[5]
BASE=Path(__file__).resolve().parents[1]
PREP=BASE/'preparation/global_attention_M32_S1_v678'
NATIVE=BASE/'preparation/global_attention_split_source_v570/native_unified_attention.py'
NATIVE_SHA='65d0fbcf33d00789df8ca688c0a1c908e710cfaef53471178747ecae11f05829'
CODE=ROOT/'benchmarks/training_perf'


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):
    with path.open('x') as stream:stream.write(json.dumps(value,indent=2)+'\n')


def derive(source):
    if hashlib.sha256(source.encode()).hexdigest()!=NATIVE_SHA:
        raise ValueError('Original native source changed')
    tree=ast.parse(source);original=deepcopy(tree)
    host=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='unified_attention')
    changes=[]
    for name,value,kind in [('BLOCK_M',32,ast.Assign),('TILE_SIZE_PREFILL',32,ast.Assign),
                          ('launch_num_warps',4,ast.AnnAssign),('launch_num_stages',1,ast.AnnAssign)]:
        nodes=[node for node in host.body if isinstance(node,kind) and
            (any(isinstance(target,ast.Name) and target.id==name for target in node.targets)
             if kind is ast.Assign else isinstance(node.target,ast.Name) and node.target.id==name)]
        assert len(nodes)==1,name
        changes.append((nodes[0],nodes[0].value));nodes[0].value=ast.Constant(value)
    for before,after in zip(original.body,tree.body,strict=True):
        if not (isinstance(after,ast.FunctionDef) and after.name=='unified_attention'):
            assert ast.dump(before,include_attributes=False)==ast.dump(after,include_attributes=False)
    license_lines='\n'.join(line for line in source.splitlines()[:4] if line.startswith('# SPDX'))
    candidate=license_lines+'\n'+ast.unparse(ast.fix_missing_locations(tree))+'\n'
    for node,value in reversed(changes):node.value=value
    assert ast.dump(tree,include_attributes=False)==ast.dump(original,include_attributes=False)
    compile(candidate,'<offline-native-M32-one-stage>','exec')
    return candidate


if __name__=='__main__':
    os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    os.sched_setscheduler(0,os.SCHED_IDLE,os.sched_param(0))
    resource.setrlimit(resource.RLIMIT_AS,(768*2**20,768*2**20));signal.alarm(45)
    sys.path.insert(0,str(CODE))
    from gpu_queue import validate
    prior=BASE/'preparation/global_attention_M16_K16_v502_cache'
    old=json.loads((prior/'CPU_job.json').read_text())
    assert all(sha(Path(path))==digest for path,digest in old['source_sha256'].items())
    assert sha(NATIVE)==NATIVE_SHA
    PREP.mkdir()
    with (PREP/'generated_attention.py').open('x') as stream:stream.write(derive(NATIVE.read_text()))
    try:derive(NATIVE.read_text()+'\n# source drift\n')
    except ValueError:pass
    else:raise AssertionError('Native source drift must fail')
    write(PREP/'source_derivation.json',dict(passed=True,original_sha256=NATIVE_SHA,
        candidate_sha256=sha(PREP/'generated_attention.py'),exact_source_inverse=True,replaced_AST_fields=4,
        entire_native_kernel_AST_unchanged=True,full_QK_dimension=512,full_value_dimension=512,
        query_head_tile=32,KV_tile=32,warps=4,stages=1,source_drift_rejected=True,GPU_initialized=False,
        numerical_qualified=False,performance_qualified=False,quality_qualified=False,
        scope='Operation-only global512 prefill host binding. No serving dispatch or other-head/query/local qualification.'))
    decision=('The independently closed M32control compile uses98304bytes shared/block on both actual targets, '
        'whose retained profile properties report102400bytes/SM and101376bytes/block. Eight-warps is slower, '
        'and M16/K16 is already rejected. Test one distinct M32/K32/full512/four-warp/one-stage host binding '
        'against unchanged four-warp/three-stage control. Shallower software pipelining may reduce shared '
        'storage or register live ranges but can lose load overlap. First measure the actual compiled '
        'resource change; no linear shared-memory-to-residency or MFU forecast. Entire native kernel, '
        'represented BF16 inputs and FP32 MMA remain unchanged.')
    limits=('One CPU1/10GiBqueue/240s GPU-hidden compile; read-only, network-disabled runc container CPU1/8GiB/180s '
        'plus15s owned cleanup, explicit SM89 and SM120 targets. No CUDA sensing/context/module load, GPU, weights or acting model. '
        'Preserve all native-source, host-argument, BF16/FP32-MMA, shared-memory and cleanup guards. '
        'Compilation fit only decides whether a later original FP64/finite/eager-graph and fixed speed gate is justified. '
        'No automatic GPU successor, model integration, quality tolerance change or MFU/power/bandwidth claim.')
    write(PREP/'contract.json',dict(decision=decision,cost_and_limits=limits))
    (PREP/'README.md').write_text('# Offline native M32/one-stage hypothesis\n\n'+decision+'\n\n'+limits+'\n')
    write(PREP/'research_sources.json',dict(
        sources=['https://triton-lang.org/main/python-api/generated/triton.Config.html',
                 'https://triton-lang.org/main/python-api/generated/triton.language.range.html'],
        observed='Triton documents num_stages as software pipeline depth. Kernel launch num_stages '
            'pipelines dot-feeding loads, unlike the broader tl.range attribute. The frozen kernel '
            'contains no explicit num_stages loop override. Current M32control actual compile uses '
            '98304bytes shared/block; retained current-device properties report102400bytes shared/SM.',
        inference='One-stage M32/K32 keeps logical tiling and arithmetic fixed while testing reduced '
            'pipeline buffering. Compiled storage, numerical checks and actual timing must decide; '
            'neither occupancy nor performance follows from this source-level change.'))
    write(PREP/'CPU_controls.json',dict(passed=True,source_derivation_only=True,
        entire_native_kernel_AST_unchanged=True,exact_source_inverse=True,source_drift_rejected=True,
        GPU_initialized=False,compiler_suite='test_inference_adk_qat_global_s1_compile',
        regression_execution_pending=True,regressions_required_before_compiler_Docker=True,
        expected_regression_cases=9,scope='CPU-only source checks here; the queued compiler entry '
            'must execute the candidate admission regressions successfully before Docker launch.'))
    sources=[Path(__file__),NATIVE,CODE/'inference_adk_qat_global_s1_compile.py',
        CODE/'test_inference_adk_qat_global_s1_compile.py',CODE/'inference_adk_qat_global_small_compile.py',
        CODE/'test_inference_adk_qat_global_small_compile.py',CODE/'inference_adk_qat_prefill_reuse.py',
        CODE/'gpu_queue.py',BASE/'preparation/native_MTP2_graphnode_nsys5_fd_v608/closed_diagnostic_v608.json',
        *[path for path in PREP.iterdir() if path.is_file()]]
    pins={str(path):sha(path) for path in sources}
    write(PREP/'compile_plan.json',dict(candidate=str(PREP),
        work='/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/global_M32_S1_compile_v678',source_sha256=pins))
    pins[str(PREP/'compile_plan.json')]=sha(PREP/'compile_plan.json')
    job=deepcopy(old)
    job.update(label='adk-e2b-qat-global-M32-S1-compile-CPU-20261020-v678',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(CODE/'inference_adk_qat_global_s1_compile.py'),
            '--plan',str(PREP/'compile_plan.json'),'--output','{output}'],source_sha256=pins,decision=decision+limits)
    validate(job);write(PREP/'CPU_job.json',job)
    print(json.dumps(dict(prepared=True,source_pins=len(pins),GPU_admitted=False,CPU_enqueued=False)))
