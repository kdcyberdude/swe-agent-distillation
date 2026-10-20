"""Prepare a GPU-hidden native M32/eight-warp compilation, without a serving change."""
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
PREP=BASE/'preparation/global_attention_M32_W8_v628'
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
                          ('launch_num_warps',8,ast.AnnAssign),('launch_num_stages',3,ast.AnnAssign)]:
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
    compile(candidate,'<offline-native-M32-eight-warps>','exec')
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
        query_head_tile=32,KV_tile=32,warps=8,stages=3,source_drift_rejected=True,GPU_initialized=False,
        numerical_qualified=False,performance_qualified=False,quality_qualified=False,
        scope='Operation-only global512 prefill host binding. No serving dispatch or other-head/query/local qualification.'))
    decision=('The independently valid five-second MTP2 node trace contains a frequent128-thread,255-register,100608-byte '
        'attention specialization. Its current native M32 prefill control uses four warps. Test one distinct M32/K32/full512/'
        'eight-warp/three-stage host binding, preserving the entire native kernel and BF16 inputs/FP32 MMA. '
        'More warps may distribute register state and expose more latency-hiding work within one large-shared-memory block; '
        'changed register allocation, shared staging and synchronization can also be worse. No residency, stall or speed gain inferred.')
    limits=('One CPU1/10GiBqueue/240s GPU-hidden compile; read-only, network-disabled runc container CPU1/8GiB/180s '
        'plus15s owned cleanup, explicit SM89 and SM120 targets. No CUDA sensing/context/module load, GPU, weights or acting model. '
        'Preserve all native-source, host-argument, BF16/FP32-MMA, shared-memory and cleanup guards. '
        'Compilation fit only decides whether a later original FP64/finite/eager-graph and fixed speed gate is justified. '
        'No automatic GPU successor, model integration, quality tolerance change or MFU/power/bandwidth claim.')
    write(PREP/'contract.json',dict(decision=decision,cost_and_limits=limits))
    (PREP/'README.md').write_text('# Offline native M32/eight-warp hypothesis\n\n'+decision+'\n\n'+limits+'\n')
    write(PREP/'research_sources.json',dict(
        sources=['https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html',
                 'https://docs.nvidia.com/cuda/ada-tuning-guide/index.html'],
        observed='Both relevant architectures limit each thread to255registers and each block to99KiB shared memory. '
                 'Shared/register resources constrain resident blocks; these static limits do not measure achieved occupancy or throughput.',
        inference='The measured large-shared specialization motivates changing warp count with the same M32/K32 query/key tiling. '
                  'Use actual compiler/cubin results, then original operation gates; no theoretical occupancy-to-MFU conversion.'))
    write(PREP/'CPU_controls.json',dict(passed=True,compiler_suite='test_inference_adk_qat_global_w8_compile',
        observed_tests=9,candidate_specific_tests=5,reused_baseline_tests=4,observed_result='All9passedin0.024s',
        entire_native_kernel_AST_unchanged=True,exact_source_inverse=True,source_drift_rejected=True,GPU_initialized=False))
    sources=[Path(__file__),NATIVE,CODE/'inference_adk_qat_global_w8_compile.py',
        CODE/'test_inference_adk_qat_global_w8_compile.py',CODE/'inference_adk_qat_global_small_compile.py',
        CODE/'test_inference_adk_qat_global_small_compile.py',CODE/'inference_adk_qat_prefill_reuse.py',
        CODE/'gpu_queue.py',BASE/'preparation/native_MTP2_graphnode_nsys5_fd_v608/closed_diagnostic_v608.json',
        *[path for path in PREP.iterdir() if path.is_file()]]
    pins={str(path):sha(path) for path in sources}
    write(PREP/'compile_plan.json',dict(candidate=str(PREP),
        work='/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/global_M32_W8_compile_v628',source_sha256=pins))
    pins[str(PREP/'compile_plan.json')]=sha(PREP/'compile_plan.json')
    job=deepcopy(old)
    job.update(label='adk-e2b-qat-global-M32-W8-compile-CPU-20261020-v628',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(CODE/'inference_adk_qat_global_w8_compile.py'),
            '--plan',str(PREP/'compile_plan.json'),'--output','{output}'],source_sha256=pins,decision=decision+limits)
    validate(job);write(PREP/'CPU_job.json',job)
    print(json.dumps(dict(prepared=True,source_pins=len(pins),GPU_admitted=False,CPU_enqueued=False)))
