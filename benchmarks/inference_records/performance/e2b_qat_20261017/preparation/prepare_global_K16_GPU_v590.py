"""Close the offline compile and admit only the original bounded numerical operations."""
import ast
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
PREP = HERE/'global_attention_K16_source_v585'
CODE = ROOT/'benchmarks/training_perf'
sys.path.insert(0,str(CODE))


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):
    with path.open('x') as stream: stream.write(json.dumps(value,indent=2)+'\n')


if __name__ == '__main__':
    from gpu_queue import UUIDS,validate
    from inference_adk_qat_global_k16_probe import derive
    derive()
    native = ast.parse((HERE/'global_attention_split_source_v570/native_unified_attention.py').read_text())
    candidate = ast.parse((PREP/'generated_attention.py').read_text())
    host = next(n for n in candidate.body if isinstance(n,ast.FunctionDef) and n.name=='unified_attention')
    kernel = next(n for n in candidate.body if isinstance(n,ast.FunctionDef) and n.name=='kernel_unified_attention')
    native_host = next(n for n in native.body if isinstance(n,ast.FunctionDef) and n.name=='unified_attention')
    assert all(isinstance(n,ast.Assert) for n in host.body[:3])
    assert all(isinstance(n,ast.Expr) and ast.unparse(n.value.func)=='tl.static_assert' for n in kernel.body[:3])
    del host.body[:3];del kernel.body[:3]
    assert len(host.body)==len(native_host.body)
    changed=[]
    for node,original in zip(host.body,native_host.body,strict=True):
        if ast.dump(node,include_attributes=False)==ast.dump(original,include_attributes=False):continue
        assert isinstance(node,(ast.Assign,ast.AnnAssign))
        name=ast.unparse(node.targets[0] if isinstance(node,ast.Assign) else node.target)
        assert name in {'TILE_SIZE_PREFILL','BLOCK_M','launch_num_warps','launch_num_stages'}
        assert ast.literal_eval(node.value)==dict(TILE_SIZE_PREFILL=16,BLOCK_M=64,launch_num_warps=8,launch_num_stages=1)[name]
        changed.append(name);node.value=deepcopy(original.value)
    assert len(changed)==4 and ast.dump(candidate,include_attributes=False)==ast.dump(native,include_attributes=False)
    manifest=read(PREP/'CPU_compile_job_v587.json')
    queue=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/manifest['label']
    receipt=read(queue/'receipt.json')
    assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
    assert not receipt.get('resource_violation') and manifest['gpus']==[]
    assert read(queue/'job.json')==manifest
    for path,digest in manifest['source_sha256'].items():
        assert sha(path)==digest and sha(queue/'sources'/digest)==digest,path
    archive=PREP/'CPU587';archive.mkdir()
    for name in ('job.json','launch.json','receipt.json','log.txt'):
        if (queue/name).exists():shutil.copyfile(queue/name,archive/name)
    for name in ('sources','worker'):shutil.copytree(queue/name,archive/name)
    raw=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/global_k16_compile_v587')
    compiled=read(raw/'result.json')
    assert compiled['compile_completed'] and compiled['eligible_for_numerical_probe'] and not compiled['CUDA_initialized']
    assert {(r['label'],r['arch']) for r in compiled['rows']}=={(label,arch) for label in ('M32_control','M64_K16_V512') for arch in (89,120)}
    artifacts=[]
    for row in compiled['rows']:
        assert row['shared_fits'] and row['shared_bytes']<=row['shared_limit_bytes']==101376
        assert row['BF16_FP32_MMA_only'] and not row['CUDA_module_loaded']
        folder=raw/f"{row['label']}_sm{row['arch']}"
        assert sha(folder/'attention.cubin')==row['cubin_sha256']
        mma=[line for line in (folder/'attention.ptx').read_text().splitlines() if 'mma.sync.' in line]
        assert mma and all('.f32.bf16.bf16.f32' in line for line in mma)
        for path in sorted(folder.iterdir()):
            assert path.is_file()
            artifacts.append(dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path)))
    artifacts.append(dict(path=str(raw/'result.json'),bytes=(raw/'result.json').stat().st_size,sha256=sha(raw/'result.json')))
    assert len(artifacts)==17
    shutil.copyfile(raw/'result.json',PREP/'CPU_compile_v587.json')
    write(PREP/'CPU_closure_v589.json',dict(passed=True,source_pins=len(manifest['source_sha256']),
        original_CPU_receipt=receipt,source_snapshots_verified=True,compiler_artifacts=artifacts,
        candidate_kernel_body_exact_native=True,independent_four_field_source_inverse=True,
        GPU_initialized=False,numerical_qualified=False,performance_qualified=False,quality_qualified=False))
    with (PREP/'CPU_controls_v590.log').open('x') as log:
        env=dict(os.environ,PYTHONPATH=str(CODE),CUDA_VISIBLE_DEVICES='')
        tests=subprocess.run([sys.executable,'-B','-m','unittest','test_inference_adk_qat_global_k16_closure','-v'],env=env,stdout=log,stderr=subprocess.STDOUT)
    assert tests.returncode==0
    policy=('One numerical operation onGPU0and one onGPU2, each UUID-pinned,4CPU/24GiBqueue/'
        '22GiBDocker/12GiBdevice/420seconds. Full-value M64/K16/8warps/1stage changes only '
        'four host fields plus guards; the complete native attention kernel body remains. '
        'CPU compile fits98304bytes on both explicit targets; actual specialization, numerical '
        'and speed gates still required. Preserve original31485token BF16 inputs, FP64/scales/'
        'causal/page/NaN/error budgets and native+qualifiedM32controls, four cases, bothcache '
        'states, ten timings, full finite/own graph-eager words,12GiBguard and partial attempts. '
        'Require1.10M32/candidate graph gain in both large cases/cache states per architecture '
        'before any model witness. No arithmetic/precision/error/quality relaxation, GPU6, '
        'serving integration or MFU promotion. Queued SFT owners keep priority and leases.')
    write(PREP/'GPU_contract_v590.json',dict(policy=policy,CPU_adversarial_regressions=7,
        CPU_compile_closure_sha256=sha(PREP/'CPU_closure_v589.json'),
        threshold_M32_over_candidate_graph=1.10,no_automatic_serving_successor=True))
    old=HERE/'global_attention_split_source_v570'
    original=read(old/'sm120_spec_v577.json')
    sources=dict(original['source_sha256'])
    for path,digest in sources.items():assert sha(path)==digest,path
    added=[Path(__file__),PREP/'generated_attention.py',PREP/'source_derivation.json',
        PREP/'CPU_compile_v587.json',PREP/'CPU_closure_v589.json',PREP/'CPU_controls_v590.log',
        PREP/'GPU_contract_v590.json',CODE/'inference_adk_qat_global_k16_probe.py',
        CODE/'inference_adk_qat_global_k16_closure.py',CODE/'test_inference_adk_qat_global_k16_closure.py',
        CODE/'inference_adk_qat_global_vo_closure.py',CODE/'test_inference_adk_qat_global_vo_closure.py']
    sources.update({str(path):sha(path) for path in added})
    for arch,gpu in [('sm120',0),('sm89',2)]:
        spec=dict(original,gpu=gpu,adapter=str(PREP),
            work=f'/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/global_k16_{arch}_v590',
            container=f'gemma-qat-global-k16-{arch}-v590',source_sha256=sources)
        specpath=PREP/f'{arch}_spec_v590.json';write(specpath,spec)
        job=read(old/f'{arch}_job_v577.json')
        local={path:digest for path,digest in sources.items() if Path(path).is_relative_to(ROOT)}
        runtime={path:digest for path,digest in sources.items() if path not in local}
        assert len(runtime)==2 and runtime==job['runtime_inputs_sha256']
        job.update(label=f'adk-e2b-qat-global-M64-K16-V512-{arch}-20261020-v590',
            command=[str(ROOT/'benchmarks/.venv/bin/python'),str(CODE/'inference_adk_qat_global_k16_probe.py'),
                '--spec',str(specpath),'--output','{output}'],
            source_sha256={**local,str(specpath):sha(specpath)},runtime_inputs_sha256=runtime,decision=policy)
        validate(job);write(PREP/f'{arch}_job_v590.json',job)
    cpu=read(old/'CPU_closure_job_v581.json')
    cpu_sources=dict(cpu['source_sha256'])
    for path,digest in cpu_sources.items():assert sha(path)==digest,path
    cpu_sources.update({path:digest for path,digest in sources.items() if Path(path).is_relative_to(ROOT)})
    for arch in ('sm120','sm89'):
        for kind in ('spec','job'):
            path=PREP/f'{arch}_{kind}_v590.json';cpu_sources[str(path)]=sha(path)
    cpu.update(label='adk-e2b-qat-global-M64-K16-V512-closure-CPU-20261020-v591',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(CODE/'inference_adk_qat_global_k16_closure.py'),'--output','{output}'],
        source_sha256=cpu_sources,decision='After both exactGPU590attempts terminate, retain both before independent original FP64/timing readout. '+policy)
    validate(cpu);write(PREP/'CPU_closure_job_v591.json',cpu)
    print(json.dumps(dict(passed=True,compile_source_pins=23,GPU_pins=len(local)+1,
        CPU_pins=len(cpu_sources),queued=False,UUIDs=[UUIDS[0],UUIDS[2]])))
