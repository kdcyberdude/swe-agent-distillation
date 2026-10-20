"""Prepare the original numerical/timing gate for the one full-value tile that compiled."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
CODE = ROOT/'benchmarks/training_perf'
PRIOR = HERE.parent/'global_attention_split_source_v570'
sys.path.insert(0,str(CODE))
from gpu_queue import validate


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,value):
    with path.open('x') as stream:
        stream.write(json.dumps(value,indent=2)+'\n')


def derive(source,target,replacements):
    original = source.read_text()
    text = original
    counts = []
    for before,after in replacements:
        count = text.count(before)
        assert count>0 and after not in text, before
        text = text.replace(before,after)
        counts.append(count)
    inverse = text
    for (before,after),count in reversed(list(zip(replacements,counts,strict=True))):
        assert inverse.count(after)==count
        inverse = inverse.replace(after,before)
    assert inverse==original
    compile(text,str(target),'exec')
    with target.open('x') as stream:
        stream.write(text)
    return dict(source=str(source),source_sha256=sha(source),target=str(target),target_sha256=sha(target),
        exact_inverse=True,replacements=[dict(before=a,after=b,count=n) for (a,b),n in zip(replacements,counts,strict=True)])


if __name__ == '__main__':
    gate = json.loads((HERE/'closed_compile.json').read_text())
    assert gate['passed'] and gate['all_shared_fits'] and gate['source_pins_verified']==17
    assert not gate['numerical_GPU_job_admitted']
    old_gate = """    gate = json.loads((directory / 'CPU_compile_v573.json').read_text())
    proof = json.loads((directory / 'source_derivation.json').read_text())
    assert gate['eligible_for_numerical_probe'] and not gate['CUDA_initialized']
    assert len(gate['rows']) == 4 and all(r['shared_fits'] for r in gate['rows'])"""
    new_gate = """    gate = json.loads((directory / 'closed_compile.json').read_text())
    proof = json.loads((directory / 'source_derivation.json').read_text())
    assert gate['passed'] and gate['all_shared_fits'] and gate['compile_completed']
    assert not gate['GPU_devices_requested'] and not gate['compiled_module_loaded']
    assert proof['entire_native_kernel_AST_unchanged'] and proof['replaced_AST_fields'] == 4
    assert len(gate['rows']) == 4 and all(r['shared_fits'] for r in gate['rows'])"""
    probe = CODE/'inference_adk_qat_global_full_probe.py'
    derivations = [derive(CODE/'inference_adk_qat_global_vo_probe.py',probe,[
        ('Original near32K/FP64 attention gate plus the isolated value-column split.',
         'Original near32K/FP64 attention gate plus one full-value M64/K16 host specialization.'),
        (old_gate,new_gate),('qat_global_vo_operation','qat_global_full_operation'),
        ('VO256=candidate()','FULL64=candidate()'),
        ('source-invertedM64/K16/V256x2.','full-valueM64/K16/V512.'),
        ('remain. New output partitions recompute full512QK/softmax; smaller key tiles ',
         'remain. All512output columns share oneQK/softmax tile; smaller key tiles ')])]
    closure = CODE/'inference_adk_qat_global_full_closure.py'
    derivations.append(derive(CODE/'inference_adk_qat_global_vo_closure.py',closure,[
        ('Independently close the two fixed near32K value-split operation attempts.',
         'Independently close the two fixed near32K full-value operation attempts.'),
        ('VO256','FULL64'),('global_attention_split_source_v570','global_attention_full_value_v502_cache'),
        ("f'{arch}_job_v577.json'","f'{arch}_job.json'"),
        ("f'{arch}_spec_v577.json'","f'{arch}_spec.json'"),
        ("f'runs_global_VO_{arch}_v577'","f'runs_global_full_{arch}_v502_cache'"),
        ("'e2b-vo-close-'","'e2b-full-close-'"),
        ('closed_audit_v579.json','closed_audit_v502_cache.json'),
        ('closed_operations_v579.json','closed_operations_v502_cache.json')]))
    tests = CODE/'test_inference_adk_qat_global_full_closure.py'
    derivations.append(derive(CODE/'test_inference_adk_qat_global_vo_closure.py',tests,[
        ('inference_adk_qat_global_vo_closure','inference_adk_qat_global_full_closure'),('VO256','FULL64')]))
    write(HERE/'GPU_source_derivation.json',dict(passed=True,derivations=derivations,
        scope='Exact byte inverses to the completed original near32K numerical/timing probe, final '
              'independent CPU closure and seven rejection regressions. New candidate label and '
              'closed-compile/native-kernel guard only; original FP64/native limits, all four cases, '
              'finite/own-graph word checks, ten samples and qualifiedM32 speed denominator remain.'))
    controls = subprocess.run([sys.executable,'-B',str(probe),'--cpu-controls'],capture_output=True,text=True,timeout=30)
    controls.check_returncode()
    source_controls = json.loads(controls.stdout)
    assert source_controls['passed'] and source_controls['original_FP64_and_native_limits_unchanged']
    write(HERE/'GPU_CPU_controls.json',source_controls)
    regression = subprocess.run([sys.executable,'-B','-m','unittest',tests.stem],cwd=CODE,
                                capture_output=True,text=True,timeout=30)
    (HERE/'closure_CPU_tests.log').write_text(regression.stdout+regression.stderr)
    regression.check_returncode()
    assert 'Ran 7 tests' in regression.stderr
    write(HERE/'closure_CPU_controls.json',dict(passed=True,tests=7,exit_code=0,log_sha256=sha(HERE/'closure_CPU_tests.log')))
    contract = dict(numerical='Unchanged original31485-token representedBF16 QKV, freshFP64/native limits, '
        'causal/page/NaN controls, full finite outputs and own graph/eager words. Full512output, no duplicateQK.',
        performance='QualifiedM32/candidate graph median>=1.10 in both8192-query shapes and both warm/256MiB-evicted '
        'cache states, ten samples each, perarchitecture, plus all four original numerical cases.',
        cost='One GPU0/SM120 and oneGPU2/SM89, each4CPU/24GiBqueue/22GiBDocker/12GiBdevice/380schild+20scleanup<=420s. '
        'No weights, actors, serving ports, GPU6 or automatic model successor.',
        closure='Prepared before admission: original51-pin CPU581closure logic with exact inverse and seven '
        'runtime-input/actual-container-import/numerical/timing rejection regressions. Retain both outcomes before '
        'fresh pinned-image CPUFP64 and medians. CPU1/8GiB/600s, two hidden-device6GiB/180s containers sequentially.',
        scope='Component only. No numerical fit alone, newMFU/power/bandwidth, task-quality or sustained promotion.')
    write(HERE/'GPU_contract.json',contract)
    original = json.loads((PRIOR/'sm120_spec_v577.json').read_text())
    sources = dict(original['source_sha256'])
    assert all(sha(Path(path))==digest for path,digest in sources.items())
    extra = [Path(__file__),probe,closure,tests,HERE/'generated_attention.py',HERE/'source_derivation.json',
        HERE/'closed_compile.json',HERE/'GPU_source_derivation.json',HERE/'GPU_CPU_controls.json',
        HERE/'closure_CPU_controls.json',HERE/'closure_CPU_tests.log',HERE/'GPU_contract.json']
    sources.update({str(path):sha(path) for path in extra})
    gpu_jobs = []
    for arch,gpu in [('sm120',0),('sm89',2)]:
        spec = dict(original,gpu=gpu,adapter=str(HERE),
            work=f'/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/global_full_{arch}_v502_cache',
            container=f'gemma-qat-global-full-{arch}-v502-cache',source_sha256=sources)
        specpath = HERE/f'{arch}_spec.json'
        write(specpath,spec)
        local = {path:digest for path,digest in sources.items() if Path(path).is_relative_to(ROOT)}
        runtime = {path:digest for path,digest in sources.items() if path not in local}
        assert len(runtime)==2
        job = dict(label=f'adk-e2b-qat-global-full-M64-K16-{arch}-20261019-v502-cache',kind='diagnostic',
            gpus=[gpu],cpu_threads=4,worker_threads=4,max_ram_gib=24,timeout_seconds=420,
            max_gpu_memory_mib={str(gpu):12288},
            command=[str(ROOT/'benchmarks/.venv/bin/python'),str(probe),'--spec',str(specpath),'--output','{output}'],
            source_sha256={**local,str(specpath):sha(specpath)},runtime_inputs_sha256=runtime,
            decision=contract['numerical']+' '+contract['performance']+' '+contract['cost']+' '+contract['scope'])
        validate(job)
        jobpath = HERE/f'{arch}_job.json'
        write(jobpath,job)
        gpu_jobs += [jobpath,specpath]
    pins = {path:digest for path,digest in sources.items() if Path(path).is_relative_to(ROOT)}
    pins.update({str(path):sha(path) for path in gpu_jobs})
    cpu = dict(label='adk-e2b-qat-global-full-closure-CPU-20261019-v502-cache',kind='cpu',gpus=[],
        cpu_threads=1,worker_threads=1,max_ram_gib=8,timeout_seconds=600,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(closure),'--output','{output}'],
        source_sha256=pins,decision=contract['closure']+' Register once after both exact GPU receipts terminal. '+contract['scope'])
    write(HERE/'CPU_closure_job.json',cpu)
    print(json.dumps(dict(prepared=True,GPU_pins=len(job['source_sha256']),CPU_pins=len(pins),CPU_rejection_tests=7,
        original_worker_inverse=True,queued_GPU_jobs=0)))
