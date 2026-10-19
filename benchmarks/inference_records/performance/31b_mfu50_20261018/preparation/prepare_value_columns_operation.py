"""Bounded actual31B native2D value-column screens, both GPU architectures."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from prepare_partition import ROOT,HERE,PERF,sha,save
from gpu_queue import validate


def prepare(admit):
    proof=HERE/'value_columns_installed_native_CPU_v3.json'
    checked=json.loads(proof.read_text());assert checked['returncode']==0
    for source,digest in checked['source_sha256'].items():assert sha(Path(source))==digest
    previous=json.loads((HERE/'actual_attention_operation_closed_audit_v2.json').read_text())
    assert previous['actual_input_operation_screen_qualified']
    baseline=json.loads((HERE/'actual_attention_operation_sm120_spec_v3.json').read_text())
    for source,digest in baseline['source_sha256'].items():assert sha(Path(source))==digest
    source=PERF/'inference_31b_value_columns_operation.py'
    paths=set(map(Path,baseline['source_sha256']))|{source,PERF/'inference_31b_value_columns.py',
        PERF/'test_inference_31b_value_columns.py',PERF/'test_inference_31b_value_columns_operation.py',
        HERE/'native_unified_attention_exact_source_CPU_v1.py',HERE/'probe_value_columns_native_CPU.py',
        Path(__file__).resolve(),HERE/'audit_value_columns_operation.py',proof}
    pins={str(p):sha(p) for p in paths}
    cpu=HERE/'value_columns_operation_CPU_v1.json'
    save(cpu,dict(passed=True,CPU_tests=8,installed_native_host_and_JIT_proof=str(proof),
        model_startups=0,GPU_devices=0,source_sha256=pins,
        prospective_gates=dict(FP64_RMS=.0078125,FP64_excessmax=.0625,
            ALL_BF16_words_identical_to_native=True,q1_q4_native_fallback=True,
            near32k_minimum_gain_all_eager_graph_warm_evicted=1.1)))
    jobs=[]
    for parts in (2,4):
        for gpu,arch in ((0,'sm120'),(2,'sm89')):
            spec=dict(baseline,gpu=gpu,value_parts=parts,
                work=f'/alex/gemma_swe_artifacts/31b_mfu50_20261018/value_columns{parts}_{arch}_v1',
                container=f'gemma31b-value-columns{parts}-{arch}-v1',source_sha256=pins)
            path=HERE/f'value_columns{parts}_{arch}_spec_v1.json';save(path,spec)
            decision=(f'One bounded actual31B native2D attention value-column screen:parts{parts}/{arch}. '
                'Same retained firstglobal5 BF16 postnorm/RoPE Q/K/V and31489KV prefix, serving '
                'B,H,N,2D interleaved views/page32 and actual native K/V descale arguments. '
                'Native2D full512QK/BLOCK_M16/KV tile loop/FP32 softmax/order/causal masks stay; '
                'partition independent V/output columns across gridZ2/4 with disjoint stores. '
                'Source AST inverse restores complete original; native JIT object, registry, cache '
                'key and global bindings unchanged. Fresh derived JIT source/key, no binary/hashalias. '
                'Eight CPU tests and actual native host kwargs/launch/JIT clone proof pass; CPU only '
                'does not prove GPU numerical correctness. Require ALL BF16 output words exact '
                'to original native in all10cases before timing; unchanged FP64 RMS<=.0078125/'
                'excessmax<=.0625, exactq1-4fallback, eager/graph, NaN unused slots, servingstrides/'
                'scales, pageboundaries18/32/33/257/8193 and31489 q1-5. First failed operation '
                'stops this variant and retains partial tensors/route/source/exception. Ten '
                'alternating warm/256MiBevicted timings only after gates. Require near32K gain '
                '>=1.1 in allfour timing modes on botharchitectures before any model proposal. '
                'Expected25-90s/450outer/oneexplicitGPU0or2UUID/4CPU24GiBhost/Docker4CPU22GiB/'
                '1GiBplanning/16GiBfloor/existinginputs/no weights/downloads/cleanup/GPU6. '
                'Queue admission/completion/failure only; local filesystem completionevents. '
                'No model admission, fullquality/nativeSWE/useful32K/600s/all10>50/whole-job claim.')
            job=dict(label=f'adk-31b-value-columns{parts}-{arch}-20261019-v1',kind='diagnostic',gpus=[gpu],
                cpu_threads=4,worker_threads=1,max_ram_gib=24,timeout_seconds=450,
                command=[str(ROOT/'benchmarks/.venv/bin/python'),str(source),'--spec',str(path),'--output','{output}'],
                source_sha256={p:h for p,h in pins.items() if Path(p).is_relative_to(ROOT)}|{str(p):sha(p) for p in (cpu,path)},decision=decision)
            validate(job);manifest=HERE/f'value_columns{parts}_{arch}_job_v1.json';save(manifest,job);jobs.append(manifest)
    if admit:
        state=json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        assert not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        assert shutil.disk_usage('/alex/gemma_swe_artifacts').free>=16*2**30
        save(HERE/'value_columns_operation_queue_admission_v1.json',state)
        for path in jobs:subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(path)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,CPU_tests=8,jobs=len(jobs))))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true')
    prepare(parser.parse_args().admit)
