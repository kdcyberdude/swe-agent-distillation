"""Queue only the qualified four-column kernel on native paired geometry."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from prepare_partition import ROOT,HERE,PERF,sha,save
from gpu_queue import validate


def prepare(admit):
    closed=HERE/'value_columns_operation_closed_audit_v1.json'
    assert 4 in json.loads(closed.read_text())['parts_qualified_for_bounded_model_proposal']
    proof=HERE/'value_pairs_installed_native_CPU_v1.json'
    cpu=json.loads(proof.read_text());assert cpu['returncode']==0
    for path,digest in cpu['source_sha256'].items():assert sha(Path(path))==digest
    baseline=json.loads((HERE/'value_columns4_sm120_spec_v1.json').read_text())
    for path,digest in baseline['source_sha256'].items():assert sha(Path(path))==digest
    source=PERF/'inference_31b_value_pairs_operation.py'
    files=set(map(Path,baseline['source_sha256']))|{closed,proof,source,PERF/'inference_31b_value_columns_pairs.py',
        PERF/'test_inference_31b_value_columns_pairs.py',HERE/'probe_value_pairs_native_CPU.py',
        HERE/'native_triton_backend_actual_tokens_CPU_v1.json',HERE/'audit_value_pairs_operation.py',Path(__file__).resolve()}
    pins={str(p):sha(p) for p in files};jobs=[]
    for gpu,arch in ((0,'sm120'),(2,'sm89')):
        spec=dict(baseline,gpu=gpu,value_parts=4,work=f'/alex/gemma_swe_artifacts/31b_mfu50_20261018/value_pairs_{arch}_v1',
            container=f'gemma31b-value-pairs-{arch}-v1',source_sha256=pins)
        path=HERE/f'value_pairs_{arch}_spec_v1.json';save(path,spec)
        decision=(f'One bounded native paired five-query decode operation on{arch}. Existing singleton '
            'four-column kernel is byte-exact on both architectures and1.20-1.27x faster. Broaden '
            'host selector only to one/two complete five-query groups, with native partial/q1/'
            'three-request fallback. Same exact native kernel source/cache key, QK/KV-loop/softmax '
            'and FP32 accumulation; V/output columns only split4ways. CPU source-inverse selector '
            'test and actual installed native host kwargs/fallback/launch proof pass. CPU reconstructs '
            'all original valid BF16 words and independent page-table ranges/NaNunused/guard slots. '
            'Installed actual backend slices query/output to num_actual_tokens, including graphpadding. '
            'Eight cases from retained real31B BF16 prefixes:18/33,33/257,8193/31489,31489/8193,'
            '31489/31489 q5/q5 plus mixedq5/q3,q3/q5 andq1/q1fallback. Preserve B,H,N,2D strides '
            'and expanded native scales, causal masks, graph/eager and output guards. Require ALL '
            'BF16 words equal native and original FP64 RMS<=.0078125/excessmax<=.0625 before '
            'ten alternating warm/256MiBevicted timings. First failed gate stops variant and retains '
            'partial outputs. Both-31489 q5/q5 requires>=1.1x in allfour timing modes on both '
            'architectures before model proposal. No model/fullquality/nativeSWE/600/all10>50claim. '
            'Expected25-90s/450outer/oneexplicitGPU0or2UUID/4CPU24GiBhost/Docker4CPU22GiB/'
            '1GiBplanning/16GiBfloor/existinginputs/no weights/downloads/cleanup/GPU6. '
            'Queue admission/completion/failure only, local completionevents.')
        job=dict(label=f'adk-31b-value-pairs-{arch}-20261019-v1',kind='diagnostic',gpus=[gpu],cpu_threads=4,
            worker_threads=1,max_ram_gib=24,timeout_seconds=450,
            command=[str(ROOT/'benchmarks/.venv/bin/python'),str(source),'--spec',str(path),'--output','{output}'],
            source_sha256={p:h for p,h in pins.items() if Path(p).is_relative_to(ROOT)}|{str(path):sha(path)},decision=decision)
        validate(job);manifest=HERE/f'value_pairs_{arch}_job_v1.json';save(manifest,job);jobs.append(manifest)
    if admit:
        state=json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        assert not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        assert shutil.disk_usage('/alex/gemma_swe_artifacts').free>=16*2**30
        save(HERE/'value_pairs_operation_queue_admission_v1.json',state)
        for path in jobs:subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(path)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,jobs=len(jobs))))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true')
    prepare(parser.parse_args().admit)
