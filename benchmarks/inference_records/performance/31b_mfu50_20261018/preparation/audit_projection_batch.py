"""Close a native-only projection diagnostic; never infer model or32K qualification."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy

ROOT=Path(__file__).resolve().parents[5];HERE=Path(__file__).resolve().parent
KEYS=('15','15-o','35','35-o','55','55-o');BATCHES=(1,2,6,16,24,32,64,2048,8192)


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def summarize(result,expected_uuid):
    cases=result['cases']
    expected={(key,batch) for key in KEYS for batch in BATCHES}
    observed={(row['key'],row['batch']) for row in cases}
    if (not result['completed'] or result['GPU_UUID']!=expected_uuid or len(cases)!=len(expected)
            or observed!=expected or not all(row['repeat_stable'] for row in cases)
            or result['model_quality_qualified'] or result['useful_32K_MFU_qualified']):
        raise ValueError('Incomplete, unstable, duplicate, wrong-device or overclaimed diagnostic')
    peak={(12,0):209.5,(8,9):165.2}[tuple(result['capability'])]
    for row in cases:
        if not (row['median_GPU_ms']>0 and row['output_N']==5376 and
                row['input_K'] in (8192,16384,21504)):
            raise ValueError('Invalid operation timing/shape')
    return dict(completed=True,geometry_changes=[dict(key=r['key'],batch=r['batch'],
        first_row_mismatches=r['first_row_mismatches'],intra_batch_mismatches=r['intra_batch_mismatches'])
        for r in cases if r['all_rows_mismatches_to_M1']],
        historical_native_gate_failed_keys=sorted({r['key'] for r in cases if not r['historical_native_gate_passed']}),
        operation_rates=[dict(key=r['key'],batch=r['batch'],GPU_ms=r['median_GPU_ms'],
            useful_dense_equivalent_TFLOPs_s=2*r['batch']*r['input_K']*r['output_N']/r['median_GPU_ms']/1e9,
            operation_only_BF16_reference_peak_pct=100*2*r['batch']*r['input_K']*r['output_N']/r['median_GPU_ms']/1e9/peak)
            for r in cases],
        full_model_quality_qualified=False,useful_32K_MFU_qualified=False,
        scope='Native operation geometry/rate evidence only. Synthetic repeated M1 rows; no real request-batch or whole-model throughput credit.')


def audit(gpu):
    import torch
    from safetensors.torch import load_file
    spec_path=HERE/f'projection_batch_gpu{gpu}_spec_v1.json';spec=json.loads(spec_path.read_text())
    job=ROOT/f'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-native-projection-batch-gpu{gpu}-20261018-v1'
    receipt=json.loads((job/'receipt.json').read_text());manifest=json.loads((job/'job.json').read_text())
    for source,digest in manifest['source_sha256'].items():
        if sha(job/'sources'/digest)!=digest:raise ValueError('Archived source missing or changed')
    destination=HERE/f'projection_batch_gpu{gpu}_closed_audit_v1.json'
    report=dict(closed=True,receipt=receipt,completed=False,full_model_quality_qualified=False,useful_32K_MFU_qualified=False)
    if receipt['exit_code']==0:
        work=Path(spec['work']);result=json.loads((work/'results/result.json').read_text())
        if sha(work/'results/samples.safetensors')!=result['samples_sha256']:raise ValueError('Sample tensor changed')
        samples=load_file(work/'results/samples.safetensors');report.update(summarize(result,spec['gpu_uuid']))
        by_case={(r['key'],r['batch']):r for r in result['cases']}
        for key in KEYS:
            for batch in BATCHES:
                name=key+f'.M{batch}';selected=samples[name+'.outputs'];base=samples[key+'.M1']
                first_mismatches=int((selected[:1]!=base).sum())
                if first_mismatches!=by_case[key,batch]['first_row_mismatches']:raise ValueError('First-row geometry evidence disagrees')
                if not torch.isfinite(selected).all():raise ValueError('Nonfinite sampled output')
        report['independently_checked_scope']='Every retained first row and finite sampled rows; all-row repeat/count witnesses are worker-source-pinned, not independently reconstructed from unretained rows.'
        report['source_sha256']={str(work/'results/result.json'):sha(work/'results/result.json'),str(spec_path):sha(spec_path)}
    retain=runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain']
    target=HERE.parent/f'projection_batch_gpu{gpu}_v1';retain(job,target/'queue')
    work=Path(spec['work'])
    if work.exists():retain(work,target/'run')
    destination.write_text(json.dumps(report,indent=2)+'\n');print(destination)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--gpu',type=int,choices=(2,5),required=True)
    audit(parser.parse_args().gpu)
