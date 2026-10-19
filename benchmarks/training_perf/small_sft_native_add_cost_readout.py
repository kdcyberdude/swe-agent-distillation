"""Close retained selective-add costs without projecting a model speedup."""
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT/'benchmarks/results/training_perf/small_sft70_20261016'
JOB = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/small-sft70-native-add-cost-GPU-20261018-v1'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(2**20): digest.update(block)
    return digest.hexdigest()


if __name__=='__main__':
    receipt = json.loads((JOB/'receipt.json').read_text())
    assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
    job = json.loads((JOB/'job.json').read_text())
    launch = json.loads((JOB/'launch.json').read_text())
    assert launch['job_sha256']==sha(JOB/'job.json') and launch['source_sha256']==job['source_sha256']
    assert all(sha(JOB/'sources'/v)==v for v in job['source_sha256'].values())
    metadata = json.loads((OUTPUT/'MLP-inputs/metadata.json').read_text())
    rows, evidence = [], {}
    for device in (0,2):
        for placement in ('native-inputs','left-compressed'):
            path = OUTPUT/f'native-add-cost-GPU-v1/gpu{device}-{placement}/result.json'
            report = json.loads(path.read_text())
            assert report['passed'] and report['GPU_UUID']==launch['uuids'][device]
            assert report['capability']==([12,0] if device==0 else [8,9])
            assert report['placement']==placement and report['input_sha256']==metadata['12288']['sha256']
            assert report['shape']==[1,32212,1536] and report['active_incoming_rows']==47
            assert report['library_sha256']==sha(OUTPUT/'compressed-pool-CPU-v1/build/compressed_pool.so')
            assert report['selector_library_sha256']==sha(OUTPUT/'native-add-pool-CPU-v1/selective.so')
            assert report['additions_per_sample']==16 and report['samples_per_case']==7
            assert report['physical_combined_peak_conservative_upper_bytes']<=8*2**30
            assert all(report['final'][k]==0 for k in ('live_bytes','live_allocations','cleanup_errors','rejected_allocations','last_CUDA_status'))
            counts = report['selector_counters']
            assert counts[3]==counts[4]==16 and counts[5]==counts[7]==0
            cases = report['cases']
            assert set(cases)=={'control_before','compressed','control_after'}
            assert all(set(v)=={'dense','sparse','mixed'} for v in cases.values())
            costs = {}
            for shape in ('dense','sparse','mixed'):
                costs[shape] = {}
                for row in cases.values():
                    value = row[shape]
                    assert value['native_bit_equal'] and value['relative_L2']<=.01 and value['peak_relative_error']<=.10
                for field in ('event_seconds','wall_seconds'):
                    assert all(len(v[shape][field])==7 and all(math.isfinite(x) and x>0 for x in v[shape][field]) for v in cases.values())
                    means = {k:statistics.mean(v[shape][field]) for k,v in cases.items()}
                    medians = {k:statistics.median(v[shape][field]) for k,v in cases.items()}
                    controls = ('control_before','control_after')
                    drift = max(abs(means[controls[0]]-means[controls[1]]),abs(medians[controls[0]]-medians[controls[1]]))
                    saving = min(*(means[k]-means['compressed'] for k in controls),
                                 *(medians[k]-medians['compressed'] for k in controls))
                    fractional = min(*(1-means['compressed']/means[k] for k in controls),
                                     *(1-medians['compressed']/medians[k] for k in controls))
                    costs[shape][field] = dict(means=means,medians=medians,drift=drift,
                        conservative_per_call_saving=saving,conservative_fractional_saving=fractional,
                        passes_1pct_and_drift=fractional>.01 and saving>drift)
            rows.append(dict(device=device,placement=placement,costs=costs,
                sparse_cost_passed=all(v['passes_1pct_and_drift'] for v in costs['sparse'].values())))
            evidence[str(path)] = sha(path)
    evidence.update({str(p):sha(p) for p in (JOB/'receipt.json',JOB/'job.json',JOB/'launch.json')})
    result = dict(passed=True,rows=rows,source_archives_verified=len(job['source_sha256']),
        wall_seconds=receipt['wall_seconds'],evidence_sha256=evidence,
        scope='Native-add primitive only, same represented BF16 inputs and original FP32/native-bit gates. Output-only and left-compressed input placements have separate controls and include native callback setup/removal/check overhead. Dense/mixed penalties and sparse gains are retained. Actual graph carry frequency and non-add observer overhead are unknown; no layer-count, model timing, quality or MFU extrapolation.')
    with (OUTPUT/'native_add_cost_closed_v1.json').open('x') as stream:
        stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
