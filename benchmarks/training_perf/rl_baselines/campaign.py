"""One-shot local coordination: qualify counters, queue five isolated runs, read curves."""
import argparse
import importlib.util
import json
from pathlib import Path
import time

from common import sha, write
from prepare import ARTIFACTS, HERE, ROOT, prepare
from readout import analyze, byte_window, plot, plot_devices

JOBS = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs'
PROBE = JOBS / 'rl-baseline-our-31b-qat-32k-r32-900s-collectorprobe-v5'
MODELS = [('llama3-2-3b', 'v5'), ('our-e2b', 'v6'), ('unsloth-e2b', 'v3'),
          ('gpt-oss-20b', 'v4'), ('our-31b-qat', 'v7')]


def qualify_probe():
    receipt = json.loads((PROBE / 'receipt.json').read_text())
    controller = json.loads((PROBE / 'worker/controller.json').read_text())
    if receipt.get('exit_code') != 0 or not controller['passed'] or not controller['closed']:
        raise ValueError('Six-GPU collector proof failed: '+str(controller))
    records = []
    hardware = Path(controller['byte_counters']['output'])
    for gpu in range(6):
        rank = PROBE / 'worker/consumer/run' / ('rank'+str(gpu))
        result = json.loads((rank / 'result.json').read_text())
        gate = json.loads((rank / 'gpt_attention_gate.json').read_text())
        if not all(case['passed'] and case['finite'] for case in gate['cases']):
            raise ValueError('Actual GPU inference-forward gate failed')
        data = [json.loads(line) for line in (hardware / ('gpu'+str(gpu)) / 'capture.jsonl').read_text().splitlines()]
        if not any(row.get('type')=='verified_owned_descendant'
                   and row['pid']==result['later_cuda_child_pid'] for row in data):
            raise ValueError('Later owned CUDA child was not observed and verified')
        # Trim startup/end edges of the30-second qualification, then verify
        # stable clocks, finalized actual bytes and >=99% interval coverage.
        bandwidth = byte_window(data, result['measurement_start']+1, result['measurement_end']-1)
        records.append(dict(gpu=gpu, actual_uuid=result['gpu_uuid'], byte_window=bandwidth,
                            inference_forward=gate['cases'],
                            verified_later_cuda_child_pid=result['later_cuda_child_pid']))
    write(ARTIFACTS / 'collector-v3-qualification.json', dict(passed=True, GPU_calls=6,
        job=str(PROBE), receipt_sha256=sha(PROBE / 'receipt.json'), devices=records,
        model_benchmark=False))
    print('Six-GPU collector and installed-native inference forward qualification passed.', flush=True)


def run(resume=False,jobs_file=ARTIFACTS / 'campaign-v3-jobs.json'):
    readout_file = jobs_file.with_name(jobs_file.stem.removesuffix('-jobs')+'-readout.json')
    if resume:
        directories = [Path(p) for p in json.loads(jobs_file.read_text())['jobs']]
    else:
        print('Waiting locally for the existing exclusive queue to complete the bounded collector proof.', flush=True)
        while not (PROBE / 'receipt.json').exists():
            time.sleep(5)
        qualify_probe()
        spec = importlib.util.spec_from_file_location('rl_campaign_queue', HERE.parent / 'gpu_queue.py')
        queue = importlib.util.module_from_spec(spec); spec.loader.exec_module(queue)
        directories = []
        for model, version in MODELS:
            directory = prepare(model, version)
            manifest = json.loads((directory / 'queue.json').read_text())
            job = queue.enqueue(ROOT / 'benchmarks/results/training_perf/gpu_queue', manifest)
            directories.append(job)
            print('Queued', manifest['label'], flush=True)
        write(jobs_file, dict(jobs=list(map(str, directories))))
    pending, reports, failures = set(map(str, directories)), [], []
    while pending:
        for name in list(pending):
            job = Path(name)
            if not (job / 'receipt.json').exists():
                continue
            try:
                report = analyze(job)
                reports.append(report)
                write(ARTIFACTS / (report['model']+'-curve.json'), report)
                plot_devices(report, ARTIFACTS / (report['model']+'-per-gpu.png'))
                print('Closed900-second measurement:', report['model'], flush=True)
            except Exception as error:
                failures.append(dict(job=name, error=type(error).__name__+': '+str(error)))
                print('Retained failed measurement:', job.name, str(error), flush=True)
            pending.remove(name)
            write(readout_file, dict(reports=reports, failures=failures,
                                                          remaining_jobs=sorted(pending)))
        time.sleep(5)
    if reports:
        plot(reports, ARTIFACTS / 'baseline-curves.png')
    if failures:
        raise RuntimeError('Some requested comparisons still require repair: '+str(failures))
    print('All five requested900-second six-GPU comparisons closed.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--jobs-file',type=Path,default=ARTIFACTS / 'campaign-v3-jobs.json')
    args = parser.parse_args()
    run(args.resume,args.jobs_file)
