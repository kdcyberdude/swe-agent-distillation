"""One frozen full-corpus FP32-target-head/MTP2/memory96 qualification."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from inference_adk_qat_head_startup import OVERRIDES, readback, sha

WORKER = 'inference_adk_qat_head_startup_worker.HeadStartupWorkerExtension'
ORIGINAL_WORKER = 'inference_adk_qat_mtp_query5_worker.MtpQuery5WorkerExtension'


def invert_config(config, before):
    config = deepcopy(config)
    flags = config['vllm_extra_args']
    if flags.count('--hf-overrides') != 1 or flags.count('--worker-extension-cls') != 1:
        raise ValueError('Require one native override and one startup observer')
    index = flags.index('--hf-overrides')
    if json.loads(flags[index+1]) != OVERRIDES or config['gpu_memory_utilization'] != .96:
        raise ValueError('Require native root/text FP32 target head and memory96')
    del flags[index:index+2]
    index = flags.index('--worker-extension-cls')+1
    if flags[index] != WORKER:
        raise ValueError('Wrong startup observer')
    flags[index] = ORIGINAL_WORKER
    for key in ('gpu_memory_utilization', 'port', 'compaction_state_dir'):
        config[key] = before[key]
    if config != before:
        raise ValueError('Undeclared native serving configuration change')
    return config


def validate(spec):
    from inference_adk_qat_mtp2_quality_v2 import validate as original_validate
    baseline = spec['head_quality_baseline']
    if sha(baseline['spec']) != baseline['spec_sha256']:
        raise ValueError('Frozen MTP2 baseline changed')
    before = json.loads(Path(baseline['spec']).read_text())
    for key in before:
        if key not in ('prepared', 'prepared_sources_sha256', 'records', 'user_policy') and spec[key] != before[key]:
            raise ValueError('Original frozen quality/serving contract changed: '+key)
    config = json.loads((Path(spec['prepared'])/'run-config.json').read_text())
    old = Path(baseline['config'])
    if sha(old) != before['prepared_sources_sha256']['run-config.json']:
        raise ValueError('Frozen native server configuration changed')
    invert_config(config, json.loads(old.read_text()))
    expected = dict(before['prepared_sources_sha256'])
    expected['run-config.json'] = sha(Path(spec['prepared'])/'run-config.json')
    for name in ('inference_adk_qat_head_startup.py', 'inference_adk_qat_head_startup_worker.py'):
        expected[name] = sha(Path(__file__).with_name(name))
    if spec['prepared_sources_sha256'] != expected:
        raise ValueError('Undeclared prepared source change')
    for item in spec['head_qualification'].values():
        if sha(item['path']) != item['sha256']:
            raise ValueError('Head qualification evidence changed')
        proof = json.loads(Path(item['path']).read_text())
        if proof.get('passed') is not True:
            raise ValueError('Head qualification evidence failed')
    proof = json.loads(Path(spec['head_qualification']['joint']['path']).read_text())
    if (proof.get('native_target_FP32_head_joint_witness_qualified') is not True
            or proof.get('APC_cold_and_cached_witness_verified') is not True
            or proof.get('all20responses_and_original_native_M32_output_stop_comparisons_passed') is not True):
        raise ValueError('Require matching actual FP32-head/MTP2 witnesses on both architectures')
    numerical = json.loads(Path(spec['head_qualification']['numerical']['path']).read_text())
    if numerical.get('independent_audit_complete') is not True or numerical.get('numerical_candidate_passed') is not True:
        raise ValueError('Require independent original FP64/finite/no-worse numerical gates')
    original_validate(spec)


def native_log(spec, directory):
    actual = json.loads((directory/'server_config.json').read_text())
    source = directory/'tmp'/Path(actual['native_server_log_path']).name
    try:
        return source.read_bytes()
    except PermissionError:
        return subprocess.check_output(['docker','run','--rm','--pull=never','--runtime=runc',
            '--network=none','--read-only','--cap-drop=ALL','--cpus=1','--memory=128m','--pids-limit=32',
            '-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void',
            '--mount',f'type=bind,src={source},dst=/native,readonly',
            '--entrypoint=/bin/cat',spec['image_id'],'/native'], timeout=30)


def observe(spec, config, directory):
    from inference_adk_qat_quality_apc import observe as original_observe
    metrics = directory/'performance'; metrics.mkdir(exist_ok=True)
    payload = native_log(spec, directory)
    with (metrics/'head_native_startup.log').open('xb') as stream:
        stream.write(payload)
    proof = readback(payload.decode(), spec['prepared_sources_sha256']['inference_adk_qat_head_startup.py'])
    with (metrics/'head_startup_readback.json').open('x') as stream:
        stream.write(json.dumps(proof, indent=2)+'\n')
    return original_observe(spec, config, directory)


def worker(args):
    from inference_adk_qat_run import run
    spec = json.loads(args.spec.read_text())
    assert shutil.disk_usage('/alex/gemma_swe_artifacts').free >= 24*2**30
    validate(spec)
    run(args, functional_campaign=lambda config, directory: observe(spec, config, directory))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.worker:
        worker(args)
    else:
        from gpu_queue import UUIDS
        from inference_adk_quality_energy import measure
        if os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') != UUIDS:
            raise ValueError('Require exclusive queue allocation of physical GPUs0-5')
        command = [sys.executable, '-B', str(Path(__file__).resolve()), '--worker',
                   '--spec', str(args.spec), '--output', str(args.output)]
        measure(lambda: subprocess.run(command, check=True), args.output.parent/'whole_job_energy', UUIDS)
