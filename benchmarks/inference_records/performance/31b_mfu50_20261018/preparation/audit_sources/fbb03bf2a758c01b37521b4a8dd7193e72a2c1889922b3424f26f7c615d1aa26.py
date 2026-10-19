"""One native MTP4 engine: unchanged public-repeat gate, then120s real SWE."""
import argparse
import json
from pathlib import Path
import time

import inference_adk_31b_mtp_bootstrap as base
import inference_adk_31b_native_parallel as native
from telemetry import Sampler

NATIVE_CONFIGURE, NATIVE_SCREEN = base.configure, base.screen
SCHEDULER = 'inference_31b_mtp_history_budget.HistoryBudgetScheduler'
EXTENSION = 'inference_31b_mtp4_worker.FourDraftWorkerExtension'


def validate_runtime(rows, *, after):
    if len(rows) != 6 or {r['rank'] for r in rows} != set(range(6)):
        raise ValueError('Require all six actual pipeline ranks')
    for r in rows:
        if (r['runner_module'] != 'vllm.v1.worker.gpu.model_runner' or not r['embedding_hook_installed']
                or not r['standard_verifier_body_unmodified'] or not r['local_draft_config_hook_installed']
                or not r['four_draft_config_hook_installed']):
            raise ValueError('Native V2/local sharing/standard verifier differs')
        if r['rank'] != 5:
            if r['last_PP'] or r['speculator'] is not None or r['local_draft_config'] is not None:
                raise ValueError('Only the last PP rank may own the drafter')
            continue
        if (not r['last_PP'] or r['speculator'] != 'Gemma4Speculator' or r['method'] != 'mtp'
                or r['drafts'] != 4 or r['rejection_method'] != 'standard'
                or r['target_quantization'] != 'compressed-tensors' or r['target_dtype'] != 'torch.bfloat16'
                or r['draft_dtype'] != 'torch.bfloat16' or r['draft_quantization'] is not None):
            raise ValueError('Require the original QAT/BF16 target and native four-draft standard verification')
        if r['local_draft_config'] != dict(target_PP=6, draft_PP=1, draft_TP=1, draft_DP=1,
                actual_global_PP=6, actual_last_PP=True, forced_attention_backend='TRITON_ATTN',
                native_validation_not_bypassed=True):
            raise ValueError('Actual local draft configuration differs')
        e = r['embedding']
        if (not e['shared_native_target_embedding'] or e['target_embedding_shape'] != [262144, 5376]
                or e['draft_head_shape'] != [262144, 1024] or not e['assistant_own_output_head_preserved']
                or e['extra_embedding_weight_bytes'] != 0):
            raise ValueError('Native target sharing or original assistant head differs')
        donors = r['kv_sharing_targets']
        if len(donors) != 4 or any(not v or not v.endswith(f'.layers.{i}.self_attn.attn')
                for v, i in zip(donors, (58, 58, 58, 59), strict=True)):
            raise ValueError('Wrong native target KV donors')
        if after and any(r['observer_calls'][k] <= 0 for k in ('propose', 'verify')):
            raise ValueError('Native proposal and verification did not execute')


def configure(benchmark, spec, cache):
    previous = base.EXTENSION
    base.EXTENSION = EXTENSION
    try: NATIVE_CONFIGURE(benchmark, spec, cache)
    finally: base.EXTENSION = previous
    normalize, docker = benchmark.normalize, benchmark.docker_command
    def configured(config, prepared=None):
        value = normalize(config, prepared)
        extra = value['vllm_extra_args']
        index = extra.index('--speculative-config')+1
        native_config = json.loads(extra[index])
        assert native_config['num_speculative_tokens'] == 1
        native_config['num_speculative_tokens'] = 4
        extra[index] = json.dumps(native_config)
        extra += ['--scheduler-cls', SCHEDULER]
        return value
    def mounted(config, prepared, directory, name):
        command = docker(config, prepared, directory, name)
        (directory/'request_pipeline_mode.json').write_text(json.dumps(dict(phase='MTP4_public_canary', isolated=False)))
        return command
    benchmark.normalize, benchmark.docker_command = configured, mounted


def screen(selected, config, directory, worker, *, clock, spec):
    began = clock()
    canary = NATIVE_SCREEN(selected, config, directory, worker, clock=clock, spec=spec)
    (directory/'mtp_bootstrap/summary.json').write_text(json.dumps(canary, indent=2)+'\n')
    if not canary['initialization_and_native_MTP_proof_passed']:
        raise ValueError('Original public/repeat MTP gate failed; no actor workload admitted')
    folder = directory/'native_mtp4'
    folder.mkdir()
    def witness(name, reset):
        placement = base.post(config['port'], 'collective_rpc', dict(method='gemma31b_partition_witness', timeout=30))
        base.base.policy.verify_policy(placement['results'])
        base.base.partition.verify_placement(placement['results'], spec['pp_layer_partition'])
        runtime = base.post(config['port'], 'collective_rpc', dict(method='gemma31b_mtp_witness',
            timeout=30, kwargs=dict(reset=reset)))
        validate_runtime(runtime['results'], after=not reset)
        (folder/(name+'_placement.json')).write_text(json.dumps(placement, indent=2)+'\n')
        (folder/(name+'_runtime.json')).write_text(json.dumps(runtime, indent=2)+'\n')
        with base.urlopen(f'http://127.0.0.1:{config["port"]}/metrics', timeout=20) as response:
            raw = response.read().decode()
        metrics = base.parse_metrics(raw)
        preemptions = [v for k, v in metrics.items() if k.startswith('vllm:num_preemptions_total{')]
        if not preemptions or any(v != 0 for v in preemptions):
            raise ValueError('Raw preemptions must remain zero')
        (folder/(name+'.metrics.json')).write_text(json.dumps(dict(raw=raw, metrics=metrics), indent=2)+'\n')
    temporary = directory/'request_pipeline_mode.tmp'
    temporary.write_text(json.dumps(dict(phase='MTP4_native_ADK6', isolated=False)))
    temporary.replace(directory/'request_pipeline_mode.json')
    witness('before', True)
    result = native.campaign(selected, config, directory, worker, clock=clock)
    witness('after', False)
    end = clock()
    result.update(initialization_and_native_MTP_proof_passed=True, native_MTP4_runtime_verified=True,
        public_canary=canary, measured_minutes=(end-began)/60,
        native_measured_seconds=result['measured_end_monotonic']-result['measured_start_monotonic'],
        scope='One native MTP4 engine. Original8public-repeat canary gates precede120s native six-agent SWE. '
              'Legacy outer measured_minutes includes the canary; native start/end timestamps bind actor work. '
              'Four proposals use the original native verifier/weights/BF16/KV/local assistant. '
              'No600s/full1501/native task-quality/near32K qualification; draft/rejected work gets no useful FLOP credit.')
    (directory/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def run(args, spec):
    from gpu_queue import UUIDS
    previous = base.configure, base.screen, base.validate_runtime, base.EXTENSION
    base.configure, base.screen, base.validate_runtime, base.EXTENSION = configure, screen, validate_runtime, EXTENSION
    path = args.output.parent/'whole_job_boards.csv'
    sampler = Sampler(path, UUIDS)
    start = None
    try:
        base.base.first_samples(path, UUIDS)
        start = time.monotonic()
        return base.run(args, spec)
    finally:
        end = time.monotonic()
        try: tail = base.base.wait_for_board_tail(path, end, UUIDS)
        except Exception as error: tail = dict(failed=True, error=str(error))
        sampler.close()
        (args.output.parent/'whole_job_window.json').write_text(json.dumps(dict(
            start_monotonic=start, end_monotonic=end, board_tail=tail), indent=2)+'\n')
        base.configure, base.screen, base.validate_runtime, base.EXTENSION = previous


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args, json.loads(args.spec.read_text()))
