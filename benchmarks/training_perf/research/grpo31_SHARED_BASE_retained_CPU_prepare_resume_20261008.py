"""Small held preparation; actual semantic/numerical readout is root-queued later."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'grpo31-shared-BASE-first-decision-resume-20261008'
JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_SHARED_BASE_PP1_SUMMARY_first_decision_resume_20261008_v1'
ARTIFACT = ROOT / 'grpo_workstation_lab/experiments/RESUMHEADPP1SHAREDBASETR7OCT09A'
WORKER = HERE / 'grpo31_SHARED_BASE_retained_CPU_readout_resume_20261008.py'
READ_BYTES = 0


def require(value, message):
    if not value:
        raise ValueError(message)


def small(path):
    global READ_BYTES
    require(Path(path).stat().st_size <= 2 * 2**20, 'Only immutable small sources/metadata during preparation')
    data = Path(path).read_bytes(); READ_BYTES += len(data)
    require(READ_BYTES <= 8 * 2**20, 'Eight MiB preparation read cap')
    return data


def read(path):
    return json.loads(small(path))


def link(path):
    return {'path': str(Path(path).resolve()), 'sha256': hashlib.sha256(small(path)).hexdigest()}


def write(path, value):
    data = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    with path.open('xb') as stream:
        stream.write(data)
    return {'path': str(path), 'sha256': hashlib.sha256(data).hexdigest()}


def main():
    began = time.monotonic()
    require(sorted(os.sched_getaffinity(0)) == [45], 'CPU45 source-only preparation')
    compile(small(WORKER), str(WORKER), 'exec')
    spec = importlib.util.spec_from_file_location('held_shared_readout', WORKER)
    worker = importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)
    density, parity, _ = worker.pure_functions()
    prompt, tokens = [7], [9]
    prompt_sha = hashlib.sha256(json.dumps(prompt, separators=(',', ':')).encode()).hexdigest()
    behavior = {'position': 0, 'sampled_token_id': 9, 'native_request_id': 'fixture', 'prompt_sha256': prompt_sha}
    row = dict(position=0, selected_token_id=9, native_request_id='fixture', prompt_sha256=prompt_sha,
        prompt_token_count=1, prediction_position=0, density_basis=worker.BASIS, current_native_logprob=-1.,
        raw_logits_bytes_unchanged=True, raw_logits_sha256_before='opaque', raw_logits_sha256_after='opaque',
        sampler_logprobs_read_as_current=False, HTTP_behavior_read_as_current=False,
        forced_sampling_logprobs_used_as_current=False, trace_replay_enabled=False,
        policy_unchanged_single_update_required=True)
    require(density({'prompt': prompt, 'generated': tokens}, [behavior], [row], [dict(row)]) == [-1.], 'Original pure represented-input positive')
    failures = []
    for key, changed in [('selected_token_id', 8), ('prompt_sha256', 'changed'), ('raw_logits_sha256_after', 'changed')]:
        try:
            density({'prompt': prompt, 'generated': tokens}, [behavior], [dict(row, **{key: changed})], [dict(row)])
        except ValueError:
            failures.append(key)
        else:
            raise ValueError('Original density must reject wrong token/prompt/logit witness')
    require(parity([-1.], [-1.])['strict_selected_actions_pass']
        and not parity([-1.], [-1.2])['strict_selected_actions_pass'], 'Unchanged original mean.02/max.10 threshold positive/negative')
    gpu = read(JOB / 'job.json')
    sources = dict(gpu['source_sha256'])
    evidence = {name: link(path) for name, path in [
        ('GPU_job', JOB / 'job.json'), ('GPU_launch', JOB / 'launch.json'), ('GPU_receipt', JOB / 'receipt.json'),
        ('GPU_phase', JOB / 'worker/result.json'),
        ('root_cleanup', HERE / (PREFIX + '-owned-service-reconciliation-v1.json')),
        ('original_SUMMARY_operand', HERE / (PREFIX + '-original-SUMMARY-operand-v1.json'))]}
    require(evidence['GPU_phase']['sha256'] == 'cf6c6967025b835930e7c5d42524c2b4b4d15831893ac71e9d8a010fd25eba6b', 'Exact immutable shared-v1 C1 phase')
    operand = read(evidence['original_SUMMARY_operand']['path'])
    # Preserve the already frozen original raw PP3 capture hash; do not hash its payload here.
    sources[operand['original_HTTP_record']['path']] = operand['original_HTTP_record']['sha256']
    sources[operand['original_root_audit']['path']] = operand['original_root_audit']['sha256']
    for path in [WORKER, Path(__file__).resolve(), *[ARTIFACT / name for name in
        ['manifest.json', 'server_config.json', 'parent_owned_v1.json', 'parent_admission_v1.json',
            'current_model_stat_header_witness.json', 'owner-identity-capture-v1.json']],
        *list((ARTIFACT / 'capacity').glob('*.json')), *list((ARTIFACT / 'summary').glob('*.json')),
        *list((ARTIFACT / 'capture').glob('*.json')), *list((ARTIFACT / 'resident').glob('*.json')),
        *list((ARTIFACT / 'imports').glob('*.json'))]:
        item = link(path); sources[item['path']] = item['sha256']
    for item in evidence.values():
        sources[item['path']] = item['sha256']
    proof_path = HERE / (PREFIX + '-CPU-retained-readout-source-proof-v1.json')
    proof = write(proof_path, dict(schema='shared_BASE_retained_CPU_source_preparation_proof_v1',
        reader=link(WORKER), proof_source=link(Path(__file__).resolve()), compile=True,
        original_pure_functions_AST_unchanged=['verify_density_rows', 'parity', 'validate_resident', 'activation_nonce'],
        represented_input_fixture_positive=True, original_token_prompt_logit_negatives=failures,
        original_threshold_positive_negative=True, actual_retained_readout_executed=False,
        frozen_GPU_C1_retained=True, inherited_large_source_digests_not_rehashed=True,
        CPU={'affinity': [45], 'AS_limit_bytes': resource.getrlimit(resource.RLIMIT_AS)[0],
            'wall_seconds': time.monotonic()-began, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            'read_bytes': READ_BYTES}, GPU_HTTP_framework_service_container_calls=0))
    sources[proof['path']] = proof['sha256']
    label = 'grpo31_SHARED_BASE_PP1_retained_CPU_readout_resume_20261008_v1'
    prep = dict(schema='shared_BASE_retained_CPU_readout_preparation_v1', default_off=True, dispatch_admitted=False,
        reader=link(WORKER), CPU_job_label=label, evidence=evidence, CPU_source_proof=proof,
        resources={'CPU_threads': 1, 'math_threads': 1, 'RAM_GiB': 2, 'AS_RSS_bytes': 2*2**30,
            'worker_seconds': 110, 'queue_seconds': 120, 'GPU_HTTP_framework_calls': 0},
        density_limits={'mean_abs': .02, 'max_abs': .10},
        decision='Earn exact returned native/token/sampling/shared-owner diagnostic checks from immutable v1 witnesses; retain GPU C1 and separate exact successful root cleanup. Identify missing PP3/PP1 high-precision/full-policy and original whole-cycle evidence without new requests.',
        represented_input_scope={'capacity_tokens': 8, 'SUMMARY_tokens': 49, 'SUMMARY_original_seed': 2026092900,
            'SUMMARY_original_prompt_tokens': 30443, 'reference_reuse_only_same_autoregressive_prefix_and_selected_token': True},
        numerical_contract='Unchanged original selected CURRENT head/behavior density thresholds. Matched original PP3 scalar errors are diagnostics; full vocabulary/high-precision tensors are unavailable and cannot be replaced with HTTP outputs.',
        root_admission={'actual_AP_path': str(worker.ACTUAL), 'only_flag_changes': {'default_off': False, 'dispatch_admitted': True},
            'append_root_source_admission_and_exact_SHA_to_AP_sources': True, 'add_actual_AP_SHA_to_manifest_sources': True},
        qualification={'optimizer': False, 'K6': False, 'full_cycle': False, 'quality': False, 'performance': False},
        witness_inventory={'capture_JSONs': len(list((ARTIFACT/'capture').glob('*.json'))),
            'resident_JSONs': len(list((ARTIFACT/'resident').glob('*.json'))), 'full_logits_tensor_files_in_capture': 0},
        source_sha256=dict(sorted(sources.items())))
    prep_link = write(worker.PREP, prep)
    mf = dict(label=label, kind='cpu', gpus=[], cpu_threads=1, worker_threads=1, max_ram_gib=2,
        timeout_seconds=120, environment={}, default_off=True, dispatch_allowed=False, root_authorized_once=False,
        command=['/usr/bin/python3', str(WORKER), '--run', '--plan', str(worker.ACTUAL),
            '--output', str(HERE / (PREFIX+'-CPU-retained-readout-result-v1.json'))],
        decision=prep['decision'], source_sha256=dict(prep['source_sha256'], **{prep_link['path']:prep_link['sha256']}))
    mf_link = write(HERE / (PREFIX + '-CPU-retained-readout-manifest-preparation-v1.json'), mf)
    print(json.dumps({'preparation': prep_link, 'manifest_preparation': mf_link, 'proof': proof,
        'sources': len(prep['source_sha256']), 'manifest_sources': len(mf['source_sha256']), 'read_bytes': READ_BYTES}))


if __name__ == '__main__':
    main()
