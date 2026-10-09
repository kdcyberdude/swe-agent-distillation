"""Fix genuine first SUMMARY operand and held one-owner PP1 decision before GPU use."""
import argparse
import hashlib
import json
from pathlib import Path

import grpo31_SHARED_BASE_first_decision_resume_20261008 as worker

HERE = worker.HERE
ROOT = HERE.parents[2]
OLD = 'grpo31-TRAIN7-independent-epoch0-resume-20261008'
AUDIT = HERE / (OLD + '-readout-audit-result-v2.json')
PREFIX1 = HERE / (OLD + '-typed-prefix1-result-v1.json')
SOURCE = ROOT / 'grpo_workstation_lab/experiments/GRPO31TRAIN7FASTAPI13786E0OCT08AATTEMPT0/group/attempt_00_seed_2026092900/actual_http_calls.jsonl'


def link(path): return dict(path=str(path.resolve()), sha256=worker.sha(path))


def write(path, value):
    with path.open('x') as stream: json.dump(value, stream, indent=2, sort_keys=True); stream.write('\n')
    return link(path)


def prepare():
    if worker.sha(AUDIT) != '0ecb73c5c5ae1624595800825f0d784bda17b87a44a86518e9dccb62c06837e7' or worker.sha(PREFIX1) != '2c25972a02a29be420722d7d0d78c28f005ab15f2fa27a7cfdcbfe5320adce73':
        raise ValueError('Exact original completed audit and earned prefix1 required')
    audit = json.loads(AUDIT.read_text())
    owner = audit['binding']['summary']['original_service_owner']
    with SOURCE.open() as stream:
        for line_index, line in enumerate(stream):
            record = json.loads(line)
            if record['request_kind'] == 'frozen_compactor': break
        else: raise ValueError('Genuine first original SUMMARY required')
    if not (line_index == record['ordinal'] == 13 and record['method'] == 'POST' and record['http_status'] == 200
        and record['summary_main_pid'] == owner['main_pid'] and record['summary_main_start_ticks'] == owner['main_start_ticks']
        and record['summary_invocation_id'] == owner['invocation_id']
        and record['summary_server_config_sha256'] == audit['binding']['summary']['server_config_sha256']):
        raise ValueError('First original SUMMARY source/PP3 owner lineage differs')
    response = json.loads(record['response_body_utf8']); body = json.loads(record['request_body_utf8'])
    if (hashlib.sha256(record['request_body_utf8'].encode()).hexdigest() != record['request_body_sha256']
        or hashlib.sha256(record['response_body_utf8'].encode()).hexdigest() != record['response_body_sha256']
        or len(response['prompt_token_ids']) != 30443 or body['max_tokens'] != 2048):
        raise ValueError('Actual original represented SUMMARY operand required')
    operand = write(worker.OPERAND, dict(schema='grpo31_fixed_first_actual_TRAIN7_SUMMARY_operand_v1',
        selection='First original frozen_compactor HTTP by original request order; fixed before any candidate outcomes.',
        original_HTTP_record=dict(**link(SOURCE), zero_based_line_index=line_index, ordinal=record['ordinal']),
        original_root_audit=link(AUDIT), earned_prefix1=link(PREFIX1), original_PP3_physical_owner=owner,
        request_body_utf8=record['request_body_utf8'], request_body_sha256=record['request_body_sha256'],
        original_response_body_sha256=record['response_body_sha256'], baseline_prompt_token_ids=response['prompt_token_ids'],
        baseline_generated_token_ids=response['choices'][0]['token_ids'],
        baseline_original_behavior_logprobs=[row['logprob'] for row in response['choices'][0]['logprobs']['content']],
        original_rendered_memory_max_tokens=8192, original_combined_token_ceiling=32768,
        baseline_not_candidate_outcome=True, SUMMARY_density_or_quality_qualified=False))
    template = worker.service.build('actor', 'RESUMHEADPP1SHAREDBASETR7OCT09A', 8091, False)
    if Path(template['resource_request']['artifact_root']).exists() or worker.service.private_tmp(template['id']).exists():
        raise ValueError('Fresh standalone BASE artifact and privateTMP required')
    service_template = write(worker.TEMPLATE, template)
    original = json.loads((HERE / (OLD + '-admitted-plan-v3.json')).read_text())
    sources = dict(original['source_sha256'])
    for path in (Path(__file__).resolve(), Path(worker.__file__).resolve(), Path(worker.original.__file__).resolve(),
        worker.OPERAND, worker.TEMPLATE, AUDIT, PREFIX1, SOURCE, HERE / (OLD + '-typed-prefix1-admitted-plan-v1.json')):
        sources[str(path)] = worker.sha(path)
    plan = dict(schema='grpo31_shared_BASE_first_decision_held_preparation_v1',
        default_off=True, dispatch_admitted=False, optimizer_admission=False, quality_admission=False,
        original_SUMMARY_operand=operand, service_template=service_template,
        shared_role_contract=dict(kind=worker.KIND, roles=['ACTING_capacity_only', 'frozen_compactor'],
            one_real_physical_owner_required=True, frozen_zero_adapter_BASE_only=True,
            original_distinct_owner_validator_unchanged=True, original_collector_binding_eligible=False,
            actual_owner_must_be_observed_not_fabricated=True, SUMMARY_density_qualified=False),
        source_sha256=dict(sorted(sources.items())),
        decision='Determine whether original PP1 immutable BASE can serve a genuine original SUMMARY within the32k ceiling and original full32760+8 capacity on one real owner. Subsequent role numerical and whole-cycle qualification remain pending.',
        resources=dict(GPUs=[5], max_GPU_memory_mib=30000, CPU_threads=9, RAM_gib=68,
            service_CPUs=8, service_RAM_gib=64, controller_AS_bytes=2**30,
            setup_seconds=220, capacity_seconds=50, SUMMARY_seconds=180, owned_cleanup_seconds=45,
            expected_phase_ceiling_seconds=495, hard_service_seconds=3300, hard_stop_seconds=30,
            controller_seconds=3500, queue_seconds=3600,
            unresolved_owner_requires_original_no_signal_drain_before_lease_release=True),
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(Path(worker.__file__).resolve()),
            '--run', '--plan', str(worker.ACTUAL), '--output', '{output}'])
    preparation = write(worker.PREPARATION, plan)
    manifest = dict(label='grpo31_SHARED_BASE_PP1_SUMMARY_first_decision_resume_20261008_v1', kind='diagnostic',
        gpus=[5], cpu_threads=9, max_ram_gib=68, max_gpu_memory_mib={'5': 30000},
        timeout_seconds=3600, diagnostic_timing=True, command=plan['command'], environment={},
        source_sha256={**plan['source_sha256'], preparation['path']:preparation['sha256']},
        default_off=True, dispatch_allowed=False, root_authorized_once=False, decision=plan['decision'])
    mf = write(HERE / (worker.PREFIX + '-manifest-preparation-v1.json'), manifest)
    return dict(preparation=preparation, manifest_preparation=mf, original_operand=operand,
        original32k_PP1_template=service_template, GPU_calls=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--prepare',action='store_true');args=parser.parse_args()
    if args.prepare: print(json.dumps(prepare())); return
    print('DEFAULT_OFF')


if __name__ == '__main__': main()
