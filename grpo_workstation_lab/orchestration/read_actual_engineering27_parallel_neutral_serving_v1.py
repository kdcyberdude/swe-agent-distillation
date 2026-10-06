"""Create-only readout of saved neutral probes; no HTTP or service changes."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys

R = Path(__file__).resolve().parents[2]
G = R / 'grpo_workstation_lab'
sys.path[:0] = [str(G / 'orchestration'), str(G / 'adapters')]
import launch_postupdate27_parallel_parent_v1 as frozen

REPORT = G / 'reports/actual_engineering27_parallel_neutral_serving_verified_v1.json'
EXPORT_SHA = 'fbe4a3c31644e3c1b6cf340b232b2637a6d09a43d03efc3efc51c6ba561ab83c'
require = frozen.require


def pin(path, pins):
    path = Path(path).resolve()
    require(path.is_relative_to(R), 'Only local proof artifacts permitted')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    relative = str(path.relative_to(R))
    require(relative not in pins or pins[relative] == digest, 'Proof changed during readout')
    pins[relative] = digest
    return digest


def neutral_body(model):
    return {'model': model, 'messages': [{'role': 'user', 'content': 'Return only the integer 2.'}],
        'max_tokens': 8, 'temperature': 1, 'top_p': 1, 'top_k': 0, 'min_p': 0,
        'n': 1, 'stream': False, 'seed': 2026100216, 'logprobs': True, 'top_logprobs': 0,
        'presence_penalty': 0, 'frequency_penalty': 0, 'repetition_penalty': 1,
        'return_token_ids': True, 'return_tokens_as_token_ids': True, 'include_reasoning': True}


def saved_group(label, candidate, probe_dir, export, owner, selected, pins):
    probe_dir = Path(probe_dir).resolve()
    require(probe_dir.parent == G / 'experiments', 'Original local probe directory required')
    probe = importlib.import_module('postupdate27_sync_probe_v2' if label == '5090'
        else 'postupdate27_4090_sync_probe_v1')
    actor_dir = probe.actor.ARTIFACT
    manifest_path, result_path = probe_dir / 'manifest.json', probe_dir / 'result.json'
    manifest, result = frozen.load(manifest_path), frozen.load(result_path)
    require(manifest.get('root_authorized_once') is True
        and Path(manifest['resource_request']['artifact_root']).resolve() == probe_dir
        and manifest['original_service_owner'] == owner
        and manifest['workers'] == selected['workers']
        and manifest['adapter_tensor_sha256'] == export['adapter_tensor_sha256'],
        'Probe original actor/worker/export binding differs')
    require(result.get('kind') == 'postupdate27_actual_adapter_sync_probe_v1'
        and result.get('status') == 'complete_all3PP_native_request_active_adapter_bytes_and_scores_verified'
        and result.get('adapter_loaded_and_selected_on_all3PP_verified') is True
        and result.get('adapter_tensor_sha256') == EXPORT_SHA and result.get('request_count') == 4
        and result.get('full_resident_adapter_equivalence_verified') is False
        and result.get('quality_or_learning_gain_claim') is False
        and set(result['receipt_sha256']) == {f'probe_{i}.json' for i in range(4)},
        'Complete honest four-request result required')
    frozen.parent.verify_pins(manifest['source_sha256'])
    for path in (manifest_path, result_path, probe_dir / 'parent_owned_v1.json',
            probe_dir / 'parent_admission_v1.json', actor_dir / 'manifest.json',
            actor_dir / 'parent_owned_v1.json', actor_dir / 'parent_admission_v1.json',
            actor_dir / 'server_config.json'):
        pin(path, pins)
    pins.update(manifest['source_sha256'])
    rows, requests, comparisons = [], [], 0
    for ordinal, model in enumerate((probe.controls.MODEL, probe.controls.ALIAS,
            probe.controls.MODEL, probe.controls.ALIAS)):
        path = probe_dir / f'probe_{ordinal}.json'
        require(pin(path, pins) == result['receipt_sha256'][path.name], 'Saved HTTP receipt changed')
        row = frozen.load(path)
        require(row['ordinal'] == ordinal and row['model'] == model
            and row['request'] == neutral_body(model), 'Exact neutral HTTP request differs')
        # Reuse only the original read-only join, never the probe HTTP runner.
        joined = probe.join(manifest, row['request'], row['response'])
        require(joined == row['joined'], 'Saved native/all-PP join differs on recheck')
        native = joined['native']
        require(native['status'] == 'complete_neutral_density'
            and native['raw_model_logprobs'] == native['sampling_logprobs']
            and native['sampled_token_count'] == len(native['generated_token_ids'])
            and 0 < native['sampled_token_count'] <= 8
            and all(math.isfinite(score) and score <= 0 for score in native['raw_model_logprobs']),
            'Complete finite neutral native scores required')
        require(len(joined['all_pp']) == 3
            and {link['pp_rank'] for link in joined['all_pp']} == {0, 1, 2}, 'All3 PP joins required')
        digest = hashlib.sha256(native['native_request_id'].encode()).hexdigest()
        terminals = [(path, frozen.load(path)) for path in (actor_dir / 'capture').glob('terminal-*.json')]
        terminal = [path for path, value in terminals if value.get('request_id') == row['response']['id']]
        require(len(terminal) == 1 and pin(terminal[0], pins) == joined['native_terminal_sha256'],
            'Exact saved native terminal required')
        last = next(worker for worker in manifest['workers'] if worker['pp_rank'] == 2)
        steps = list((actor_dir / 'capture').glob(f'worker-{last["pid"]}-{digest[:24]}-*.json'))
        require(len(steps) == native['sampled_token_count'], 'Every actual sampler step required')
        for path in steps:
            pin(path, pins)
        for link in joined['all_pp']:
            require(pin(link['before_path'], pins) == link['before_sha256']
                and pin(link['after_path'], pins) == link['after_sha256'], 'PP raw receipt changed')
            if ordinal in (1, 3):
                post = frozen.load(Path(link['after_path']))
                tensors = post['selected_resident_adapter_tensors']
                require(len(tensors) == 4 and len({t['source_name'] for t in tensors}) == 4
                    and all(t['byte_equal'] is True and t['B_scaling_folded'] ==
                        (2 if '.lora_B.weight' in t['source_name'] else None) for t in tensors),
                    'Four selected q/v A and alpha-scaled B byte comparisons required')
                comparisons += len(tensors)
        rows.append(row)
        requests.append({'ordinal': ordinal, 'model': model, 'external_request_id': native['external_request_id'],
            'native_request_id': native['native_request_id'], 'sampled_tokens': native['sampled_token_count'],
            'all3_PP_join_verified': True, 'raw_scores_finite': True})
    repeated = {model: rows[a]['response']['choices'] == rows[b]['response']['choices']
        for model, a, b in ((probe.controls.MODEL, 0, 2), (probe.controls.ALIAS, 1, 3))}
    require(repeated == result['repeatability'] and result['base_vs_candidate_choices_equal'] ==
        (rows[0]['response']['choices'] == rows[1]['response']['choices']), 'Saved comparison summary differs')
    for item in [*selected['workers'], {'pid': owner['main_pid']}]:
        pid = item['pid']
        for path in (actor_dir / 'imports').glob(f'*-{pid}*.json'):
            pin(path, pins)
        if 'pp_rank' in item:
            pin(actor_dir / 'resident' / f'resident-pp{item["pp_rank"]}-{pid}.json', pins)
    return {'hardware': label, 'probe_dir': str(probe_dir), 'original_actor_owner': owner,
        'request_count': 4, 'requests': requests, 'selected_A_B_comparison_instances': comparisons,
        'repeatability': repeated, 'base_vs_updated_choices_equal': result['base_vs_candidate_choices_equal']}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--probe-dir5090', type=Path)
    parser.add_argument('--probe-dir4090', type=Path)
    args = parser.parse_args(argv)
    if not args.execute:
        print(json.dumps({'status': 'default_dry_no_live_checks_no_write', 'report': str(REPORT),
            'requires_saved_complete_probes': True, 'HTTP_requests': 0, 'service_mutations': 0}))
        return
    require(args.probe_dir5090 and args.probe_dir4090, 'Both completed probe directories required')
    require(not REPORT.exists(), 'Refusing to replace a prior readout')
    entries, pins = frozen.sources_and_entries()
    export, export_pins = frozen.actual_export_gate(entries)
    require(export['adapter_tensor_sha256'] == EXPORT_SHA, 'Exact original exported adapter required')
    pins.update(export_pins)
    groups = []
    for (entry, candidate, _), directory in zip(entries, (args.probe_dir5090, args.probe_dir4090)):
        owner, selected = frozen.selected_snapshot(candidate)
        groups.append(saved_group(entry['hardware'], candidate, directory, export, owner, selected, pins))
        after_owner, after_selected = frozen.selected_snapshot(candidate)
        require(after_owner == owner and after_selected['workers'] == selected['workers'],
            'Original selected actor/worker identity changed during readout')
    require(sum(g['request_count'] for g in groups) == 8
        and sum(g['selected_A_B_comparison_instances'] for g in groups) == 48,
        'Exactly8 requests/48 selected adapter comparison instances required')
    pin(Path(__file__), pins)
    frozen.parent.verify_pins(pins)
    report = {'kind': 'actual_engineering27_parallel_neutral_serving_verified_v1',
        'utc': datetime.now(timezone.utc).isoformat(), 'actual_updated_adapter_neutral_serving_verified': True,
        'canonical_matched_policy_qualified': False, 'exported_adapter_sha256': EXPORT_SHA,
        'request_count': 8, 'selected_A_B_comparison_instances': 48, 'groups': groups,
        'all3_PP_selected_adapter_and_native_score_joins_verified_per_request': True,
        'all6_original_export_restore_gate_reused': True, 'HTTP_requests_sent_by_readout': 0,
        'service_or_lease_mutations': 0, 'optimizer_steps_by_readout': 0,
        'quality_or_learning_gain_claim': False, 'full_resident_adapter_equivalence_verified': False,
        'full_resident_weight_equivalence_verified': False, 'native_actor_learner_density_equivalence_verified': False,
        'scope': 'Eight saved neutral requests on two original live actors; selected q/v A and B(alpha/rank=2) bytes, immutable export/all6 restore and unchanged native HTTP joins. No quality or learner parity claim.',
        'source_and_raw_proofs': pins}
    with REPORT.open('x') as stream:
        json.dump(report, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status': 'actual_neutral_serving_verified', 'report': str(REPORT),
        'sha256': hashlib.sha256(REPORT.read_bytes()).hexdigest(), 'requests': 8,
        'selected_A_B_comparison_instances': 48, 'proof_count': len(pins),
        'canonical_matched_policy_qualified': False}))


if __name__ == '__main__':
    main()
