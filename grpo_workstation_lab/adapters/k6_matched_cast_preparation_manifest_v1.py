"""Pin the completed fresh actor93 group for read-only CPU preparation."""
import argparse
import hashlib
import json
from pathlib import Path

import k6_matched_cast_serial_input_binding_v1 as binding
import real5_matched_cast_group_entry_v1 as collector

ROOT, LAB = binding.ROOT, binding.LAB
sha = collector.controller.prior.sha256


def build(collection_parent, output):
    collection_parent, output = Path(collection_parent).resolve(), Path(output).resolve()
    binding.require(collection_parent == LAB / 'experiments' / collector.EXPERIMENT / 'capture_parent_manifest_v1.json'
        and LAB / 'experiments' in output.parents and not output.exists(),
        'actual fresh collection parent and new preparation manifest required')
    parent = json.loads(collection_parent.read_text())
    group = Path(parent['group_dir']).resolve()
    ledger_path = group / 'group_real5_v1.json'
    ledger = json.loads(ledger_path.read_text())
    episodes = binding.validate_group_shape(ledger, group, parent['original_service_owner'])
    collection_binding = group / 'collection_binding_matched_cast_v1.json'
    proof = LAB / 'experiments/BF16CONTEXT32KBACKWARD2/parent_actual_full_model_hash_v1.json'
    learner_record = LAB / 'reports/qat_recomputed_serial_update_v9_cpu_candidate.json'
    actor_record = LAB / 'reports/qatservicev93_matched_cast_CPU_candidate_v1.json'
    pins = {**json.loads(learner_record.read_text())['source_sha256'],
        **json.loads(actor_record.read_text())['source_sha256'], **parent['repository_source_sha256'],
        **{str((LAB / relative).relative_to(ROOT)): digest for relative, digest in parent['source_sha256'].items()}}
    files = {collection_parent, collection_binding, proof, learner_record, actor_record, Path(__file__),
        Path(binding.__file__), Path(binding.frozen.__file__), Path(binding.frozen.capture.__file__),
        Path(binding.frozen.recovery.__file__), Path(binding.frozen.recovery.previous.__file__),
        Path(binding.frozen.recovery.previous.previous.__file__), ledger_path,
        ROOT / 'benchmarks/resum_training.py', ROOT / 'data/snapshots/fastapi_14301.tgz',
        ROOT / 'benchmarks/task_ids.json', collector.launcher.ARTIFACT / 'server_config.json',
        collector.launcher.ARTIFACT / 'parent_owned_v1.json',
        collection_parent.parent / 'collector_admission_service_snapshot_v1.json'}
    filenames = ('result.json', 'server_config.json', 'training_calls.jsonl', 'context_requests.jsonl',
        'context_events.jsonl', 'trajectory.json', 'actual_http_calls.jsonl', 'actual_tokenizer_calls_v2.jsonl',
        'complete_capture_join_v2.json', 'actual_telemetry_proxy_binding_v2.json',
        'actual_telemetry_proxy_listener_v2.json', 'frozen_compactor_raw_calls.jsonl')
    for episode in episodes:
        directory = Path(episode['run_dir'])
        files.update(directory / name for name in filenames if (directory / name).exists())
        joined = json.loads((directory / 'complete_capture_join_v2.json').read_text())
        for link in binding.frozen.recovery.previous.joined_links(joined):
            source = Path(link['path'])
            binding.require(sha(source) == link['sha256'], 'actual completed join source changed')
            files.add(source)
    for name in ('imports', 'resident'):
        files.update((collector.launcher.ARTIFACT / name).glob('*.json'))
    for source in files:
        relative = str(source.relative_to(ROOT))
        digest = sha(source)
        binding.require(relative not in pins or pins[relative] == digest, 'immutable source drift')
        pins[relative] = digest
    for relative, digest in pins.items():
        binding.require(sha(ROOT / relative) == digest, 'frozen source drift')
    link = lambda path: {'path': str(path), 'sha256': pins[str(path.relative_to(ROOT))]}
    manifest = {'schema_version': 1, 'kind': 'real5_K6_matched_cast_serial_input_parent_manifest_v1',
        'root_preparation_authorized': True, 'optimizer_admission': False,
        'collection_parent_manifest': link(collection_parent), 'group_ledger': link(ledger_path),
        'collection_binding': link(collection_binding), 'checkpoint_full_hash_proof': link(proof),
        'source_sha256': pins}
    output.parent.mkdir(parents=True, exist_ok=True)
    collector.save_new(output, manifest)
    return {'manifest_path': str(output), 'manifest_sha256': sha(output),
        'source_pins': len(pins), 'optimizer_admission': False, 'CUDA_initialized': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collection-parent', type=Path, required=True)
    parser.add_argument('--output-manifest', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.collection_parent, args.output_manifest)))
