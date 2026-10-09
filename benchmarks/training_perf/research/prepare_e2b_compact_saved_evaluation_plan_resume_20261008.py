"""Create-only default-off saved-adapter evaluation plan; no Torch imports."""
import hashlib
import importlib.util
import json
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent


def main():
    entry = HERE / 'e2b_compact_saved_quality_resume_20261008.py'
    spec = importlib.util.spec_from_file_location('_saved_entry_preparation', entry)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sha = module.sha
    decision = HERE / 'e2b-compact-sft-resume-20261008-quality-uncertainty-decision-v1.json'
    evidence = json.loads(decision.read_text())
    old = json.loads((HERE / 'e2b-compact-sft-resume-20261008-preparation-v1.json').read_text())
    sft = ROOT / 'benchmarks/training_perf/sft.py'
    inputs = ROOT / 'benchmarks/results/training_perf/inputs/sft_e2b_8k_varying_v1.json'
    combined = HERE / 'e2b-compact-saved-quality-resume-20261008-combined66-v1.json'
    fresh = HERE / 'e2b-compact-saved-quality-resume-20261008-fresh22-v1.json'
    original = HERE / 'sft-quality-preparation-v1/sft_quality_holdout44_v1.json'
    paths = [entry, Path(__file__), sft, inputs, combined, fresh, original, decision,
             HERE / 'e2b-compact-saved-quality-resume-20261008-fixture-proof-v1.json',
             HERE / 'prepare_e2b_compact_saved_quality_resume_20261008.py', HERE / 'sft_quality_nll_v1.py']
    paths += [ROOT / relative for relative in ('benchmarks/training_perf/varying_input.py',
              'benchmarks/training_perf/energy.py', 'benchmarks/gpu_setup/flops.py', 'benchmarks/resum_training.py')]
    paths += [ROOT / 'models/gemma-4-E2B-it' / name for name in
              ('config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja')]
    saved = {}
    for label, index in (('selected_saved', 0), ('compact_saved', 1)):
        path = Path(evidence['reuse_and_preparation_contract']['saved_adapter_files'][index])
        with path.open('rb') as stream:
            size = struct.unpack('<Q', stream.read(8))[0]
            header = json.loads(stream.read(size))
        saved[label] = {'path': str(path), 'sha256': evidence['reuse_and_preparation_contract']['saved_adapter_sha256'][index],
                        'header': header, 'original_quality_path': str(path.parent / 'quality.json'),
                        'original_quality_label': 'update6'}
        paths += [path, path.parent / 'quality.json', path.parent.parent / 'receipt.json', path.parent.parent / 'job.json']
    plan = {
        'schema': 'e2b_compact_saved_quality_preparation_v1', 'dispatch_admitted': False,
        'decision': 'Evaluation only of retained step6 selected/compact adapters: exact original44 native-score restoration and all22 fresh disjoint cases. Require fresh20-repo and pooled43-repo point/upper95 margin0.01 both. Retain original44 inconclusive and strict operation failures; no automatic promotion.',
        'uuids': old['uuids'], 'sft_worker': str(sft), 'saved_adapters': saved,
        'quality_inputs': str(combined), 'quality_inputs_sha256': sha(combined), 'fresh_inputs': str(fresh),
        'executed_source_fork_sha256': hashlib.sha256(module.fork_source(sft.read_text()).encode()).hexdigest(),
        'source_fork_contract': {'insertion_count': 1, 'seam': module.SEAM, 'insertion': module.INSERTION,
                                 'factory_scorer_before_seam_unchanged': True,
                                 'returns_before_setup_sync_training_tensors_hooks_optimizer_and_training_loop': True,
                                 'executed_source_is_original_sft': False},
        'sft_arguments': ['--model', 'e2b', '--inputs', str(inputs), '--output', '{output}', '--attention', 'eager',
                          '--softmax', 'torch', '--activation-storage', 'gpu', '--assignment', 'original',
                          '--repeats', '6', '--trajectory', '--checkpoint-cache', 'none',
                          '--quality-inputs', str(combined), '--quality-inputs-sha256', sha(combined)],
        'evaluation_protocol': {'labels': ['selected_saved', 'compact_saved'], 'real_tasks_per_adapter': 66,
                                'physical_native_forwards_per_adapter': 66, 'physical_native_forwards_per_rank_per_adapter': 11,
                                'padding_forwards': 0, 'training_updates': 0, 'optimizer_constructions': 0, 'backward_calls': 0,
                                'candidate_attention_installed': False, 'original44_fixture_sha256': sha(original),
                                'original44_restoration': 'Exact per-task original native update6 real records including nll_sum/counts/IDs required before admitting any fresh evidence',
                                'old44_tasks': 44, 'old44_repos': 23, 'fresh22_tasks': 22, 'fresh22_repos': 20,
                                'pooled66_tasks': 66, 'pooled66_repos': 43},
        'prospective_analysis': {'quality_margin_nats_per_token': .01, 'bootstrap_unit': 'repository clusters',
                                 'bootstrap_draws': 10000, 'bootstrap_seed': 7,
                                 'bootstrap_percentile': 'Original repository helper percentile and upper95',
                                 'fresh20repo_point_and_upper95_required': True, 'pooled43repo_point_and_upper95_required': True,
                                 'both_population_gates_required': True, 'original44_verdict_retained': 'PILOT_NLL_MARGIN_UNCERTAINTY_INCONCLUSIVE',
                                 'fresh_population_limit': evidence['fresh_pool']['cohort_limit'],
                                 'strict_operation_failure_retained': True, 'automatic_best_configuration_promotion': False,
                                 'no_score_based_selection_or_tail_removal': True, 'no_optional_stopping_or_further_pool_extension': True},
        'resources': {'gpus': list(range(6)), 'cpu_threads': 24, 'worker_threads': 4, 'max_ram_gib': 208,
                       'timeout_seconds': 180, 'max_gpu_memory_mib': {'0': 30720, '1': 30720, '2': 23552, '3': 23552, '4': 23552, '5': 30720},
                       'GPU6_excluded': True, 'exclusive_six_GPU_eval': True, 'two_adapter_total_wall_seconds_max': 180},
        'cost_reason': 'Repository sampling remains unresolved after fixed pilot. Base loads once; restore two existing final adapter sets without training/new seed. Exact original44 native scores validate restoration before additional-population evidence.',
        'raw_outputs': {'quality': 'quality.json', 'runtime': 'saved-adapter-runtime-rank{rank}.json', 'summary': 'evaluation-result.json'},
        'source_sha256': {str(path): sha(path) for path in paths}}
    output = HERE / 'e2b-compact-saved-quality-resume-20261008-preparation-plan-v1.json'
    with output.open('x') as stream:
        json.dump(plan, stream, indent=2); stream.write('\n')
    print(json.dumps({'plan': str(output), 'sha256': sha(output), 'source_pins': len(plan['source_sha256']),
                      'entry_sha256': sha(entry), 'fork_sha256': plan['executed_source_fork_sha256']}))


if __name__ == '__main__':
    main()
