"""Prepare a held cached6 performance pair; no training/framework/dispatch calls."""
import ast
import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = 'sft31-row-only-cached6-pair-resume-20261009-'
NEW = 'sft31-row-only-cached6-isolated-perf-resume-20261009-'
PREP = HERE / (NEW + 'preparation-v1.json')
AP = HERE / (NEW + 'admitted-plan-v1.json')
LABEL = 'sft31_row_only_cached6_isolated_perf_pair_resume_20261009_v1'
RANK = HERE / 'sft31_row_only_cached6_isolated_perf_rank_resume_20261009_v1.py'
CONTROLLER = HERE / 'sft31_row_only_cached6_isolated_perf_controller_resume_20261009_v1.py'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def main():
    began = time.monotonic()
    old_prep = read(HERE / (OLD + 'preparation-v1.json'))
    old_readout_path = HERE / 'sft31-row-only-cached6-pair-readout-resume-20261009-result-v2.json'
    old_readout = read(old_readout_path)
    assert old_readout['quality_qualified'] is True and old_readout['performance_qualified'] is False
    assert all(c['original95_pass'] is True for c in old_readout['original95_quality_comparisons'].values())
    assert old_prep['endpoint_updates'] == {'control': 6, 'candidate': 6}
    old_rank = HERE / 'sft31_row_only_cached6_pair_rank_resume_20261009_v1.py'
    old_controller = HERE / 'sft31_row_only_cached6_pair_controller_resume_20261009_v1.py'
    rank_routes = [(OLD, NEW)]
    seam = "    ast.parse(changed);return changed\n\n\ndef queued_leases"
    routed_seam = """    before_flag='fresh_initial_and_final_NLL=True,'
    after_flag="fresh_initial_and_final_NLL=('--quality-inputs' in argv),"
    require(changed.count(before_flag)==1 and after_flag not in changed,'Unique fresh-NLL metadata seam')
    changed=changed.replace(before_flag,after_flag,1)
    require(changed.replace(after_flag,before_flag,1)==source.replace(before,after,1),'Whole wrapper inverse; only namespace and NLL metadata differ')
    ast.parse(changed);return changed


def queued_leases"""
    rank_routes.append((seam, routed_seam))
    controller_routes = [
        ('sft31_row_only_cached6_pair_rank_resume_20261009_v1', 'sft31_row_only_cached6_isolated_perf_rank_resume_20261009_v1'),
        ("and (active/'quality.json').exists() and (active/'adapters.full.safetensors').exists()", "and not (active/'quality.json').exists() and (active/'adapters.full.safetensors').exists()"),
        ('Original complete cached6 trajectory/NLL/export outputs', 'Original complete cached6 trajectory/export outputs; no duplicate heldout evaluation'),
        ('MATCHED_WARM_CHECKPOINT_CACHED6_LOADER_ONLY_PAIR_COMPLETED_PENDING_CPU_QUALIFICATION', 'ISOLATED_PERFORMANCE_ONLY_CACHED6_PAIR_COMPLETED_PENDING_CPU_REUSE_AND_ISOLATION_QUALIFICATION'),
        ('Fresh matched warm-checkpoint cohort. Historical838s is a cost estimate, not a comparable timing baseline. Single pair does not establish seed robustness/minimum crossing/cold-storage whole-job time. CPU quality/source/state readout required.', 'Fresh matched performance-only warm-checkpoint cohort; no heldout evaluation. Old NLL-inclusive children and historical838s are cost/evidence references only. Single pair does not establish seed robustness, minimum quality crossing or cold-storage whole-job time. CPU source/state/pilot-reuse and host-isolation readout required.'),
    ]
    inverse_proofs = []
    for original, target, routes in ((old_rank, RANK, rank_routes), (old_controller, CONTROLLER, controller_routes)):
        source = original.read_text()
        changed = source
        counts = []
        for before, after in routes:
            assert changed.count(before) >= 1 and after not in changed, (target, before)
            counts.append(changed.count(before))
            changed = changed.replace(before, after)
        inverse = changed
        for before, after in reversed(routes):
            inverse = inverse.replace(after, before)
        assert inverse == source
        ast.parse(changed)
        with target.open('x') as stream:
            stream.write(changed)
        inverse_proofs.append(dict(original=str(original), original_sha256=sha(original), prepared=str(target), prepared_sha256=sha(target),
                                   replacements=[dict(before=a, after=b, count=n) for (a, b), n in zip(routes, counts)], whole_source_inverse=True))
    sources = copy.deepcopy(old_prep['source_sha256'])
    # All inherited source pins are bounded imported code/metadata. Never read
    # the checkpoint, old tensor exports or source archives during preparation.
    assert all(Path(p).stat().st_size <= 64 * 2**20 for p in sources)
    assert all(sha(p) == d for p, d in sources.items()), 'Original source pin changed; do not rewrite the live source'
    references = [old_readout_path, HERE / (OLD + 'preparation-v1.json'), HERE / (OLD + 'admitted-plan-v1.json')]
    sources.update({str(p): sha(p) for p in [*references, RANK, CONTROLLER, Path(__file__)]})
    spec = importlib.util.spec_from_file_location('held_isolated_cached6_rank', RANK)
    rank = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rank)
    prior_path = HERE / 'sft31_time_to_equivalent_quality_resume_20261008_worker_v1.py'
    tree = ast.parse(prior_path.read_text())
    original_main = ast.get_source_segment(prior_path.read_text(), next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')) + '\n'
    wrapper = rank.route_main_source(original_main)
    selected_source = Path(old_prep['selected_worker_snapshot']).read_text()
    candidate_source = rank.initializer_only_source(selected_source)
    assert candidate_source.replace(rank.AFTER, rank.BEFORE, 1) == selected_source
    prep = copy.deepcopy(old_prep)
    prep.update(schema='row_only_cached6_isolated_performance_only_preparation_v1', prepared_utc=datetime.now(timezone.utc).isoformat(),
                job_label=LABEL, default_off=True, dispatch_allowed=False, source_sha256=sources)
    for arm in prep['worker_arguments_by_arm']:
        argv = prep['worker_arguments_by_arm'][arm]
        for option in ('--quality-inputs', '--quality-inputs-sha256'):
            index = argv.index(option)
            del argv[index:index + 2]
        assert '--trajectory' in argv and '--export-adapters' in argv and argv[argv.index('--repeats') + 1] == '6'
    assert prep['worker_arguments_by_arm']['control'] == prep['worker_arguments_by_arm']['candidate']
    prep['source_inverse']['initializer_only_wrapper_source_SHA256'] = hashlib.sha256(wrapper.encode()).hexdigest()
    prep['performance_cohort'] = dict(name='Fresh isolated original cached6 performance-only warm-checkpoint pair', quality_evaluation_included=False,
                                    same_original_training_updates=6, input_tokens=58910, target_tokens=2365, old_NLL_inclusive_whole_jobs_comparable=False)
    prep['pilot_quality_reuse'] = dict(evidence=dict(path=str(old_readout_path), sha256=sha(old_readout_path)), earned_pilot=True, fresh_pilot=False,
                                     original_policy_unchanged=True, reuse_pending_actual_source_protocol_initialization_and_export_joins=True,
                                     exact_export_join='Sufficient direct evidence to reuse corresponding old arm; compare all6 adapter/Adam tensors and exported steps using retained old metadata/digests after GPU closure.',
                                     floating_differences='Diagnostics; never automatic wrong-math or quality rejection. Assess represented contract and affected operations before proposing targeted evaluation.',
                                     cheapest_unresolved_check='First inspect source/initial-state/batch/optimizer/RNG and local export differences. If source/contract is unchanged, preserve earned implementation pilot with an explicit scope; if unresolved affected arithmetic remains, use retained operation inputs or common-native terminal evaluation only, reusing unchanged initial scores.',
                                     unchanged_quality_policy=prep['original_quality_policy'], broader_quality=False)
    prep['cost_decision'].update(decision='Determine isolated original cached6 loader-only loop throughput and performance-only whole-child time/board energy against a fresh matching control; reuse earned pilot evidence, no repeated heldout GPU evaluation.',
                                 why_cheaper_evidence_insufficient='The previous pair earned pilot NLL but its candidate interval overlapped1.799210s of host archive hashing. Do not subtract that duration. A fresh isolated performance pair is needed; successful arithmetic/state/NLL evidence is reused.',
                                 maximum_original_updates=12, maximum_original_warmups=2, maximum_new_heldout_forward_calls=0,
                                 historical_cost_seconds=1694.2041320080025, original_pair_timeout_seconds=2700)
    prep['qualification_gates']['quality'] = 'Unchanged original44-task23repo95/.01 pilot gate remains earned in pinned old readout. Fresh quality evaluation is omitted through the existing CLI. Bind represented source/initialization/six-update protocol and complete exports before root records scoped reuse; differing floating hashes are diagnostics. No new broader quality, earliest crossing or convergence evidence.'
    prep['qualification_gates']['performance'] = 'Both fresh arms use identical six updates, no heldout evaluation, warm-cache conditioning and GPUs0–5/24CPU/208GiB. Require root-attested quiet host/storage interval and actual closed receipts. Keep loop, whole child, conditioning, outer pair and board energy separate; old whole-job timings cannot enter the baseline.'
    prep['ownership'] += ' Root must finish prep/source/archive/dashboard/storage work before dispatch; defer watcher and all competing host I/O, hashing, browser and math during measured children. Retain quiet-window and actual ownership/lease evidence; low utilization is not availability.'
    default_off = []
    for path in (RANK, CONTROLLER):
        result = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=10, check=True)
        value = json.loads(result.stdout)
        assert value['default_off'] is True and value['GPU_calls'] == value['framework_imports'] == 0
        default_off.append(dict(path=str(path), result=value))
    proof = dict(schema='row_only_cached6_isolated_performance_source_proof_v1', status='PASS_HELD_SOURCE_CONTRACT', source_inverses=inverse_proofs,
                 original_training_source_unchanged=True, initializer_only_inverse=True, wrapper_changes='Namespace route and honest fresh-NLL metadata only',
                 existing_CLI_quality_options_omitted=True, original_quality_policy_unchanged=True, default_off_actual_CLI=default_off,
                 original_source_pins_verified=len(old_prep['source_sha256']), original_source_bytes=sum(Path(p).stat().st_size for p in old_prep['source_sha256']),
                 source_archive_or_checkpoint_or_tensor_reads=0, resources=dict(CPU_affinity=sorted(os.sched_getaffinity(0)), math_threads=1,
                    seconds=time.monotonic() - began, peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                    framework_imports=int('torch' in sys.modules), GPU_calls=0, dispatch=False))
    assert proof['resources']['seconds'] < 90 and proof['resources']['peak_RSS_bytes'] < 2**30 and 'torch' not in sys.modules
    proof_path = HERE / (NEW + 'source-proof-v1.json')
    write(proof_path, proof)
    prep['source_sha256'][str(proof_path)] = sha(proof_path)
    write(PREP, prep)
    manifest = dict(label=LABEL, kind='performance', gpus=list(range(6)), command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(CONTROLLER), '--run', '--plan', str(AP), '--output', '{output}'],
                    cpu_threads=24, worker_threads=4, max_ram_gib=208, max_gpu_memory_mib=prep['budget']['GPU_memory_MiB'], timeout_seconds=2700,
                    default_off=True, dispatch_allowed=False, diagnostic_timing=False, environment={}, decision=prep['cost_decision']['decision'],
                    hold_reason='Root source/resource and quiet-host admission; allprep/archive/dashboard/storage work must settle before atomic full-six lease.',
                    source_sha256={**prep['source_sha256'], str(PREP): sha(PREP)})
    manifest_path = HERE / (NEW + 'manifest-preparation-v1.json')
    write(manifest_path, manifest)
    print(json.dumps(dict(preparation=str(PREP), preparation_sha256=sha(PREP), manifest=str(manifest_path), manifest_sha256=sha(manifest_path), proof=str(proof_path), proof_sha256=sha(proof_path), resources=proof['resources'])))


if __name__ == '__main__':
    main()
