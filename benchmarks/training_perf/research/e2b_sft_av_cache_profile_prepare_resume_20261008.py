"""Materialize held selected-cache profiling packets from frozen original contracts."""
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import e2b_sft_av_cache_profile_resume_20261008 as worker
import e2b_sft_av_cache_profile_readout_resume_20261008 as reader

HERE, ROOT = worker.HERE, worker.profile.ROOT
GPU_PREP = worker.PREP
CPU_PREP = HERE/'e2b-sft-av-cache-profile-readout-resume-20261008-preparation-v1.json'
MANIFEST_PREP = HERE/'e2b-sft-av-cache-profile-resume-20261008-manifest-preparation-v1.json'
CONTRACT = HERE/'e2b-sft-av-cache-profile-resume-20261008-source-contract-v1.json'
PROOF = HERE/'e2b-sft-av-cache-profile-resume-20261008-CPU-proof-v1.json'
JOB = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_sft_av_cache_profile_resume_20261008_v2'


def pin(path):
    return dict(path=str(Path(path).resolve()), sha256=worker.profile.sha(path))


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def main():
    old_gpu_path = HERE/'e2b-sft-critical-path-profile-resume-20261008-preparation-v2.json'
    old_cpu_path = HERE/'e2b-sft-critical-path-profile-readout-resume-20261008-preparation-v3.json'
    old_manifest_path = HERE/'e2b-sft-critical-path-profile-resume-20261008-manifest-preparation-v2.json'
    selected_plan_path = HERE/'e2b-sft-av-cache48-resume-20261008-av-admitted-plan-v3.json'
    selected_readout = HERE/'e2b-sft-av-cache48-readout-resume-20261008-result-v2.json'
    selection = HERE/'e2b-sft-av-cache48-resume-20261008-root-selection-v1.json'
    reference = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_sft_av_cache48_resume_20261008_av_v3_r48/worker/result.json'
    old_gpu, old_cpu, old_manifest, selected = [worker.profile.read(path) for path in
                                             (old_gpu_path, old_cpu_path, old_manifest_path, selected_plan_path)]
    proof = worker.profile.read(PROOF)
    worker.profile.require(proof['status'] == 'PASS' and proof['CPU_resources']['GPU_calls'] == proof['CPU_resources']['framework_imports'] == 0,
                           'Completed no-framework context/source proof required')
    for path, digest in proof['source_sha256'].items():
        worker.profile.require(worker.profile.sha(path) == digest, 'Proven source changed: '+path)
    worker.profile.require(worker.profile.read(selection)['status'] == 'SELECTED_FOR_ORIGINAL48_UPDATE_MILESTONE', 'Current selected AV48 recipe required')
    current = worker.profile.read(reference)
    worker.profile.require(len(current['per_rank']) == 6 and all(len(r['rows']) == 49 for r in current['per_rank']),
                           'Actual selected AV48 result, not a selection receipt, is the trajectory reference')
    contract = dict(schema='e2b_selected_AV_cache_profile_source_contract_v1', default_off=True, dispatch_admitted=False,
        original_profile_worker=pin(worker.profile.__file__), original_profile_reader=pin(reader.prior.__file__),
        original_AV_cache_arithmetic=pin(worker.cache.__file__), original_AV_cache_reader=pin(reader.cache_reader.__file__),
        original_inverse_derivation_helper=pin(reader.derivation.__file__), worker=pin(worker.__file__), reader=pin(reader.__file__),
        proof=pin(PROOF), selected_recipe=pin(selection), selected_recipe_readout=pin(selected_readout),
        first12_loss_full100_gradient_rows_reference=pin(reference),
        worker_change='Exactly one byte-invertible context seam around original wrapper.main; existing raw annotations, lease ownership, source archive and all6 runtime guards unchanged.',
        reader_changes=['New launch entry only; original plan/job globals explicitly rebound before derivation.',
            'Independently verify all6 actual context witnesses and full metadata against actual result.',
            'Reuse original cache_witnesses with UUID representation,170s worker,one original SFT instrumentation fork,70 AV record count seams only.',
            'Allocator maximum computed from actual per-pass row peaks and actual post-profile runtime; original memory caps unchanged.'],
        context_policy=dict(configure_calls=1, architecture_active_ranks=[0,1,5], passes=2, layers=35, saved_calls=70, reused_calls=70,
                            AV_records=70, original_MLP_selectors_unchanged=True, original_factory_restored_finally=True,
                            attention_arithmetic_changed=False, cast_or_clone_added=False, original_SAC_source_guard=245),
        claims=dict(controlled_throughput=False, training_quality=False, DRAM_bandwidth=False, PCIe_wire=False, hardware_limit=False, automatic_promotion=False),
        actual_new_GPU_results_read=False)
    write(CONTRACT, contract)
    sources = {}
    for plan in (old_gpu, old_cpu, selected):
        for path, digest in plan['source_sha256'].items():
            worker.profile.require(path not in sources or sources[path] == digest, 'Conflicting frozen lineage source pin')
            worker.profile.require(worker.profile.sha(path) == digest, 'Frozen lineage source changed: '+path)
            sources[path] = digest
    for path in (old_gpu_path, old_cpu_path, old_manifest_path, selected_plan_path, selected_readout, selection, reference,
                 Path(worker.__file__), Path(reader.__file__), Path(__file__),
                 HERE/'e2b_sft_av_cache_profile_CPU_proof_resume_20261008.py', PROOF, CONTRACT):
        sources[str(path.resolve())] = worker.profile.sha(path)
    gpu = copy.deepcopy(old_gpu)
    gpu.update(schema='e2b_selected_AV_cache_profile_preparation_v1', created_utc=datetime.now(timezone.utc).isoformat(),
        decision='Diagnose the currently selected AV48 recipe on actual ranks1SM120 and4SM89 after removed AV replay; exact12 current selected loss/full100-gradient rows before attribution. No throughput or physical-limit claim.',
        source_sha256=sources, entry=pin(worker.__file__), cache_source=selected['cache_source'],
        cache_configuration=contract['context_policy'], cache_context_CPU_proof=pin(PROOF), cache_profile_source_contract=pin(CONTRACT),
        first2rows_reference=pin(reference), prior_actual_exact_state_admission=pin(selected_readout), current_selected_recipe=pin(selection),
        qualification_scope='Passive all6 selected AV48 recipe source/trajectory diagnostic; no arithmetic or objective change. Current actual selected first2 rows on each rank are mandatory before attribution.',
        current_effective_diagnostic_contract='One warmup and one update; original170s worker/180s queue; exact12 selected AV48 loss/full-gradient rows, all6 original closed runtime/lease guards plus actual AV70 metadata, rank1+4 raw traces; zero quality or full-state export.',
        hold_reason='Primary source review, actual source admission and exclusive all0-5 queue allocation required.')
    gpu['reference_jobs']['selected_AV48'] = str(reference.parents[1])
    gpu['lease_provenance']['job_label'] = JOB.name
    gpu['lease_provenance']['preparation_path'] = str(GPU_PREP)
    # Historical pair/quality fields remain explicitly listed as lineage only.
    gpu['inherited_lineage_only_fields'] = ['stop_rules','quality_policy','gradient_payload_interpretation','reference_jobs.selected_norm']
    worker.profile.require(gpu['resources'] == old_gpu['resources'] and gpu['sft_arguments'] == old_gpu['sft_arguments'], 'Original hardware and diagnostic workload contract')
    write(GPU_PREP, gpu)
    manifest = copy.deepcopy(old_manifest)
    manifest.update(label=JOB.name, decision=gpu['decision'], source_sha256={**sources,str(GPU_PREP):worker.profile.sha(GPU_PREP)})
    manifest['command'][4] = str(Path(worker.__file__).resolve())
    manifest['command'][7] = str(worker.ADMITTED)
    write(MANIFEST_PREP, manifest)
    cpu = copy.deepcopy(old_cpu)
    cpu.update(schema='e2b_selected_AV_cache_profile_CPU_preparation_v1', reader=pin(reader.__file__), cache_context_CPU_proof=pin(PROOF),
        cache_profile_source_contract=pin(CONTRACT), source_sha256={**sources,str(GPU_PREP):worker.profile.sha(GPU_PREP)},
        expected_operation=dict(preparation=str(GPU_PREP), preparation_sha256=worker.profile.sha(GPU_PREP),
            admitted_plan=str(worker.ADMITTED), manifest=str(HERE/'e2b-sft-av-cache-profile-resume-20261008-manifest-v2.json'), job=str(JOB)),
        baseline_gate='Original all6 source/archive/real CLI/resources/closed runtime and lease gates, exact12 actual selected AV48 loss/full100 gradients, then independently admitted all6 actual AV70 factory/fullmetadata/restoration witnesses before trace attribution.')
    cpu['command_template'] = ['/usr/bin/python3', str(Path(reader.__file__).resolve()), '--run', '--plan',
        str(HERE/'e2b-sft-av-cache-profile-readout-resume-20261008-admitted-plan-v2.json'), '--rank', '{rank}', '--output',
        str(HERE/'e2b-sft-av-cache-profile-readout-resume-20261008-rank{rank}-result-v1.json')]
    write(CPU_PREP, cpu)
    print(json.dumps({str(path):worker.profile.sha(path) for path in (CONTRACT,GPU_PREP,MANIFEST_PREP,CPU_PREP)}))


if __name__ == '__main__': main()
